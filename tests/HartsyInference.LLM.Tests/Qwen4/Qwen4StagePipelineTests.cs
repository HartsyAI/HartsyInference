using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Backends.Experts;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Moe;
using HartsyInference.Core.Moe.Residency;
using HartsyInference.Cuda;
using HartsyInference.LLM.Qwen4;
using HartsyInference.LLM.Tests.Moe;
using HartsyInference.LLM.Tests.Parity;
using HartsyInference.LLM.Transformer;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>A many-pass prefill on a two-stage split runs as a pipeline (<c>numerics.qwen4StagePipeline</c>): the second stage takes pass N
/// while the first runs pass N + 1. Each stage runs its passes in order over the same inputs, so the hidden rows, and the decode steps after
/// them, must equal the serial passes bit for bit: on two CPU stages (the plumbing, on the CPU lane, with and without an expert offload per
/// stage) and on two CUDA devices. A failure or a cancel on either stage joins the other, faults the state, and leaves the model usable.</summary>
[Collection(MoeKnobCollection.Name)]
public sealed class Qwen4StagePipelineTests
{
    private static readonly string Root = Path.Combine(AppContext.BaseDirectory, "Fixtures", "Qwen4");

    [Theory]
    [InlineData("tiny")]
    [InlineData("tiny_ple")]
    [InlineData("tiny_sparse")]
    public void TwoCpuStages_PipelinedPasses_EqualTheSerialPasses(string fixture)
    {
        using IBackend first = new CpuBackend();
        using IBackend second = new CpuBackend();
        AssertPipelineIsExact(fixture, first, second);
    }

    [Trait("Category", "GpuIntegration")]
    [CudaFact(devices: 2)]
    public void TwoCudaDevices_PipelinedPasses_EqualTheSerialPasses()
    {
        string ptx = CudaPtxDirectory.Resolve();
        using IBackend first = new CudaBackend(0, ptx);
        using IBackend second = new CudaBackend(1, ptx);
        foreach (string fixture in new[] { "tiny", "tiny_ple", "tiny_sparse" }) AssertPipelineIsExact(fixture, first, second);
    }

    /// <summary>Two stages on one CUDA device at the real widths with budget 16: after decode steps past the budget (each prepared the device
    /// selection on both stages), a follow-up call cut into pipelined passes of 2, 2 and 1 rows. The one-row pass must take the multi-row
    /// selection at its own row, not the last step's prepared one: every hidden row equals the serial passes', the steps after it included.</summary>
    [Trait("Category", "GpuIntegration")]
    [CudaFact]
    public void TwoCudaStages_AOneRowPipelinedPass_AfterSelectedSteps_EqualsTheSerialPass()
    {
        string ptx = CudaPtxDirectory.Resolve();
        using CudaBackend first = new(0, ptx);
        using CudaBackend second = new(0, ptx);
        bool[] layers = [true, true, true, false];
        using Qwen4Model model = Qwen4RealShapeModel.Build(n => new LlmPlacement([new LlmStage(first, 0, n / 2), new LlmStage(second, n / 2, n)]),
            layers, budget: 16, fileTypes: true);
        model.MaxPassRows = 2;
        const int prompt = 20, steps = 3, followUp = 5, after = 2;
        Random rng = new(17);
        int[] ids = new int[prompt + steps + followUp + after];
        for (int i = 0; i < ids.Length; i++) ids[i] = rng.Next(model.Config.VocabSize);
        float[] Run(bool pipeline)
        {
            try
            {
                KnobStore.Set(EngineKnobs.Qwen4StagePipeline, pipeline);
                using Qwen4DecodeState st = model.NewState();
                List<float> rows = [.. model.Advance(st, ids[..prompt], null)];
                int t = prompt;
                for (; t < prompt + steps; t++) rows.AddRange(model.Advance(st, [ids[t]], null));
                rows.AddRange(model.Advance(st, ids[t..(t + followUp)], null));
                for (t += followUp; t < ids.Length; t++) rows.AddRange(model.Advance(st, [ids[t]], null));
                return [.. rows];
            }
            finally
            {
                KnobStore.Clear(EngineKnobs.Qwen4StagePipeline);
            }
        }
        float[] serial = Run(false);
        long before = model.PipelinedPasses, selected = model.DeviceSelectionSteps;
        float[] piped = Run(true);
        Assert.True(model.PipelinedPasses > before, "no pass ran pipelined");
        Assert.True(model.DeviceSelectionSteps > selected, "no step selected on the device");
        Assert.Equal(serial, piped);
    }

    /// <summary>A failure on the second stage's thread in pass 1: the call throws that failure (not an aggregate), the first stage's thread
    /// is done with it, the state is faulted, and a new state on the same model gives the serial rows bit for bit.</summary>
    [Fact]
    public void TwoCpuStages_AFailureOnTheSecondStage_FaultsTheState_AndTheModelStaysUsable()
    {
        using IBackend first = new CpuBackend();
        using IBackend second = new CpuBackend();
        (Qwen4Model model, int[] ids, int prompt) = Load("tiny_ple", first, second);
        using (model)
        {
            (float[] serial, _) = Run(model, ids, prompt, pipeline: false);
            int firstStageAfterFailure = -1, split = model.Config.NumLayers / 2, secondStageLayer = split + 1, entered = 0;
            bool failed = false;
            // Inside the second stage's layers of pass 1, so its pass is half run and its cleanup (the stream, the rotary tables) runs.
            model.LayerHookForTest = (layer, _) =>
            {
                if (layer != secondStageLayer || Interlocked.Increment(ref entered) != 2) return;
                Volatile.Write(ref failed, true);
                throw new InvalidOperationException("injected stage-2 failure");
            };
            model.PassHookForTest = (pass, stage) =>
            {
                if (stage == 0 && Volatile.Read(ref failed)) firstStageAfterFailure = pass;
            };
            try
            {
                KnobStore.Set(EngineKnobs.Qwen4StagePipeline, true);
                using Qwen4DecodeState st = model.NewState();
                InvalidOperationException ex = Assert.Throws<InvalidOperationException>(() => model.Advance(st, ids[..prompt], null));
                Assert.Equal("injected stage-2 failure", ex.Message);
                Assert.True(st.Faulted);
                Assert.Throws<InvalidOperationException>(() => model.Advance(st, [ids[prompt]], null));
                // The first stage stops at the pass after the failure is seen; it never runs on past it.
                Assert.True(firstStageAfterFailure <= 2, $"the first stage ran pass {firstStageAfterFailure} after the failure");
            }
            finally
            {
                model.PassHookForTest = null;
                model.LayerHookForTest = null;
                KnobStore.Clear(EngineKnobs.Qwen4StagePipeline);
            }
            (float[] after, long passes) = Run(model, ids, prompt, pipeline: true);
            Assert.True(passes > 1);
            Assert.Equal(serial, after);
        }
    }

    /// <summary>An out-of-memory failure inside a second-stage layer of a pipelined prefill (57 rows, passes of 7): the state goes back to the
    /// latest mark and the rest of the call runs again as serial passes of half the rows, giving the rows of the same passes run serially
    /// (a one-row pass on a CPU stage takes the host n-gram layer, so the reference runs the same passes, not one pass). Under the fixture's
    /// budget the mark is the call's start; with a budget of 16 the selection goes live in pass 2, the call marks again at the end of that
    /// pass (the only attention layer, 3, is the second stage's), and a failure in pass 3 goes back there.</summary>
    [Theory]
    [InlineData(0, 2)]    // the fixture's budget: no selection, back to the call's start
    [InlineData(16, 4)]   // past the budget: back to the mark after the selection went live
    public void TwoCpuStages_AnOutOfMemoryPass_RunsTheRestAgainSerially(int budget, int failingPass)
    {
        using IBackend first = new CpuBackend();
        using IBackend second = new CpuBackend();
        string dir = Path.Combine(Root, "tiny_ple", "model");
        int layers = Qwen4Config.FromJson(File.ReadAllText(Path.Combine(dir, "config.json"))).NumLayers, split = layers / 2;
        using Qwen4Model model = Qwen4Model.Load(dir, new LlmPlacement([new LlmStage(first, 0, split), new LlmStage(second, split, layers)]),
            new Qwen4LoadOptions { ResidentWeights = true }, cfg => budget > 0 ? cfg with { IndexerBudget = budget } : cfg);
        model.MaxPassRows = 7;
        model.RetryOutOfMemoryPasses = true;
        Random random = new(23);
        int[] ids = [.. Enumerable.Range(0, 60).Select(_ => random.Next(3, model.Config.VocabSize))];
        const int prompt = 57;
        int secondStageLayer = split + 1, entered = 0;
        model.LayerHookForTest = (layer, rows) =>
        {
            if (layer == secondStageLayer && rows == 7 && Interlocked.Increment(ref entered) == failingPass)
                throw new HartsyInference.Core.Exceptions.OutOfVramException(1L << 30, 0, 0);
        };
        try
        {
            KnobStore.Set(EngineKnobs.Qwen4StagePipeline, true);
            using Qwen4DecodeState st = model.NewState();
            List<float> got = [.. model.Advance(st, ids[..prompt], null)];
            model.LayerHookForTest = null;
            for (int t = prompt; t < ids.Length; t++) got.AddRange(model.Advance(st, [ids[t]], null));
            Assert.Equal(1, model.RetriedPasses);
            AssertReadAheadsJoined(model);
            int from = model.LastPipelineRetryFrom;
            Assert.Equal(budget > 0 ? 21 : 0, from);
            Assert.Equal(budget > 0 ? 1 : 0, model.PipelineRemarks);

            KnobStore.Set(EngineKnobs.Qwen4StagePipeline, false);
            using Qwen4DecodeState reference = model.NewState();
            List<float> want = [];
            if (from > 0) want.AddRange(model.Advance(reference, ids[..from], null));
            model.MaxPassRows = 3;
            want.AddRange(model.Advance(reference, ids[from..prompt], null));
            for (int t = prompt; t < ids.Length; t++) want.AddRange(model.Advance(reference, [ids[t]], null));
            Assert.Equal(want, got);
        }
        finally
        {
            model.LayerHookForTest = null;
            KnobStore.Clear(EngineKnobs.Qwen4StagePipeline);
        }
    }

    [Fact]
    public void TwoCpuStages_CancelDuringOutOfMemory_StopsBeforeTheFirstSerialRetry()
    {
        using IBackend first = new CpuBackend();
        using IBackend second = new CpuBackend();
        using Qwen4Model model = Load("tiny_ple", first, second).Model;
        model.HostSelection = false;
        model.RetryOutOfMemoryPasses = true;
        using CancellationTokenSource cancel = new();
        using Qwen4DecodeState state = model.NewState();
        int[] prompt = [.. Enumerable.Repeat(3, Qwen4Model.MinRetryRows)];
        model.PassHookForTest = (_, _) =>
        {
            cancel.Cancel();
            throw new HartsyInference.Core.Exceptions.OutOfVramException(1L << 30, 0, 0);
        };
        try
        {
            KnobStore.Set(EngineKnobs.Qwen4StagePipeline, true);
            Assert.ThrowsAny<OperationCanceledException>(() => model.Advance(state, prompt, null, cancel: cancel.Token));
            Assert.True(state.Faulted);
            Assert.Equal(0, state.Length);
            Assert.Equal(0, model.RetriedPasses);
        }
        finally
        {
            model.PassHookForTest = null;
            KnobStore.Clear(EngineKnobs.Qwen4StagePipeline);
        }
    }

    /// <summary>A cancel during pass 1 on the second stage: the call stops at the next pass boundary with a cancellation, the state is
    /// faulted, and a new state on the same model gives the serial rows bit for bit. A cancel before the first pass changes nothing.</summary>
    [Fact]
    public void TwoCpuStages_ACancelBetweenPasses_StopsTheCall_AndTheModelStaysUsable()
    {
        using IBackend first = new CpuBackend();
        using IBackend second = new CpuBackend();
        (Qwen4Model model, int[] ids, int prompt) = Load("tiny_ple", first, second);
        using (model)
        {
            (float[] serial, _) = Run(model, ids, prompt, pipeline: false);
            try
            {
                KnobStore.Set(EngineKnobs.Qwen4StagePipeline, true);
                using (Qwen4DecodeState untouched = model.NewState())
                {
                    Assert.Throws<OperationCanceledException>(() => model.Advance(untouched, ids[..prompt], null, cancel: new CancellationToken(true)));
                    Assert.False(untouched.Faulted);
                    Assert.Equal(0, untouched.Length);
                }
                using CancellationTokenSource cts = new();
                List<int> started = [];
                model.PassHookForTest = (pass, stage) =>
                {
                    if (stage != 0) return;
                    lock (started) started.Add(pass);
                    if (pass == 1) cts.Cancel();
                };
                using Qwen4DecodeState st = model.NewState();
                Assert.ThrowsAny<OperationCanceledException>(() => model.Advance(st, ids[..prompt], null, cancel: cts.Token));
                Assert.True(st.Faulted);
                Assert.Equal(new[] { 0, 1 }, started);
                AssertReadAheadsJoined(model);
            }
            finally
            {
                model.PassHookForTest = null;
                KnobStore.Clear(EngineKnobs.Qwen4StagePipeline);
            }
            (float[] after, _) = Run(model, ids, prompt, pipeline: true);
            Assert.Equal(serial, after);
        }
    }

    /// <summary>The first stage's n-gram rows read a pass ahead: some were read, every one has finished by the time the call returned or
    /// threw (the call joins it), and no rows read ahead are still held.</summary>
    private static void AssertReadAheadsJoined(Qwen4Model model)
    {
        (long startedReads, long settled, bool held) = model.PleReadAheads;
        Assert.True(startedReads > 0, "The fixture's first stage should read its n-gram rows ahead.");
        Assert.Equal(startedReads, settled);
        Assert.False(held);
    }

    /// <summary>Both stages under an expert offload each (a host cache for two experts, misses on the F32 host runner): the pipelined passes
    /// equal the serial ones bit for bit and leave the same offload stats, since each stage's offload sees its own calls in the same order.</summary>
    [Fact]
    public void TwoCpuStages_UnderExpertOffload_PipelinedPasses_EqualTheSerialPasses()
    {
        (float[] serial, MoeOffloadStats[] serialStats, long serialPasses) = RunOffloaded(pipeline: false);
        (float[] piped, MoeOffloadStats[] pipedStats, long pipedPasses) = RunOffloaded(pipeline: true);
        Assert.Equal(0, serialPasses);
        Assert.True(pipedPasses > 1);
        Assert.Equal(serial, piped);
        Assert.Equal(serialStats, pipedStats);
        Assert.True(pipedStats[0].HostRows > 0 && pipedStats[1].HostRows > 0, "a stage ran no expert on its host runner");
    }

    private static (float[] Hidden, MoeOffloadStats[] Stats, long Pipelined) RunOffloaded(bool pipeline)
    {
        string dir = Path.Combine(Root, "tiny", "model");
        Qwen4Config cfg = Qwen4Config.FromJson(File.ReadAllText(Path.Combine(dir, "config.json")));
        int layers = cfg.NumLayers, split = layers / 2;
        int[] ids = Qwen4CachedDecodeTests.SequenceOf(Qwen4EngineParityTests.ReadIds(Path.Combine(Root, "tiny")));
        using IBackend stage0 = new CpuBackend();
        using IBackend stage1 = new CpuBackend();
        using Qwen4Model model = Qwen4Model.Load(dir, new LlmPlacement([new LlmStage(stage0, 0, split), new LlmStage(stage1, split, layers)]),
            new Qwen4LoadOptions { ResidentWeights = true, OffloadedStages = [true, true] });
        model.MaxPassRows = 7;
        long expertBytes = 3L * cfg.MoeIntermediateSize * cfg.HiddenSize * sizeof(float);
        MoeExpertOffload[] offloads = new MoeExpertOffload[2];
        try
        {
            for (int s = 0; s < 2; s++)
            {
                MoeExpertOffload? offload = null;
                Qwen4ShardedTrunkTests.F32HostRunner runner = new(() => offload!, cfg.HiddenSize, cfg.MoeIntermediateSize);
                offload = new MoeExpertOffload(new HostExpertCache(2 * expertBytes), runner, new DecayedLfuHysteresisPolicy(0.999, 0.25))
                    { StreamRowThreshold = 1 << 20 };
                offloads[s] = offload;
                offload.Seed(model.AttachStageExpertOffload(offload, s == 0 ? 0 : split, s == 0 ? split : layers), 1);
            }
            (float[] hidden, long passes) = Run(model, ids, ids.Length - 3, pipeline);
            return (hidden, [offloads[0].Stats, offloads[1].Stats], passes);
        }
        finally
        {
            foreach (MoeExpertOffload? offload in offloads) offload?.Dispose();
        }
    }

    private static (Qwen4Model Model, int[] Ids, int Prompt) Load(string fixture, IBackend first, IBackend second)
    {
        string model = Path.Combine(Root, fixture, "model");
        int[] ids = Qwen4CachedDecodeTests.SequenceOf(Qwen4EngineParityTests.ReadIds(Path.Combine(Root, fixture)));
        int layers = Qwen4Config.FromJson(File.ReadAllText(Path.Combine(model, "config.json"))).NumLayers;
        int split = layers / 2;
        Qwen4Model sharded = Qwen4Model.Load(model,
            new LlmPlacement([new LlmStage(first, 0, split), new LlmStage(second, split, layers)]), new Qwen4LoadOptions { ResidentWeights = true });
        sharded.MaxPassRows = 7;
        return (sharded, ids, ids.Length - 3);
    }

    private static void AssertPipelineIsExact(string fixture, IBackend first, IBackend second)
    {
        (Qwen4Model sharded, int[] ids, int prompt) = Load(fixture, first, second);
        using (sharded)
        {
            (float[] serial, long serialPasses) = Run(sharded, ids, prompt, pipeline: false);
            (float[] piped, long pipedPasses) = Run(sharded, ids, prompt, pipeline: true);
            Assert.Equal(0, serialPasses);
            Assert.Equal((prompt + 6) / 7, pipedPasses);
            Assert.Equal(serial, piped);
        }
    }

    /// <summary>The prompt as passes of at most 7 rows, then three one-token steps; every hidden row, and the passes pipelined.</summary>
    private static (float[] Hidden, long Pipelined) Run(Qwen4Model model, int[] ids, int prompt, bool pipeline)
    {
        long before = model.PipelinedPasses;
        try
        {
            KnobStore.Set(EngineKnobs.Qwen4StagePipeline, pipeline);
            using Qwen4DecodeState st = model.NewState();
            List<float> rows = [.. model.Advance(st, ids[..prompt], null)];
            for (int t = prompt; t < ids.Length; t++) rows.AddRange(model.Advance(st, [ids[t]], null));
            return ([.. rows], model.PipelinedPasses - before);
        }
        finally
        {
            KnobStore.Clear(EngineKnobs.Qwen4StagePipeline);
        }
    }
}
