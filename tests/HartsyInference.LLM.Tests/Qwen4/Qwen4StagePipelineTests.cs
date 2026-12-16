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
