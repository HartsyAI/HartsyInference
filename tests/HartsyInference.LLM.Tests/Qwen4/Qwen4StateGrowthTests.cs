using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.LLM.Qwen4;
using HartsyInference.LLM.Tests.Parity;
using HartsyInference.LLM.Transformer;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>A held conversation that outgrows the context its caches were sized for grows them in place (<see cref="Qwen4Model.TryGrowState"/>)
/// and goes on: the rows after the growth equal, to the bit, a state sized for the longer context from the start that ran the same passes.
/// The tiny sparse checkpoint with a budget of two groups, so the selection is live (the device indexer's keys and pooled groups move with
/// the caches) on one plan and not yet on the other. A growth the device cannot hold is refused by name and changes nothing.</summary>
public sealed class Qwen4StateGrowthTests
{
    private static string ModelDir => Path.Combine(Qwen4CachedDecodeTests.FixtureRoot, "tiny_sparse", "model");

    private static int[] Ids(int length)
    {
        int[] fixture = Qwen4EngineParityTests.ReadIds(Path.Combine(Qwen4CachedDecodeTests.FixtureRoot, "tiny_sparse"));
        return [.. Enumerable.Range(0, length).Select(i => fixture[(i * 7 + i / fixture.Length) % fixture.Length])];
    }

    private static Qwen4Model Load(IBackend backend, int reserve, int budget = 8)
    {
        int layers = Qwen4Config.FromJson(File.ReadAllText(Path.Combine(ModelDir, "config.json"))).NumLayers;
        Qwen4Model model = Qwen4Model.Load(ModelDir, LlmPlacement.Single(backend, layers), new Qwen4LoadOptions { ReservedContextTokens = reserve },
            cfg => cfg with { IndexerBudget = budget });
        model.HostSelection = false;
        return model;
    }

    /// <summary>The state sized for 32 tokens runs 30 (past the budget: the selection is live), grows to 256 and runs 40 more in two
    /// passes; a state sized for 256 from the start runs the same passes. Every row is the same to the bit.</summary>
    [Theory]
    [InlineData(new[] { 30, 25, 15 })]       // the indexer live before the growth
    [InlineData(new[] { 6, 1, 1, 50 })]      // not yet live: the waiting rows stay where they are (bounded), the caches grow
    public void Cpu_AGrownState_EqualsOneSizedForTheContext(int[] passes)
    {
        using IBackend cpu = new CpuBackend();
        using Qwen4Model model = Load(cpu, reserve: 32);
        int[] ids = Ids(passes.Sum());
        using Qwen4DecodeState grown = model.NewState(32), sized = model.NewState(256);
        List<float> got = [], want = [];
        int at = 0;
        for (int p = 0; p < passes.Length; p++)
        {
            int[] chunk = ids[at..(at + passes[p])];
            if (p == passes.Length - 1) Assert.Null(model.TryGrowState(grown, 256, out _));
            got.AddRange(model.Advance(grown, chunk, null));
            want.AddRange(model.Advance(sized, chunk, null));
            at += passes[p];
        }
        Assert.Equal(want, got);
        Assert.All(grown.Layers, l => Assert.True(l.Attention is null || l.Attention.Capacity >= 256, "a cache did not grow"));
    }

    /// <summary>The device indexer's keys grow to the planned context, as the keys and values do, not by doubling: what the room check
    /// counts is what is allocated (32 -> 48 rows would double to 64).</summary>
    [Fact]
    public void Cpu_TheIndexerGrowsToTheTarget()
    {
        using IBackend cpu = new CpuBackend();
        using Qwen4Model model = Load(cpu, reserve: 32);
        using Qwen4DecodeState st = model.NewState(32);
        model.Advance(st, Ids(30), null);
        Assert.All(st.Layers, l => Assert.True(l.Attention is null || l.Attention.IndexerCapacity == 32, "the indexer is not live at 32 rows"));
        Assert.Null(model.TryGrowState(st, 48, out _));
        Assert.All(st.Layers, l => Assert.True(l.Attention is null || (l.Attention.Capacity == 48 && l.Attention.IndexerCapacity == 48),
            $"capacity {l.Attention?.Capacity}, indexer {l.Attention?.IndexerCapacity}"));
    }

    /// <summary>A growth whose allocation fails partway (the second buffer of a cache: its values; the third: the indexer's raw keys after
    /// the keys and values) frees every buffer it made and leaves that cache as it was, and names the failure. The next attempt, at the
    /// target or below it (the fallback to the exact need), grows every cache, indexer included, to what it reports: the following passes
    /// allocate nothing more, and the rows still match a state sized for the retry's context.</summary>
    [Theory]
    [InlineData(2, 256)]
    [InlineData(3, 64)]
    public void Cpu_AFailedGrowth_FreesItsBuffers_AndTheRetryGrows(int failAt, int retryTo)
    {
        using IBackend cpu = new CpuBackend();
        using Qwen4Model model = Load(cpu, reserve: 32);
        int[] ids = Ids(55);
        using Qwen4DecodeState grown = model.NewState(32), sized = model.NewState(retryTo);
        List<float> got = [.. model.Advance(grown, ids[..30], null)], want = [.. model.Advance(sized, ids[..30], null)];
        Qwen4AttentionCache cache = grown.Layers.Select(l => l.Attention).First(c => c is not null)!;
        Assert.True(cache.IndexerCapacity > 0, "the indexer is not live before the growth; the case is not exercised");
        List<Tensor> made = [];
        cache.GrowAllocationsForTest = made;
        cache.FailGrowAllocationAtForTest = failAt;
        long before = cache.AllocatedBytes;
        string? refusal = model.TryGrowState(grown, 256, out _);
        Assert.NotNull(refusal);
        Assert.Contains("failed", refusal);
        Assert.Equal(before, cache.AllocatedBytes);
        Assert.Equal(failAt, made.Count);
        Assert.All(made, t => Assert.Throws<ObjectDisposedException>(() => t.AsSpan<float>()));
        cache.FailGrowAllocationAtForTest = 0;
        Assert.Null(model.TryGrowState(grown, retryTo, out long extra));
        Assert.All(grown.Layers, l => Assert.True(l.Attention is null || (l.Attention.Capacity == retryTo && l.Attention.IndexerCapacity == retryTo),
            $"capacity {l.Attention?.Capacity}, indexer {l.Attention?.IndexerCapacity}"));
        Assert.True(extra > 0, "the retry reported no growth");
        long[] grownBytes = [.. grown.Layers.Select(l => l.Attention?.AllocatedBytes ?? 0)];
        got.AddRange(model.Advance(grown, ids[30..], null));
        want.AddRange(model.Advance(sized, ids[30..], null));
        Assert.Equal(grownBytes, grown.Layers.Select(l => l.Attention?.AllocatedBytes ?? 0));
        Assert.Equal(want, got);
    }

    /// <summary>The check <see cref="Qwen4Model.CanRollBack"/> is the one <see cref="Qwen4Model.TryRollBack"/> makes: a mark taken before the
    /// indexer went live cannot be gone back to, so a follow-up never grows the caches for it.</summary>
    [Fact]
    public void Cpu_CanRollBack_AgreesWithTryRollBack()
    {
        using IBackend cpu = new CpuBackend();
        using Qwen4Model model = Load(cpu, reserve: 32);
        using Qwen4DecodeState st = model.NewState(32);
        model.Advance(st, Ids(6), null);
        using Qwen4Model.StateMark early = model.Mark(st);
        model.Advance(st, Ids(14)[6..], null);
        using Qwen4Model.StateMark late = model.Mark(st);
        model.Advance(st, Ids(20)[14..], null);
        Assert.False(model.CanRollBack(st, early));
        Assert.False(model.TryRollBack(st, early));
        Assert.True(model.CanRollBack(st, late));
        Assert.True(model.TryRollBack(st, late));
    }

    /// <summary>Captured decode steps, a growth, then more captured steps on CUDA: the segments over the moved caches are released and
    /// recaptured (no replay of a freed buffer), and every row equals eager steps on a state sized for the context from the start.
    /// A budget past the sequence keeps every step on the graph.</summary>
    [CudaFact]
    [Trait("Category", "GpuIntegration")]
    public void Cuda_StepGraphs_AfterAGrowth_RecaptureAndMatch()
    {
        using CudaBackend cuda = new(0, CudaPtxDirectory.Resolve());
        // The packed real-shape trunk (the step-graph tests' model): the tiny F32 checkpoint's host matrices do not take a captured step.
        // The sized state steps on its own eager model: steps alternating between two states on one model never stay long enough to capture.
        bool[] layers = [true, true, true, false];
        using Qwen4Model model = Qwen4RealShapeModel.Build(cuda, layers, fileTypes: true, reservedContext: 32);
        using Qwen4Model eager = Qwen4RealShapeModel.Build(cuda, layers, fileTypes: true, reservedContext: 256);
        model.UseStepGraph = true;
        eager.UseStepGraph = false;
        Random random = new(5);
        int[] ids = [.. Enumerable.Range(0, 40).Select(_ => random.Next(model.Config.VocabSize))];
        using Qwen4DecodeState grown = model.NewState(32), sized = eager.NewState(256);
        List<float> got = [.. model.Advance(grown, ids[..24], null)], want = [.. eager.Advance(sized, ids[..24], null)];
        for (int t = 24; t < 30; t++)
        {
            got.AddRange(model.Advance(grown, ids[t..(t + 1)], null));
            want.AddRange(eager.Advance(sized, ids[t..(t + 1)], null));
        }
        long recaptures = model.StepGraphStats.Recaptures, captures = model.StepGraphStats.Captures, replays = model.StepGraphReplays;
        Assert.True(captures > 0 && replays > 0, "no step was captured and replayed before the growth");
        model.ReleaseStepGraphs(grown);
        Assert.Equal(0, model.CapturedStepSegments);
        Assert.Null(model.TryGrowState(grown, 256, out _));
        for (int t = 30; t < 40; t++)
        {
            got.AddRange(model.Advance(grown, ids[t..(t + 1)], null));
            want.AddRange(eager.Advance(sized, ids[t..(t + 1)], null));
        }
        Assert.True(model.StepGraphStats.Captures + model.StepGraphStats.Recaptures > captures + recaptures, "nothing was captured after the growth");
        Assert.True(model.StepGraphReplays > replays, "no step after the growth replayed a graph");
        Assert.Equal(0, model.StepGraphStats.OutOfMemoryBackoffs);
        Assert.Equal(want, got);
    }

    /// <summary>A follow-up past the reserve through <see cref="Qwen4SsmModel.ReusePrefix"/> on CUDA with step graphs on: turn 1 decodes on
    /// captured graphs, the follow-up grows the caches in place and holds no captured segment once the reuse returns (the graphs over the old
    /// buffers are released before the room check and the copies, as a replaced state's are), and the steps after it capture and replay
    /// again. Every logit equals the same calls on a trunk that steps eagerly.</summary>
    [CudaFact]
    [Trait("Category", "GpuIntegration")]
    public void Cuda_AReuseThatGrows_ReleasesTheStepGraphs_AndReplaysAfter()
    {
        using CudaBackend cuda = new(0, CudaPtxDirectory.Resolve());
        bool[] layers = [true, true, true, false];
        using Qwen4SsmModel graphed = Qwen4SsmModel.ForTrunkForTest(Qwen4RealShapeModel.Build(cuda, layers, fileTypes: true, reservedContext: 64));
        using Qwen4SsmModel eager = Qwen4SsmModel.ForTrunkForTest(Qwen4RealShapeModel.Build(cuda, layers, fileTypes: true, reservedContext: 64));
        graphed.Trunk.UseStepGraph = true;
        eager.Trunk.UseStepGraph = false;
        Random random = new(9);
        int[] ids = [.. Enumerable.Range(0, 80).Select(_ => random.Next(graphed.VocabSize))];
        const int reply = 8;

        void Turn(int[] prompt, int expectKept, int steps)
        {
            Assert.Equal(expectKept, graphed.ReusePrefix(prompt, reply, "conversation"));
            Assert.Equal(expectKept, eager.ReusePrefix(prompt, reply, "conversation"));
            if (expectKept > 0)
            {
                Assert.StartsWith("grew", graphed.LastReuseNote);
                Assert.Equal(0, graphed.Trunk.CapturedStepSegments);
            }
            Assert.Equal(eager.ForwardLastLogits(cuda, prompt[expectKept..]), graphed.ForwardLastLogits(cuda, prompt[expectKept..]));
            for (int s = 0; s < steps; s++)
            {
                int[] next = [ids[prompt.Length + s]];
                Assert.True(eager.ForwardLastLogits(cuda, next).AsSpan().SequenceEqual(graphed.ForwardLastLogits(cuda, next)),
                    $"step {s} after a prompt of {prompt.Length}");
            }
        }

        // Turn 1: 24 prompt tokens and 8 decode steps fit the 64-token reserve.
        Turn(ids[..24], 0, reply);
        long replays = graphed.Trunk.StepGraphReplays;
        Assert.True(replays > 0 && graphed.Trunk.CapturedStepSegments > 0, "turn 1 replayed no graph; the case is not exercised");
        // Turn 2 extends what the state holds (32 tokens) past the reserve: 62 prompt tokens and 8 more for the reply.
        Turn(ids[..62], 32, reply);
        Assert.True(graphed.Trunk.StepGraphReplays > replays, "no step after the growth replayed a graph");
        Assert.Equal(0, graphed.Trunk.StepGraphStats.OutOfMemoryBackoffs);
    }

    /// <summary>Growth that does not fit a stage's room is refused by name with the numbers, and the caches keep their size.</summary>
    [Fact]
    public void Cpu_AGrowthWithoutRoom_IsRefusedByName_AndChangesNothing()
    {
        using IBackend cpu = new CpuBackend();
        using Qwen4Model model = Load(cpu, reserve: 32);
        using Qwen4DecodeState st = model.NewState(32);
        model.Advance(st, Ids(20), null);
        int[] before = [.. st.Layers.Select(l => l.Attention?.Capacity ?? -1)];
        model.GrowRoomForTest = 1024;
        string? refusal = model.TryGrowState(st, 65_536, out _);
        Assert.NotNull(refusal);
        Assert.Contains("MB on", refusal);
        Assert.Contains("from 32 to 65,536 tokens", refusal);
        Assert.Equal(before, st.Layers.Select(l => l.Attention?.Capacity ?? -1));
    }

    /// <summary><see cref="Cpu_AGrownState_EqualsOneSizedForTheContext"/> on CUDA (the 3060 at the real head dim is not needed: the tiny
    /// checkpoint's shapes run the device route's copies and the indexer). Same passes, so the rows match to the bit.</summary>
    [CudaFact]
    [Trait("Category", "GpuIntegration")]
    public void Cuda_AGrownState_EqualsOneSizedForTheContext()
    {
        using CudaBackend cuda = new(0, CudaPtxDirectory.Resolve());
        using Qwen4Model model = Load(cuda, reserve: 32);
        int[] ids = Ids(70);
        using Qwen4DecodeState grown = model.NewState(32), sized = model.NewState(256);
        List<float> got = [], want = [];
        foreach ((int start, int length, bool growFirst) in new[] { (0, 30, false), (30, 25, true), (55, 15, false) })
        {
            if (growFirst) Assert.Null(model.TryGrowState(grown, 256, out _));
            got.AddRange(model.Advance(grown, ids[start..(start + length)], null));
            want.AddRange(model.Advance(sized, ids[start..(start + length)], null));
        }
        Assert.Equal(want, got);
    }
}
