using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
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

    private static Qwen4Model Load(IBackend backend, int reserve)
    {
        int layers = Qwen4Config.FromJson(File.ReadAllText(Path.Combine(ModelDir, "config.json"))).NumLayers;
        Qwen4Model model = Qwen4Model.Load(ModelDir, LlmPlacement.Single(backend, layers), new Qwen4LoadOptions { ReservedContextTokens = reserve },
            cfg => cfg with { IndexerBudget = 8 });
        model.HostSelection = false;
        return model;
    }

    /// <summary>The state sized for 32 tokens runs 30 (past the budget: the selection is live), grows to 256 and runs 40 more in two
    /// passes; a state sized for 256 from the start runs the same passes. Every row is the same to the bit.</summary>
    [Theory]
    [InlineData(new[] { 30, 25, 15 })]       // the indexer live before the growth
    [InlineData(new[] { 6, 1, 1, 50 })]      // not yet live: the waiting rows move with the caches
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
            if (p == passes.Length - 1) Assert.Null(model.TryGrowState(grown, 32, 256, out _));
            got.AddRange(model.Advance(grown, chunk, null));
            want.AddRange(model.Advance(sized, chunk, null));
            at += passes[p];
        }
        Assert.Equal(want, got);
        Assert.All(grown.Layers, l => Assert.True(l.Attention is null || l.Attention.Capacity >= 256, "a cache did not grow"));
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
        string? refusal = model.TryGrowState(st, 32, 65_536, out _);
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
            if (growFirst) Assert.Null(model.TryGrowState(grown, 32, 256, out _));
            got.AddRange(model.Advance(grown, ids[start..(start + length)], null));
            want.AddRange(model.Advance(sized, ids[start..(start + length)], null));
        }
        Assert.Equal(want, got);
    }
}
