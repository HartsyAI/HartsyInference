using System.Reflection;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.LLM.Qwen4;
using HartsyInference.LLM.Transformer;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>A layer-split Qwen4 trunk with each stage on its own CPU backend must match the single-stage trunk and the transformers
/// fixtures within 1e-3, and route every layer to the stage that holds it. Two backends in one process exercise the stage plumbing on the
/// CPU lane; the two-GPU twin is in <see cref="Qwen4ShardedCudaTests"/>.</summary>
public sealed class Qwen4ShardedTrunkTests
{
    private static readonly string Root = Path.Combine(AppContext.BaseDirectory, "Fixtures", "Qwen4");

    [Theory]
    [InlineData("tiny")]
    [InlineData("tiny_ple")]
    [InlineData("tiny_sparse")]
    public void TwoStages_MatchSingleStage_Logits(string fixture)
    {
        string dir = Path.Combine(Root, fixture);
        string model = Path.Combine(dir, "model");
        int[] ids = Qwen4EngineParityTests.ReadIds(dir);
        int layers = Qwen4Config.FromJson(File.ReadAllText(Path.Combine(model, "config.json"))).NumLayers;
        int split = layers / 2;
        using IBackend first = new CpuBackend();
        using IBackend second = new CpuBackend();
        using Qwen4Model single = Qwen4Model.Load(model, first);
        using Qwen4Model sharded = Qwen4Model.Load(model, Split(first, second, split, layers));
        float[] logits = sharded.Logits(ids);
        Qwen4EngineParityTests.AssertClose($"{fixture} sharded logits", Qwen4EngineParityTests.ReadExpected(dir, "logits"), logits);
        Qwen4EngineParityTests.AssertClose($"{fixture} sharded vs single-stage logits", single.Logits(ids), logits);
    }

    [Fact]
    public void EachLayer_RunsOnItsStageBackend()
    {
        string model = Path.Combine(Root, "tiny", "model");
        int layers = Qwen4Config.FromJson(File.ReadAllText(Path.Combine(model, "config.json"))).NumLayers;
        int split = layers / 2;
        using IBackend first = new CpuBackend();
        using IBackend second = new CpuBackend();
        using Qwen4Model sharded = Qwen4Model.Load(model, Split(first, second, split, layers));
        for (int i = 0; i < layers; i++)
        {
            Assert.Same(i < split ? first : second, sharded.LayerBackend(i));
        }
    }

    [Fact]
    public void Placement_RefusesAPlacementThatDoesNotCoverTheLayers()
    {
        string model = Path.Combine(Root, "tiny", "model");
        using IBackend cpu = new CpuBackend();
        ArgumentException ex = Assert.Throws<ArgumentException>(() => Qwen4Model.Load(model, new LlmPlacement([new LlmStage(cpu, 0, 2)])));
        Assert.Contains("covers 2 layers", ex.Message);
    }

    [Fact]
    public void Placement_RefusesANonQwen4BackendInAnyStageBeforeLoading()
    {
        string model = Path.Combine(Root, "tiny", "model");
        using IBackend cpu = new CpuBackend();
        IBackend other = DispatchProxy.Create<IBackend, Qwen4EngineParityTests.NonCpuBackendStub>();
        NotSupportedException ex = Assert.Throws<NotSupportedException>(() =>
            Qwen4Model.Load(model, new LlmPlacement([new LlmStage(cpu, 0, 2), new LlmStage(other, 2, 4)])));
        Assert.Contains("CPU and CUDA backends only", ex.Message);
    }

    [Fact]
    public void Placement_RefusesPackedMatricesOnACpuStageByItsLayers()
    {
        string model = Path.Combine(Root, "tiny", "model");
        Qwen4Weights loaded = Qwen4ReferenceModel.LoadWeights(model, null);
        Qwen4PackedQ8Tests.PackMatrices(loaded);
        using IBackend first = new CpuBackend();
        using IBackend second = new CpuBackend();
        NotSupportedException ex = Assert.Throws<NotSupportedException>(() =>
            Qwen4Model.FromWeights(Split(first, second, 2, 4), loaded));
        Assert.Contains("CPU backend (layers [0,2))", ex.Message);
        Assert.Contains("packed quantized weight", ex.Message);
        foreach (IDisposable d in loaded.Owned) d.Dispose();
    }

    private static LlmPlacement Split(IBackend first, IBackend second, int split, int layers) =>
        new([new LlmStage(first, 0, split), new LlmStage(second, split, layers)]);
}
