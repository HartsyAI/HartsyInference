using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Qwen4;
using HartsyInference.LLM.Transformer;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>The mapped-weight load keeps the checkpoint's projection matrices as safetensors views in their stored dtype instead of
/// decoding them to F32. On the CPU lane the fixtures are small enough that both loads run, and the mapped trunk must produce the
/// same logits as the F32 reference load and the transformers fixtures — the comparison has power through the existing negative
/// control in <see cref="Qwen4EngineParityTests"/>.</summary>
public sealed class Qwen4MappedWeightsTests
{
    private static readonly string Root = Path.Combine(AppContext.BaseDirectory, "Fixtures", "Qwen4");
    private const float Tolerance = 1e-3f;

    [Theory]
    [InlineData("tiny")]
    [InlineData("tiny_ple")]
    [InlineData("tiny_sparse")]
    public void Cpu_MappedWeights_MatchTransformersAndTheF32Load(string fixture)
    {
        string dir = Path.Combine(Root, fixture);
        int[] ids = Qwen4EngineParityTests.ReadIds(dir);
        using IBackend backend = new CpuBackend();
        using Qwen4Model reference = Qwen4Model.Load(Path.Combine(dir, "model"), backend);
        using Qwen4Model mapped = Qwen4Model.LoadMapped(Path.Combine(dir, "model"), backend);
        float[] logits = mapped.Logits(ids);
        Qwen4EngineParityTests.AssertClose($"{fixture} mapped logits", Qwen4EngineParityTests.ReadExpected(dir, "logits"), logits);
        Qwen4EngineParityTests.AssertClose($"{fixture} mapped vs F32 logits", reference.Logits(ids), logits);
    }

    [Fact]
    public void PreloadAndExecutionShareBothF32RouterCopies()
    {
        using IBackend backend = new CpuBackend();
        using Qwen4Model model = Qwen4Model.LoadMapped(Path.Combine(Root, "tiny_ple", "model"), backend);
        for (int layer = 0; layer < model.Config.NumLayers; layer++)
        {
            Tensor[] dense = [.. model.MoeBlock(layer)!.EnumerateDenseWeights()];
            HashSet<Tensor> planned = [.. model.EnumerateStageDenseGroups(layer, layer + 1, last: false).SelectMany(group => group)];
            Assert.Equal(DType.F32, dense[0].DType);
            Assert.Equal(DType.F32, dense[^1].DType);
            Assert.All(dense, tensor => Assert.Contains(tensor, planned));
        }
    }

    [Fact]
    public void Cpu_MappedWeights_SplitPlacement_MatchesTheF32Load()
    {
        string dir = Path.Combine(Root, "tiny_sparse");
        string model = Path.Combine(dir, "model");
        int[] ids = Qwen4CachedDecodeTests.SequenceOf(Qwen4EngineParityTests.ReadIds(dir));
        int layers = Qwen4Config.FromJson(File.ReadAllText(Path.Combine(model, "config.json"))).NumLayers;
        int split = layers / 2;
        using IBackend backend = new CpuBackend();
        using Qwen4Model reference = Qwen4Model.Load(model, backend);
        using IBackend first = new CpuBackend();
        using IBackend second = new CpuBackend();
        LlmPlacement placement = new([new LlmStage(first, 0, split), new LlmStage(second, split, layers)]);
        Qwen4LoadOptions resident = new() { ResidentWeights = true };
        using Qwen4Model mapped = Qwen4Model.LoadMapped(model, placement, resident);
        Qwen4EngineParityTests.AssertClose("mapped split vs F32 logits", reference.Logits(ids), mapped.Logits(ids));
    }

    [Fact]
    public void MappedWeights_CachedDecode_MatchesFullRecompute()
    {
        string dir = Path.Combine(Root, "tiny_sparse");
        string model = Path.Combine(dir, "model");
        int[] ids = Qwen4CachedDecodeTests.SequenceOf(Qwen4EngineParityTests.ReadIds(dir));
        using IBackend backend = new CpuBackend();
        using Qwen4Model mapped = Qwen4Model.LoadMapped(model, backend);
        Qwen4CachedDecodeTests.AssertCachedMatchesFull(mapped, ids, Qwen4CachedDecodeTests.ChunksFor("prefill-then-decode", ids.Length));
    }
}
