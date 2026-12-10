using HartsyInference.Cuda;
using HartsyInference.LLM.Qwen4;
using HartsyInference.LLM.Tests.Parity;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>The engine's Qwen4 model on the CUDA backend must match the same transformers fixtures as the CPU path, within the same
/// 1e-3 absolute tolerance: every residual stream and the logits. A lane with no CUDA device reports the test as skipped.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class Qwen4CudaParityTests
{
    private static readonly string Root = Path.Combine(AppContext.BaseDirectory, "Fixtures", "Qwen4");

    [CudaFact]
    public void Cuda_Logits_MatchTransformers_Tiny() => AssertLogits("tiny");

    [CudaFact]
    public void Cuda_Logits_MatchTransformers_TinyPle() => AssertLogits("tiny_ple");

    [CudaFact]
    public void Cuda_Logits_MatchTransformers_TinySparse() => AssertLogits("tiny_sparse");

    [CudaFact]
    public void Cuda_ResidualStreams_MatchTransformers_EveryLayer_Tiny()
    {
        string dir = Path.Combine(Root, "tiny");
        int layers = ReadLayers(dir);
        using HartsyInference.Core.Backends.IBackend backend = new CudaBackend(0, CudaPtxDirectory.Resolve());
        using Qwen4Model model = Qwen4Model.Load(Path.Combine(dir, "model"), backend);
        float[][] streams = model.Streams(Qwen4EngineParityTests.ReadIds(dir));
        Assert.Equal(layers, streams.Length);
        for (int i = 0; i < layers; i++)
        {
            Qwen4EngineParityTests.AssertClose($"layer_{i}", Qwen4EngineParityTests.ReadExpected(dir, $"layer_{i}"), streams[i]);
        }
    }

    private static void AssertLogits(string fixture)
    {
        string dir = Path.Combine(Root, fixture);
        using HartsyInference.Core.Backends.IBackend backend = new CudaBackend(0, CudaPtxDirectory.Resolve());
        using Qwen4Model model = Qwen4Model.Load(Path.Combine(dir, "model"), backend);
        Qwen4EngineParityTests.AssertClose($"{fixture} logits", Qwen4EngineParityTests.ReadExpected(dir, "logits"),
            model.Logits(Qwen4EngineParityTests.ReadIds(dir)));
    }

    private static int ReadLayers(string dir)
    {
        using System.Text.Json.JsonDocument doc = System.Text.Json.JsonDocument.Parse(File.ReadAllText(Path.Combine(dir, "meta.json")));
        return doc.RootElement.GetProperty("num_layers").GetInt32();
    }
}
