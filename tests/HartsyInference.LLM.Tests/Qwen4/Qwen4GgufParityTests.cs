using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.LLM.Qwen4;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>The qwen4exp GGUF route on the CPU: the tiny GGUF, written from the tiny HF fixture with llama.cpp's converter transforms, must give the same
/// transformers logits as the HF route, within the same tolerance. This checks the writer and the GGUF reader together against the reference.</summary>
public sealed class Qwen4GgufParityTests
{
    private static readonly string Root = Path.Combine(AppContext.BaseDirectory, "Fixtures", "Qwen4");

    [Fact]
    public void TinyGguf_Logits_MatchTransformers()
    {
        string tiny = Path.Combine(Root, "tiny");
        Qwen4Config cfg = Qwen4Config.FromJson(File.ReadAllText(Path.Combine(tiny, "model", "config.json")));
        using IBackend backend = new CpuBackend();
        Qwen4Weights weights = Qwen4GgufWeights.Load(Path.Combine(Root, "tiny_gguf", "tiny_qwen4exp_f32.gguf"), cfg);
        using Qwen4Model model = Qwen4Model.FromWeights(backend, weights);
        Qwen4EngineParityTests.AssertClose("gguf logits", Qwen4EngineParityTests.ReadExpected(tiny, "logits"),
            model.Logits(Qwen4EngineParityTests.ReadIds(tiny)));
    }
}
