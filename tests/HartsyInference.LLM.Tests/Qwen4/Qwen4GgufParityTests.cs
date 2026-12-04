using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.LLM.Qwen4;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>The qwen4exp GGUF route on the CPU: a tiny GGUF, written from a tiny HF fixture with llama.cpp's converter transforms, must give the same
/// transformers logits as the HF route, within the same tolerance. This checks the writer and the GGUF reader together against the reference.</summary>
public sealed class Qwen4GgufParityTests
{
    private static readonly string Root = Path.Combine(AppContext.BaseDirectory, "Fixtures", "Qwen4");

    /// <param name="fixture">The HF fixture (config, expected logits, input ids).</param>
    /// <param name="gguf">The GGUF written from that fixture by <c>tests/python-reference/qwen4/make_tiny_qwen4exp.py</c>.</param>
    [Theory]
    [InlineData("tiny", "tiny_qwen4exp_f32.gguf")]
    [InlineData("tiny_ple", "tiny_ple_qwen4exp_f32.gguf")]
    public void TinyGguf_Logits_MatchTransformers(string fixture, string gguf)
    {
        string dir = Path.Combine(Root, fixture);
        Qwen4Config cfg = Qwen4Config.FromJson(File.ReadAllText(Path.Combine(dir, "model", "config.json")));
        using IBackend backend = new CpuBackend();
        Qwen4Weights weights = Qwen4GgufWeights.Load(Path.Combine(Root, "tiny_gguf", gguf), cfg);
        using Qwen4Model model = Qwen4Model.FromWeights(backend, weights);
        Qwen4EngineParityTests.AssertClose($"{fixture} gguf logits", Qwen4EngineParityTests.ReadExpected(dir, "logits"),
            model.Logits(Qwen4EngineParityTests.ReadIds(dir)));
    }
}
