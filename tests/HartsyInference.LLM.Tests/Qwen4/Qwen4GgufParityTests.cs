using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.LLM.Qwen4;
using HartsyInference.ModelAssets.Gguf;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>The qwen4exp GGUF route on the CPU: a tiny GGUF, written from a tiny HF fixture with llama.cpp's converter transforms, must give the same
/// transformers logits as the HF route, within the same tolerance. The config the GGUF declares must also match the HF config.</summary>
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

    [Theory]
    [InlineData("tiny", "tiny_qwen4exp_f32.gguf")]
    [InlineData("tiny_ple", "tiny_ple_qwen4exp_f32.gguf")]
    public void GgufConfig_MatchesTheHfConfig(string fixture, string gguf)
    {
        string dir = Path.Combine(Root, fixture);
        Qwen4Config hf = Qwen4Config.FromJson(File.ReadAllText(Path.Combine(dir, "model", "config.json")));
        using GgufModelLoader.LoadedGgufModel handle = GgufModelLoader.Load(Path.Combine(Root, "tiny_gguf", gguf));
        Qwen4Config fromGguf = Qwen4GgufConfig.Read(handle.Metadata, hf.VocabSize, Qwen4GgufWeights.PleTableWidth(handle.Weights));

        Assert.Equal(hf.HiddenSize, fromGguf.HiddenSize);
        Assert.Equal(hf.NumLayers, fromGguf.NumLayers);
        Assert.Equal(hf.NumHeads, fromGguf.NumHeads);
        Assert.Equal(hf.NumKvHeads, fromGguf.NumKvHeads);
        Assert.Equal(hf.HeadDim, fromGguf.HeadDim);
        Assert.Equal(hf.RotaryDim, fromGguf.RotaryDim);
        Assert.Equal(hf.LinearLayers, fromGguf.LinearLayers);
        Assert.Equal(hf.LinearKeyHeadDim, fromGguf.LinearKeyHeadDim);
        Assert.Equal(hf.LinearValueHeadDim, fromGguf.LinearValueHeadDim);
        Assert.Equal(hf.LinearNumKeyHeads, fromGguf.LinearNumKeyHeads);
        Assert.Equal(hf.LinearNumValueHeads, fromGguf.LinearNumValueHeads);
        Assert.Equal(hf.NumExperts, fromGguf.NumExperts);
        Assert.Equal(hf.NumExpertsPerTok, fromGguf.NumExpertsPerTok);
        Assert.Equal(hf.MoeIntermediateSize, fromGguf.MoeIntermediateSize);
        Assert.Equal(hf.SharedExpertIntermediateSize, fromGguf.SharedExpertIntermediateSize);
        Assert.Equal(hf.HcCount, fromGguf.HcCount);
        Assert.Equal(hf.HcLowRank, fromGguf.HcLowRank);
        Assert.Equal(hf.IndexerBudget, fromGguf.IndexerBudget);
        Assert.Equal(hf.IndexerHeads, fromGguf.IndexerHeads);
        Assert.Equal(hf.IndexerHeadDim, fromGguf.IndexerHeadDim);
        Assert.Equal(hf.PleLayers, fromGguf.PleLayers);
        Assert.Equal(hf.PleEmbedDim, fromGguf.PleEmbedDim);
        Assert.Equal(hf.PleConvKernel, fromGguf.PleConvKernel);
        Assert.Equal(hf.NgramSize, fromGguf.NgramSize);
        Assert.Equal(hf.HeadsPerNgram, fromGguf.HeadsPerNgram);
        Assert.Equal(hf.EosTokenId, fromGguf.EosTokenId);
        Assert.False(fromGguf.OutputGateSilu);
        Assert.Equal(hf.RopeTheta, fromGguf.RopeTheta);
        Assert.Equal(hf.RmsNormEps, fromGguf.RmsNormEps, 9);
        Assert.Equal(hf.LinearConvKernel, fromGguf.LinearConvKernel);
        Assert.Equal(hf.IndexerCompressRatio, fromGguf.IndexerCompressRatio);
        Assert.Equal(hf.IndexerKvHeads, fromGguf.IndexerKvHeads);

    }
}
