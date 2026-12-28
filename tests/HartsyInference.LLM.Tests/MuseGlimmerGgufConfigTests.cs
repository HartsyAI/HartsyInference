using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.Gguf;
using HartsyInference.ModelAssets.Gguf.KeyMappers;
using Xunit;

namespace HartsyInference.LLM.Tests;

public sealed class MuseGlimmerGgufConfigTests
{
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void MuseGlimmerKeepsTheWindowPatternAndDistinctNorms(bool explicitPattern)
    {
        GgufMetadata metadata = new();
        metadata.Add("general.architecture", "muse-glimmer");
        metadata.Add("muse-glimmer.block_count", 3u);
        metadata.Add("muse-glimmer.embedding_length", 8u);
        metadata.Add("muse-glimmer.attention.head_count", 2u);
        metadata.Add("muse-glimmer.feed_forward_length", 16u);
        metadata.Add("muse-glimmer.attention.sliding_window", 2048u);
        if (explicitPattern) metadata.Add("muse-glimmer.attention.sliding_window_pattern", new[] { true, false, true });
        metadata.Add("muse-glimmer.final_logit_softcapping", 20f);
        metadata.Add("muse-glimmer.logit_scale", 0.2f);
        using Tensor embedding = new(new TensorShape(32, 8), DType.F32);
        using Tensor norm = new(new TensorShape(8), DType.F32);
        using Tensor gate = new(new TensorShape(8, 8), DType.F32);
        MuseGlimmerKeyMapper mapper = new();
        Assert.NotEqual(mapper.MapKey("blk.0.ffn_norm.weight"), mapper.MapKey("blk.0.post_attention_norm.weight"));
        Dictionary<string, Tensor> weights = new()
        {
            [mapper.MapKey("token_embd.weight")!] = embedding,
            [mapper.MapKey("blk.0.attn_gate.weight")!] = gate,
            [mapper.MapKey("blk.0.post_ffw_norm.weight")!] = norm,
        };

        TransformerConfig config = GgufConfigFactory.FromGguf(metadata, weights);

        Assert.Equal(new[] { false, explicitPattern, false }, Enumerable.Range(0, 3).Select(config.IsGlobalLayer));
        Assert.Equal(2048, config.SlidingWindow);
        Assert.True(config.NoRopeOnGlobalLayers);
        Assert.True(config.EmbeddingRmsNorm);
        Assert.True(config.SandwichNorm);
        Assert.True(config.AttnOutputGate);
        Assert.False(config.AttnHeadOutputNorm);
        Assert.False(config.PostAttnNormWeightless);
        Assert.Equal(1e-8f, config.PostNormEps);
        Assert.Equal(5f, config.LogitScale);
        Assert.Equal(20f, config.FinalLogitSoftcap);
    }
}
