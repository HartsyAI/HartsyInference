using System.Text.Json;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.Gguf;
using Xunit;

namespace HartsyInference.LLM.Tests.Looped;

/// <summary>How a Nanbeige checkpoint says its stack loops: the GGUF keys <c>nanbeige.num_loops</c> and <c>nanbeige.skip_loop_final_norm</c>, and the Hugging Face <c>config.json</c> fields, with the same loop count rule as the
/// checkpoint's own modeling code. A file that asks for something the engine does not implement is refused by name.</summary>
public sealed class NanbeigeConfigTests
{
    private static GgufMetadata Gguf(string arch, uint? loops, bool? skipNorm)
    {
        GgufMetadata m = new();
        m.Add("general.architecture", arch);
        m.Add($"{arch}.block_count", 3u);
        m.Add($"{arch}.embedding_length", 16u);
        m.Add($"{arch}.attention.head_count", 4u);
        m.Add($"{arch}.attention.head_count_kv", 2u);
        m.Add($"{arch}.feed_forward_length", 32u);
        if (loops is not null) m.Add($"{arch}.num_loops", loops.Value);
        if (skipNorm is not null) m.Add($"{arch}.skip_loop_final_norm", skipNorm.Value);
        return m;
    }

    private static Dictionary<string, Tensor> Weights() => new() { ["model.embed_tokens.weight"] = new Tensor(new TensorShape(32, 16), DType.F32) };

    [Fact]
    public void Gguf_NumLoops_ReachesTheConfig()
    {
        TransformerConfig config = GgufConfigFactory.FromGguf(Gguf("nanbeige", 2u, false), Weights());

        Assert.Equal(2, config.LoopCount);
        Assert.False(config.SkipLoopFinalNorm);
        Assert.Equal(3, config.NumLayers);
    }

    [Fact]
    public void Gguf_SkipLoopFinalNorm_ReachesTheConfig()
    {
        TransformerConfig config = GgufConfigFactory.FromGguf(Gguf("nanbeige", 3u, true), Weights());

        Assert.Equal(3, config.LoopCount);
        Assert.True(config.SkipLoopFinalNorm);
    }

    [Fact]
    public void Gguf_OfAnArchitectureWithoutLoops_IsASingleVisit()
    {
        TransformerConfig config = GgufConfigFactory.FromGguf(Gguf("llama", null, null), Weights());

        Assert.Equal(1, config.LoopCount);
        Assert.False(config.SkipLoopFinalNorm);
    }

    [Fact]
    public void Gguf_Nanbeige_WithoutNumLoops_IsRefusedByName()
    {
        InvalidDataException ex = Assert.Throws<InvalidDataException>(() => GgufConfigFactory.FromGguf(Gguf("nanbeige", null, null), Weights()));

        Assert.Contains("nanbeige.num_loops", ex.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void Gguf_Nanbeige_PairsRopeDimensionsLikeLlama()
    {
        // llama.cpp converts nanbeige like Llama (permuted Q/K, interleaved pairs); split-half pairing gave plausible-looking wrong logits (log-probability off by 2.1 on the first prompt, 2026-12-16).
        Assert.Equal(RopeStyle.Interleaved, GgufConfigFactory.FromGguf(Gguf("nanbeige", 2u, false), Weights()).Rope);
    }

    [Fact]
    public void Gguf_ZeroLoops_IsRefused()
    {
        Assert.Throws<InvalidDataException>(() => GgufConfigFactory.FromGguf(Gguf("nanbeige", 0u, false), Weights()));
    }

    private const string Released = """
        {"model_type":"nanbeige","hidden_size":3072,"num_hidden_layers":22,"num_attention_heads":48,"num_key_value_heads":8,"head_dim":128,
         "intermediate_size":10752,"vocab_size":166144,"max_position_embeddings":524288,"rope_theta":120000000,"rms_norm_eps":1e-05,
         "attention_bias":false,"tie_word_embeddings":false,"hidden_act":"silu","pretraining_tp":1,"rope_scaling":null,
         "num_loops":2,"loop_loss_weights":[],"skip_loop_final_norm":false}
        """;

    private static TransformerConfig Read(string json)
    {
        using JsonDocument doc = JsonDocument.Parse(json);
        return NanbeigeHfConfigReader.FromHuggingFace(doc.RootElement);
    }

    [Fact]
    public void HuggingFace_ReleasedConfig_ReadsEveryField()
    {
        TransformerConfig c = Read(Released);

        Assert.Equal(22, c.NumLayers);
        Assert.Equal(2, c.LoopCount);
        Assert.False(c.SkipLoopFinalNorm);
        Assert.Equal(3072, c.HiddenSize);
        Assert.Equal(48, c.NumHeads);
        Assert.Equal(8, c.NumKvHeads);
        Assert.Equal(128, c.HeadDim);
        Assert.Equal(10752, c.IntermediateSize);
        Assert.Equal(166144, c.VocabSize);
        Assert.Equal(1.2e8f, c.RopeTheta);
        Assert.False(c.QkNorm);
        Assert.False(c.AttentionBias);
        Assert.False(c.TieWordEmbeddings);
    }

    [Fact]
    public void HuggingFace_LossWeights_SetTheLoopCountTheWayTheModelingCodeDoes()
    {
        TransformerConfig c = Read(Released.Replace("\"loop_loss_weights\":[]", "\"loop_loss_weights\":[0.5,0.5,1.0]"));

        Assert.Equal(4, c.LoopCount);
    }

    [Fact]
    public void HuggingFace_SkipLoopFinalNorm_IsReadOnlyForALoopedStack()
    {
        Assert.True(Read(Released.Replace("\"skip_loop_final_norm\":false", "\"skip_loop_final_norm\":true")).SkipLoopFinalNorm);
        Assert.False(Read(Released.Replace("\"num_loops\":2", "\"num_loops\":1").Replace("\"skip_loop_final_norm\":false", "\"skip_loop_final_norm\":true")).SkipLoopFinalNorm);
    }

    [Theory]
    [InlineData("\"model_type\":\"nanbeige\"", "\"model_type\":\"llama\"", "model_type")]
    [InlineData("\"rope_scaling\":null", "\"rope_scaling\":{\"type\":\"linear\",\"factor\":2.0}", "rope_scaling")]
    [InlineData("\"hidden_act\":\"silu\"", "\"hidden_act\":\"gelu\"", "hidden_act")]
    [InlineData("\"pretraining_tp\":1", "\"pretraining_tp\":2", "pretraining_tp")]
    public void HuggingFace_AnUnimplementedFeature_IsRefusedByName(string released, string replacement, string expectedInMessage)
    {
        HartsyInferenceException ex = Assert.Throws<HartsyInferenceException>(() => Read(Released.Replace(released, replacement)));

        Assert.Contains(expectedInMessage, ex.Message, StringComparison.Ordinal);
    }
}
