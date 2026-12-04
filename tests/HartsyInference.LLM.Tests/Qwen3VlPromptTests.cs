using System.Text.Json;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Models.Qwen3Vl;
using Xunit;

namespace HartsyInference.LLM.Tests;

/// <summary>The Qwen3-VL chat pieces that fail silently: the processor's timestamp text, the placeholder expansion, and which
/// checkpoints the decoder accepts.</summary>
public sealed class Qwen3VlPromptTests
{
    [Theory]
    [InlineData(0.25, "0.2")]
    [InlineData(0.75, "0.8")]
    [InlineData(0.15, "0.1")]
    [InlineData(1.05, "1.1")]
    [InlineData(0.35, "0.3")]
    [InlineData(2.5, "2.5")]
    [InlineData(12.45, "12.4")]
    [InlineData(0.041666666666666664, "0.0")]
    public void FormatTenths_MatchesPythonFormat(double value, string python) =>
        Assert.Equal(python, Qwen3VlPrompt.FormatTenths(value));

    [Fact]
    public void Timestamps_PadOddFramesWithTheLastAndAverageEachPatch()
    {
        // transformers' _calculate_timestamps([0, 1, 2], fps=24, merge_size=2): indices padded to [0, 1, 2, 2].
        double[] t = Qwen3VlPrompt.Timestamps([0, 1, 2], 24, 2);
        Assert.Equal([0.5 / 24, 2.0 / 24], t);
    }

    [Fact]
    public void Video_LeadsEachBlockWithItsTimestamp()
    {
        string text = Qwen3VlPrompt.Video(2, [0.25, 1.0]);
        Assert.Equal("<0.2 seconds><|vision_start|><|video_pad|><|video_pad|><|vision_end|>"
            + "<1.0 seconds><|vision_start|><|video_pad|><|video_pad|><|vision_end|>", text);
    }

    [Fact]
    public void UserTurn_MatchesTheChatTemplate()
    {
        Assert.Equal("<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n", Qwen3VlPrompt.UserTurn("Hi"));
        Assert.Equal("<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n",
            Qwen3VlPrompt.UserTurn("Hi", "S"));
    }

    [Fact]
    public void Config_RefusesTheMoeRelease()
    {
        using JsonDocument doc = JsonDocument.Parse("""{"model_type":"qwen3_vl_moe","text_config":{},"vision_config":{}}""");
        Assert.Throws<HartsyInferenceException>(() => Qwen3VlConfig.FromJson(doc.RootElement));
    }

    /// <summary>transformers 4.57.1 ties by <c>get_text_config().tie_word_embeddings</c>, whose default is false; the top-level flag is not read.</summary>
    [Theory]
    [InlineData("""{"tie_word_embeddings":true}""", false, true)]
    [InlineData("""{"tie_word_embeddings":false}""", true, false)]
    [InlineData("""{}""", true, false)]
    public void Config_TiesByTheTextConfig(string textTie, bool topTie, bool expected)
    {
        string text = textTie.TrimEnd('}') + (textTie == "{}" ? "" : ",")
            + "\"hidden_size\":64,\"num_attention_heads\":4,\"num_hidden_layers\":2,\"intermediate_size\":96,\"vocab_size\":320,"
            + "\"rope_scaling\":{\"mrope_section\":[6,5,5],\"mrope_interleaved\":true}}";
        string json = $$"""{"model_type":"qwen3_vl","tie_word_embeddings":{{(topTie ? "true" : "false")}},"text_config":{{text}},"vision_config":{"deepstack_visual_indexes":[1,2,3]},"image_token_id":1,"video_token_id":2,"vision_start_token_id":3,"vision_end_token_id":4}""";
        using JsonDocument doc = JsonDocument.Parse(json);
        Assert.Equal(expected, Qwen3VlConfig.FromJson(doc.RootElement).Text.TieWordEmbeddings);
    }

    [Fact]
    public void Decoder_RefusesAnUntiedCheckpointWithoutLmHead()
    {
        Qwen3VlConfig config = Qwen3VlConfig.FromFile(Path.Combine(AppContext.BaseDirectory, "Fixtures", "Qwen3Vl", "config.json"));
        Assert.False(config.Text.TieWordEmbeddings);
        using Tensor embed = new(new TensorShape(config.Text.VocabSize, config.Text.HiddenSize), DType.F32);
        using Tensor norm = new(new TensorShape(config.Text.HiddenSize), DType.F32);
        Dictionary<string, Tensor> weights = new()
        {
            ["model.language_model.embed_tokens.weight"] = embed,
            ["model.language_model.norm.weight"] = norm,
        };
        InvalidDataException e = Assert.Throws<InvalidDataException>(() => Qwen3VlTextDecoder.FromWeights(weights, config));
        Assert.Contains("lm_head", e.Message);
        // A truncated text-encoder build (no final norm, as MiniMax-H3's 50-layer file) is refused by name too.
        weights.Remove("model.language_model.norm.weight");
        Assert.Contains("final norm", Assert.Throws<InvalidDataException>(() => Qwen3VlTextDecoder.FromWeights(weights, config)).Message);
    }
}
