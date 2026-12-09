using System.Text.Json;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Diffusion.Prompting;
using HartsyInference.ModelAssets.Tokenizers;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>Ovis-Image's prompt template, token window and row selection against diffusers' <c>OvisImagePipeline</c>. The ids come
/// from the Hugging Face <c>tokenizers</c> library on the model's own tokenizer.json and chat template
/// (<c>tests/python-reference/dump_ovis_image_tokens.py</c>); the row logic runs a tiny random Qwen3-shaped encoder.</summary>
public sealed class OvisImageTextConditioningTests
{
    private static JsonElement Fixture() =>
        JsonDocument.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "Fixtures", "ovis_image_tokens.json"))).RootElement;

    [Fact]
    public void TheConstantsMatchUpstream()
    {
        JsonElement fixture = Fixture();
        Assert.Equal(OvisImageTextConditioning.DescriptionPrefix, fixture.GetProperty("system_prompt").GetString());
        Assert.Equal(OvisImageTextConditioning.SkippedRows, fixture.GetProperty("user_prompt_begin_id").GetInt32());
        Assert.Equal(OvisImageTextConditioning.PromptRows, fixture.GetProperty("max_sequence_length").GetInt32());
        // The 28 dropped rows end at "background": the first kept row is the sentence's colon.
        Assert.Equal(OvisImageTextConditioning.SkippedRows, fixture.GetProperty("tokens_before_the_colon").GetInt32());
    }

    [Fact]
    public void TheTokenizerPadsOnTheRightAndTruncatesOnTheRight()
    {
        // The Ovis tokenizer_config.json names neither side, so transformers' defaults apply: right padding (the engine pads
        // with <|endoftext|> after the real tokens and the rows are taken from the front) and right truncation.
        JsonElement fixture = Fixture();
        Assert.True(fixture.GetProperty("padding_side_in_tokenizer_config").ValueKind is JsonValueKind.Null
            || fixture.GetProperty("padding_side_in_tokenizer_config").GetString() == "right");
        Assert.True(fixture.GetProperty("truncation_side_in_tokenizer_config").ValueKind is JsonValueKind.Null
            || fixture.GetProperty("truncation_side_in_tokenizer_config").GetString() == "right");
        using Qwen3Tokenizer tokenizer = OvisImageTextConditioning.CreateTokenizer();
        (int[] ids, int realLength) = OvisImageTextConditioning.Tokenize(tokenizer, "A red apple");
        Assert.All(ids[realLength..], id => Assert.Equal(Qwen3Tokenizer.BosTokenId, id));
        Assert.Equal(Qwen3Tokenizer.ImStartId, ids[0]);
    }

    [Fact]
    public void MoreThanTheWindowOfTokensIsRefused()
    {
        using CpuBackend backend = new();
        using LlamaStyleEncoder encoder = TinyEncoder(out _);
        Assert.Throws<ArgumentException>(() => OvisImageTextConditioning.EncodeTokens(backend, encoder, new int[OvisImageTextConditioning.WindowTokens + 1]));
    }

    [Fact]
    public void TheTokensMatchTheHuggingFaceTokenizer()
    {
        using Qwen3Tokenizer tokenizer = OvisImageTextConditioning.CreateTokenizer();
        foreach (JsonElement testCase in Fixture().GetProperty("cases").EnumerateArray())
        {
            string prompt = testCase.GetProperty("prompt").GetString()!;
            int[] expected = testCase.GetProperty("ids").EnumerateArray().Select(e => e.GetInt32()).ToArray();

            (int[] ids, int realLength) = OvisImageTextConditioning.Tokenize(tokenizer, prompt);

            Assert.Equal(OvisImageTextConditioning.WindowTokens, ids.Length);
            Assert.True(realLength == expected.Length, $"'{Shorten(prompt)}': {realLength} real tokens, diffusers' tokenizer gives {expected.Length}");
            Assert.Equal(expected, ids[..realLength]);
            Assert.All(ids[realLength..], id => Assert.Equal(Qwen3Tokenizer.BosTokenId, id));
        }
    }

    [Fact]
    public void ARealPromptReachesTheSkippedRowBoundary()
    {
        using Qwen3Tokenizer tokenizer = OvisImageTextConditioning.CreateTokenizer();
        (int[] ids, int realLength) = OvisImageTextConditioning.Tokenize(tokenizer, "A red apple on a table");
        // Row 28 is the colon, rows 29.. are the prompt: the opener, "user" and the newline lead the 28 dropped ids.
        Assert.Equal(Qwen3Tokenizer.ImStartId, ids[0]);
        Assert.True(realLength > OvisImageTextConditioning.SkippedRows + 5);
    }

    [Fact]
    [Trait("Category", "SyntheticSmoke")]
    public void TheRowsAreTheEncodersRowsFromTheTwentyEighthPaddedWithZeros()
    {
        using CpuBackend backend = new();
        using LlamaStyleEncoder encoder = TinyEncoder(out LlamaStyleEncoderConfig config);
        int[] real = Enumerable.Range(0, 40).Select(i => 3 + i % 17).ToArray();

        using Tensor expected = encoder.Encode(backend, [real]);
        using Tensor rows = OvisImageTextConditioning.EncodeTokens(backend, encoder, real);

        Assert.Equal(new TensorShape(1, OvisImageTextConditioning.PromptRows, config.HiddenSize), rows.Shape);
        ReadOnlySpan<float> actual = rows.AsReadOnlySpan<float>();
        ReadOnlySpan<float> encoded = expected.AsReadOnlySpan<float>();
        int kept = real.Length - OvisImageTextConditioning.SkippedRows;
        int h = config.HiddenSize;
        Assert.True(actual[..(kept * h)].SequenceEqual(encoded.Slice(OvisImageTextConditioning.SkippedRows * h, kept * h)));
        foreach (float value in actual[(kept * h)..])
            Assert.Equal(0f, value);
        Assert.Throws<InvalidOperationException>(() => OvisImageTextConditioning.EncodeTokens(backend, encoder, new int[OvisImageTextConditioning.SkippedRows]));
    }

    private static string Shorten(string text) => text.Length <= 40 ? text : text[..40] + "...";

    private static LlamaStyleEncoder TinyEncoder(out LlamaStyleEncoderConfig config)
    {
        config = new LlamaStyleEncoderConfig
        {
            HiddenSize = 8, NumLayers = 2, NumQueryHeads = 2, NumKvHeads = 1, HeadDim = 4, IntermediateSize = 16, VocabSize = 32,
            MaxPositionEmbeddings = 512, QkHeadNorm = true, AttentionBias = false,
        };
        Random rng = new(5);
        Dictionary<string, Tensor> weights = new(StringComparer.Ordinal);
        void Add(string key, float offset, float spread, params long[] dims)
        {
            Tensor tensor = new(new TensorShape(dims), DType.F32);
            Span<float> values = tensor.AsSpan<float>();
            for (int i = 0; i < values.Length; i++) values[i] = offset + (float)(rng.NextDouble() * 2 - 1) * spread;
            weights[key] = tensor;
        }
        int h = config.HiddenSize;
        Add("model.embed_tokens.weight", 0f, 0.8f, config.VocabSize, h);
        Add("model.norm.weight", 1f, 0.2f, h);
        for (int i = 0; i < config.NumLayers; i++)
        {
            string p = $"model.layers.{i}";
            Add($"{p}.input_layernorm.weight", 1f, 0.2f, h);
            Add($"{p}.post_attention_layernorm.weight", 1f, 0.2f, h);
            Add($"{p}.self_attn.q_proj.weight", 0f, 0.9f, config.QDim, h);
            Add($"{p}.self_attn.k_proj.weight", 0f, 0.9f, config.KvDim, h);
            Add($"{p}.self_attn.v_proj.weight", 0f, 0.9f, config.KvDim, h);
            Add($"{p}.self_attn.o_proj.weight", 0f, 0.9f, h, config.QDim);
            Add($"{p}.self_attn.q_norm.weight", 1f, 0.2f, config.HeadDim);
            Add($"{p}.self_attn.k_norm.weight", 1f, 0.2f, config.HeadDim);
            Add($"{p}.mlp.gate_proj.weight", 0f, 0.9f, config.IntermediateSize, h);
            Add($"{p}.mlp.up_proj.weight", 0f, 0.9f, config.IntermediateSize, h);
            Add($"{p}.mlp.down_proj.weight", 0f, 0.9f, h, config.IntermediateSize);
        }
        LlamaStyleEncoder encoder = new(config);
        encoder.LoadWeights(weights);
        return encoder;
    }
}
