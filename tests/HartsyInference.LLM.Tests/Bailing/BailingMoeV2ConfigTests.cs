using System.Text.Json;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Rope;
using HartsyInference.LLM.Transformer;

namespace HartsyInference.LLM.Tests.Bailing;

/// <summary>The BailingMoeV2 config factory read against the published configs (committed under Fixtures/Bailing): every field the engine
/// reads, checked against the value the published file states, and each unsupported setting refused by name.</summary>
public sealed class BailingMoeV2ConfigTests
{
    private static JsonElement Load(string file)
    {
        string path = Path.Combine(AppContext.BaseDirectory, "Fixtures", "Bailing", file);
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(path));
        return doc.RootElement.Clone();
    }

    [Fact]
    public void MingImageTextEncoderConfigParsesEveryFieldAsPublished()
    {
        // The llm_config of inclusionAI's mllm/config.json (Ming-Image-0.2-Design); each assert names the published value it checks.
        TransformerConfig cfg = BailingMoeV2ConfigFactory.FromHuggingFace(Load("ming_image_mllm_config.json"));

        Assert.Equal(2048, cfg.HiddenSize);
        Assert.Equal(20, cfg.NumLayers);
        Assert.Equal(16, cfg.NumHeads);
        Assert.Equal(4, cfg.NumKvHeads);
        Assert.Equal(128, cfg.HeadDim);
        Assert.Equal(64, cfg.RotaryDim);                         // partial_rotary_factor 0.5 of head_dim 128
        Assert.Equal(64, cfg.EffRotaryDim);
        Assert.Equal(5_120, cfg.IntermediateSize);               // dense layer 0
        Assert.Equal(157_184, cfg.VocabSize);
        Assert.Equal(32_768, cfg.MaxPositionEmbeddings);
        Assert.Equal(600_000f, cfg.RopeTheta);
        Assert.Equal(1e-6f, cfg.RmsNormEps);
        Assert.False(cfg.AttentionBias);                         // use_qkv_bias false
        Assert.True(cfg.QkNorm);                                 // always on, whatever the flag says
        Assert.False(cfg.QkNormFullDim);                         // per-head norm over head_dim
        Assert.False(cfg.TieWordEmbeddings);                     // tie_word_embeddings false
        Assert.Equal(RopeStyle.SplitHalf, cfg.Rope);
        Assert.Equal(ActivationKind.Silu, cfg.Activation);
        Assert.Equal(NormPlacement.PreNorm, cfg.NormPlacement);
        Assert.Equal(RopeScaling.None, cfg.RopeScaling);         // video_rope with factor null: positions come from the caller
        Assert.Equal(0, cfg.SlidingWindowPattern);               // use_sliding_window false: sliding_window 4096 is not applied
        Assert.Equal(0, cfg.SlidingWindow);
        Assert.True(cfg.IsGlobalLayer(0) && cfg.IsGlobalLayer(19));
        Assert.Equal(1f, cfg.EmbeddingScale);

        MoeConfig moe = cfg.Moe!;
        Assert.Equal(256, moe.NumExperts);
        Assert.Equal(8, moe.NumExpertsPerTok);
        Assert.Equal(512, moe.MoeIntermediateSize);
        Assert.Equal(512, moe.SharedExpertIntermediateSize);     // num_shared_experts 1 of moe_intermediate_size 512
        Assert.Equal(1, moe.FirstDenseLayers);                   // first_k_dense_replace 1
        Assert.Equal(8, moe.ExpertGroupCount);                   // n_group
        Assert.Equal(4, moe.ExpertGroupUsedCount);               // topk_group
        Assert.True(moe.NormTopKProb);                           // norm_topk_prob
        Assert.Equal(2.5f, moe.RoutedScalingFactor);             // routed_scaling_factor
        Assert.Equal(MoeScoring.Sigmoid, moe.Scoring);
        Assert.Equal(RenormConvention.AddEpsilon, moe.RenormConvention);
        Assert.Equal(new[] { "gate", "image_gate" }, moe.RouterNames);   // router_type MultiRouter
        Assert.False(cfg.IsMoeLayer(0));
        Assert.True(cfg.IsMoeLayer(1));
    }

    [Fact]
    public void LingMini2_0ConfigParsesToThePresetWithOneGate()
    {
        // The text-only config.json of inclusionAI/Ling-mini-2.0: no router_type, so the single gate.
        TransformerConfig parsed = BailingMoeV2ConfigFactory.FromHuggingFace(Load("ling_mini_2_0_config.json"));
        TransformerConfig preset = BailingMoeV2ConfigFactory.LingMini2_0;

        Assert.Equal(preset.HiddenSize, parsed.HiddenSize);
        Assert.Equal(preset.NumLayers, parsed.NumLayers);
        Assert.Equal(preset.RotaryDim, parsed.RotaryDim);
        Assert.Equal(preset.VocabSize, parsed.VocabSize);
        Assert.Equal(preset.Moe!.RouterNames, parsed.Moe!.RouterNames);
        Assert.Null(parsed.Moe.RouterNames);
        Assert.Equal(preset.Moe.SharedExpertIntermediateSize, parsed.Moe.SharedExpertIntermediateSize);
    }

    [Fact]
    public void MingImageTextEncoderPresetMatchesItsPublishedConfig()
    {
        TransformerConfig parsed = BailingMoeV2ConfigFactory.FromHuggingFace(Load("ming_image_mllm_config.json"));
        TransformerConfig preset = BailingMoeV2ConfigFactory.MingImageTextEncoder;

        Assert.Equal(parsed.HiddenSize, preset.HiddenSize);
        Assert.Equal(parsed.RotaryDim, preset.RotaryDim);
        Assert.Equal(parsed.Moe!.RouterNames, preset.Moe!.RouterNames);
        Assert.Equal(parsed.Moe.RoutedScalingFactor, preset.Moe.RoutedScalingFactor);
    }

    [Fact]
    public void SlidingWindowEnabledIsRefused()
    {
        // The multimodal file's llm_config carries the flag; the factory reads it there.
        string json = Load("ming_image_mllm_config.json").GetProperty("llm_config").GetRawText()
            .Replace("\"use_sliding_window\": false", "\"use_sliding_window\": true", StringComparison.Ordinal);
        HartsyInferenceException ex = Assert.Throws<HartsyInferenceException>(() => BailingMoeV2ConfigFactory.FromHuggingFace(JsonDocument.Parse(json).RootElement));
        Assert.Contains("Sliding-window", ex.Message);
    }

    [Fact]
    public void TiedEmbeddingsAreRefused()
    {
        string json = Load("ling_mini_2_0_config.json").GetRawText().Replace("\"tie_word_embeddings\": false", "\"tie_word_embeddings\": true", StringComparison.Ordinal);
        HartsyInferenceException ex = Assert.Throws<HartsyInferenceException>(() => BailingMoeV2ConfigFactory.FromHuggingFace(JsonDocument.Parse(json).RootElement));
        Assert.Contains("tie_word_embeddings", ex.Message);
    }

    [Fact]
    public void UnsupportedRopeScalingIsRefused()
    {
        string json = Load("ling_mini_2_0_config.json").GetRawText().Replace("\"rope_scaling\": null", "\"rope_scaling\": {\"type\": \"linear\", \"factor\": 2.0}", StringComparison.Ordinal);
        HartsyInferenceException ex = Assert.Throws<HartsyInferenceException>(() => BailingMoeV2ConfigFactory.FromHuggingFace(JsonDocument.Parse(json).RootElement));
        Assert.Contains("rope_scaling", ex.Message);
    }

    [Fact]
    public void MissingRequiredFieldNamesTheField()
    {
        string json = Load("ling_mini_2_0_config.json").GetRawText().Replace("\"num_experts\": 256,", string.Empty, StringComparison.Ordinal);
        HartsyInferenceException ex = Assert.Throws<HartsyInferenceException>(() => BailingMoeV2ConfigFactory.FromHuggingFace(JsonDocument.Parse(json).RootElement));
        Assert.Contains("num_experts", ex.Message);
    }

    [Fact]
    public void NonSigmoidScoringIsRefused()
    {
        string json = Load("ling_mini_2_0_config.json").GetRawText().Replace("\"score_function\": \"sigmoid\"", "\"score_function\": \"softmax\"", StringComparison.Ordinal);
        HartsyInferenceException ex = Assert.Throws<HartsyInferenceException>(() => BailingMoeV2ConfigFactory.FromHuggingFace(JsonDocument.Parse(json).RootElement));
        Assert.Contains("score_function", ex.Message);
    }
}
