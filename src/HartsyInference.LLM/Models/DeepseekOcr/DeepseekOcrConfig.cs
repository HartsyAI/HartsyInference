using System.Text.Json;
using HartsyInference.Core.Exceptions;
using HartsyInference.LLM.Transformer;

namespace HartsyInference.LLM.Models.DeepseekOcr;

/// <summary>A DeepSeek-OCR-family <c>config.json</c> (<c>model_type</c> <c>deepseek_vl_v2</c>, architecture <c>DeepseekOCRForCausalLM</c>;
/// Unlimited-SVG lists it beside its own architecture name): a small DeepSeek-V2 MoE text decoder behind a DeepEncoder vision tower.
/// Only the text side and the projector width are read here; the tower's shape is fixed by <c>HartsyInference.Vision</c>.</summary>
public sealed record DeepseekOcrConfig
{
    /// <summary>The <c>model_type</c> these checkpoints declare.</summary>
    public const string ModelType = "deepseek_vl_v2";

    /// <summary>The architecture name that marks the DeepSeek-OCR layout.</summary>
    public const string ArchitectureName = "DeepseekOCRForCausalLM";

    /// <summary>The architecture name Unlimited-SVG lists beside <see cref="ArchitectureName"/>.</summary>
    public const string UnlimitedSvgArchitectureName = "UnlimitedSVGForCausalLM";

    /// <summary>The decoder: DeepSeek-V2 attention without MLA (plain multi-head attention) and a mixture-of-experts feed-forward after the
    /// first dense layers.</summary>
    public required TransformerConfig Text { get; init; }

    /// <summary>Width of the vision features the projector reads (SAM output concatenated with CLIP's patch tokens).</summary>
    public required int ProjectorInputDim { get; init; }

    /// <summary>True when <paramref name="config"/> declares the DeepSeek-OCR layout, so a caller can pick the loader before parsing it.</summary>
    public static bool Matches(JsonElement config)
    {
        if (!config.TryGetProperty("model_type", out JsonElement type) || type.ValueKind != JsonValueKind.String
            || !string.Equals(type.GetString(), ModelType, StringComparison.Ordinal))
            return false;
        if (!config.TryGetProperty("architectures", out JsonElement architectures) || architectures.ValueKind != JsonValueKind.Array)
            return false;
        foreach (JsonElement a in architectures.EnumerateArray())
        {
            if (a.ValueKind == JsonValueKind.String && string.Equals(a.GetString(), ArchitectureName, StringComparison.Ordinal))
                return true;
        }
        return false;
    }

    /// <summary>True when <paramref name="config"/> declares the Unlimited-SVG head (<c>UnlimitedSVGForCausalLM</c>) beside the DeepSeek-OCR layout: the
    /// image-to-SVG prompt is only right for that model, a plain DeepSeek-OCR folder is another one.</summary>
    public static bool IsUnlimitedSvg(JsonElement config)
    {
        if (!Matches(config) || !config.TryGetProperty("architectures", out JsonElement architectures))
            return false;
        foreach (JsonElement a in architectures.EnumerateArray())
        {
            if (a.ValueKind == JsonValueKind.String && string.Equals(a.GetString(), UnlimitedSvgArchitectureName, StringComparison.Ordinal))
                return true;
        }
        return false;
    }

    /// <exception cref="HartsyInferenceException">The config is not a DeepSeek-OCR one, lacks a field, or asks for a layout the decoder does not run
    /// (MLA attention, rope scaling, group-limited routing).</exception>
    public static DeepseekOcrConfig FromHuggingFace(JsonElement config)
    {
        if (!Matches(config))
            throw new HartsyInferenceException($"DeepSeek-OCR config: model_type must be '{ModelType}' with architecture '{ArchitectureName}'.");
        HfConfigFields root = new(config, "config", "DeepSeek-OCR");
        HfConfigFields text = root.Object("language_config");
        JsonElement languageElement = config.GetProperty("language_config");
        // An absent use_mla means true upstream (DeepseekV2Config), so the checkpoint has to say false.
        if (text.Bool("use_mla", true))
            throw new HartsyInferenceException("DeepSeek-OCR config: language_config.use_mla must be false; the engine runs the plain multi-head variant.");
        string activation = text.OptionalString("hidden_act") ?? "silu";
        if (!string.Equals(activation, "silu", StringComparison.Ordinal))
            throw new HartsyInferenceException($"DeepSeek-OCR config: hidden_act '{activation}' is not supported (silu only).");
        if (text.Bool("attention_bias", false))
            throw new HartsyInferenceException("DeepSeek-OCR config: attention_bias is not supported.");
        if (languageElement.TryGetProperty("rope_scaling", out JsonElement scaling) && scaling.ValueKind != JsonValueKind.Null)
            throw new HartsyInferenceException("DeepSeek-OCR config: rope_scaling is not supported.");
        string topk = text.OptionalString("topk_method") ?? "greedy";
        if (!string.Equals(topk, "greedy", StringComparison.Ordinal) || text.Int("n_group", 1) != 1)
            throw new HartsyInferenceException($"DeepSeek-OCR config: only greedy routing without groups is supported, got '{topk}' with n_group {text.Int("n_group", 1)}.");
        string scoring = text.OptionalString("scoring_func") ?? "softmax";
        if (!string.Equals(scoring, "softmax", StringComparison.Ordinal))
            throw new HartsyInferenceException($"DeepSeek-OCR config: scoring_func '{scoring}' is not supported (softmax only).");
        if (text.Int("moe_layer_freq", 1) != 1)
            throw new HartsyInferenceException("DeepSeek-OCR config: moe_layer_freq other than 1 is not supported.");

        int hidden = text.Int("hidden_size");
        int heads = text.Int("num_attention_heads");
        int shared = text.Int("n_shared_experts", 0);
        int moeIntermediate = text.Int("moe_intermediate_size");
        TransformerConfig decoder = new()
        {
            HiddenSize = hidden,
            NumLayers = text.Int("num_hidden_layers"),
            NumHeads = heads,
            NumKvHeads = text.Int("num_key_value_heads", heads),
            HeadDim = hidden / heads,
            IntermediateSize = text.Int("intermediate_size"),
            VocabSize = text.Int("vocab_size"),
            MaxPositionEmbeddings = text.Int("max_position_embeddings"),
            RopeTheta = (float)text.Double("rope_theta", 10000d),
            RmsNormEps = (float)text.Double("rms_norm_eps", 1e-6d),
            TieWordEmbeddings = false,
            Architecture = "deepseek-ocr",
            Moe = new MoeConfig
            {
                NumExperts = text.Int("n_routed_experts"),
                NumExpertsPerTok = text.Int("num_experts_per_tok"),
                MoeIntermediateSize = moeIntermediate,
                NormTopKProb = text.Bool("norm_topk_prob", false),
                Scoring = MoeScoring.Softmax,
                SharedExpertIntermediateSize = shared * moeIntermediate,
                FirstDenseLayers = text.Int("first_k_dense_replace", 0),
                RoutedScalingFactor = (float)text.Double("routed_scaling_factor", 1d),
            },
        };
        return new DeepseekOcrConfig { Text = decoder, ProjectorInputDim = root.Object("projector_config").Int("input_dim") };
    }
}
