using System.Text.Json;
using HartsyInference.Core.Exceptions;

namespace HartsyInference.LLM.Transformer;

/// <summary>Builds the <see cref="TransformerConfig"/> of a BailingMoeV2 (Ling 2.0) text model: the Ling-mini-2.0 checkpoint, and the <c>llm_config</c> of the
/// Ming-Image text encoder. The Comfy-Org single-file checkpoints carry no config, so the config comes from the published JSON or from
/// <see cref="LingMini2_0"/>. Every field the engine reads is checked, and any value the engine does not implement is refused by name.</summary>
/// <remarks>Sliding-window attention stays off even though <c>sliding_window</c> is populated (4096): the flag <c>use_sliding_window</c> decides, and it
/// must be false. Q/K RMSNorm is always on, as upstream applies it whatever the flag says; a missing norm weight is a load error.</remarks>
public static class BailingMoeV2ConfigFactory
{
    /// <summary>The gate that every row routes through, and the one routers <c>MultiRouter</c> adds for the query rows of a Ming-Image prompt.</summary>
    public static readonly IReadOnlyList<string> MultiRouterNames = ["gate", "image_gate"];

    /// <summary>The published Ling-mini-2.0 text configuration (<c>inclusionAI/Ling-mini-2.0</c> <c>config.json</c>), as the engine reads it.
    /// A single <c>gate</c> router, since that checkpoint has no <c>MultiRouter</c>.</summary>
    public static TransformerConfig LingMini2_0 => Build(
        numLayers: 20, hiddenSize: 2_048, numHeads: 16, numKvHeads: 4, headDim: 128, intermediateSize: 5_120, vocabSize: 157_184,
        maxPositions: 32_768, ropeTheta: 600_000f, rmsNormEps: 1e-6f, rotaryDim: 64, routerNames: null);

    /// <summary>The Ming-Image-0.2 text encoder (the <c>llm_config</c> of inclusionAI's <c>mllm/config.json</c>): the same network, with the
    /// <c>MultiRouter</c> the Ming query rows need.</summary>
    public static TransformerConfig MingImageTextEncoder => Build(
        numLayers: 20, hiddenSize: 2_048, numHeads: 16, numKvHeads: 4, headDim: 128, intermediateSize: 5_120, vocabSize: 157_184,
        maxPositions: 32_768, ropeTheta: 600_000f, rmsNormEps: 1e-6f, rotaryDim: 64, routerNames: MultiRouterNames);

    /// <summary>Reads a BailingMoeV2 config: the <c>llm_config</c> object of a multimodal Ming checkpoint, or a text-only <c>config.json</c>.</summary>
    /// <exception cref="HartsyInferenceException">A field is missing, has the wrong type, or holds a value the engine does not implement.</exception>
    public static TransformerConfig FromHuggingFace(JsonElement root)
    {
        JsonElement config = root.TryGetProperty("llm_config", out JsonElement nested) && nested.ValueKind == JsonValueKind.Object ? nested : root;
        HfConfigFields r = new(config, "config", "BailingMoeV2");

        string? modelType = r.OptionalString("model_type");
        if (modelType is not null && modelType is not ("bailing_moe" or "bailing_moe_v2"))
            throw new HartsyInferenceException($"BailingMoeV2 config: model_type is '{modelType}', not 'bailing_moe' or 'bailing_moe_v2'.");

        int hidden = r.Int("hidden_size");
        int numHeads = r.Int("num_attention_heads");
        int numKvHeads = r.Int("num_key_value_heads");
        int headDim = r.Int("head_dim", hidden / numHeads);
        if (headDim * numHeads <= 0 || numHeads % numKvHeads != 0)
            throw new HartsyInferenceException($"BailingMoeV2 config: {numHeads} query heads do not group over {numKvHeads} key/value heads.");

        // Partial rotary: rotary_dim = head_dim * partial_rotary_factor, rotated from the leading dims (split-half, as upstream rotate_half).
        double factor = r.Double("partial_rotary_factor", 1d);
        if (factor is <= 0d or > 1d) throw new HartsyInferenceException($"BailingMoeV2 config: partial_rotary_factor {factor} must lie in (0, 1].");
        int rotaryDim = (int)(headDim * factor);
        if (rotaryDim % 2 != 0) throw new HartsyInferenceException($"BailingMoeV2 config: the rotary dimension {rotaryDim} must be even.");

        // Every field below is one the engine's BailingMoeV2 path implements. A different value is refused, not approximated.
        RequireFalse(r, "use_sliding_window", "Sliding-window attention is not built; the populated sliding_window does not enable it.");
        RequireFalse(r, "tie_word_embeddings", "tie_word_embeddings is not built: the LM head is a separate tensor.");
        RequireFalse(r, "use_bias", "Linear bias is not built.");
        RequireFalse(r, "use_qkv_bias", "QKV bias is not built.");
        RequireFalse(r, "norm_head", "norm_head is not built.");
        RequireFalse(r, "norm_softmax", "norm_softmax is not built.");
        RequireZero(r, "attention_dropout");
        RequireZero(r, "embedding_dropout");
        RequireZero(r, "output_dropout");
        RequireZero(r, "num_nextn_predict_layers", "Multi-token prediction layers are not built.");
        string? activation = r.OptionalString("hidden_act");
        if (activation is not null && activation != "silu")
            throw new HartsyInferenceException($"BailingMoeV2 config: hidden_act is '{activation}', not 'silu'.");
        string? scoring = r.OptionalString("score_function");
        if (scoring is not null && scoring != "sigmoid")
            throw new HartsyInferenceException($"BailingMoeV2 config: score_function is '{scoring}', not 'sigmoid'.");
        string? routerType = r.OptionalString("router_type");
        if (routerType is not null && routerType != "MultiRouter")
            throw new HartsyInferenceException($"BailingMoeV2 config: router_type is '{routerType}', not 'MultiRouter'.");
        if (!r.Bool("use_expert_bias", r.Bool("moe_router_enable_expert_bias", true)))
            throw new HartsyInferenceException("BailingMoeV2 config: the expert bias is required; the router selects with it.");

        JsonElement rope = config.TryGetProperty("rope_scaling", out JsonElement rs) ? rs : default;
        if (rope.ValueKind is not (JsonValueKind.Undefined or JsonValueKind.Null))
        {
            // video_rope is the three-axis position layout the caller builds through MultimodalRope; the rotary table itself is unscaled.
            string? type = rope.TryGetProperty("type", out JsonElement t) && t.ValueKind == JsonValueKind.String ? t.GetString()
                : rope.TryGetProperty("rope_type", out JsonElement rt) && rt.ValueKind == JsonValueKind.String ? rt.GetString() : null;
            bool factorNull = !rope.TryGetProperty("factor", out JsonElement f) || f.ValueKind == JsonValueKind.Null;
            if (type != "video_rope" || !factorNull)
                throw new HartsyInferenceException($"BailingMoeV2 config: rope_scaling {rope.GetRawText()} is not built; only a null factor with type video_rope.");
        }

        int experts = r.Int("num_experts");
        int moeIntermediate = r.Int("moe_intermediate_size");
        int numShared = r.Int("num_shared_experts", 0);
        int sharedIntermediate = moeIntermediate * numShared;
        if (r.OptionalInt("moe_shared_expert_intermediate_size") is { } published && published != sharedIntermediate)
            throw new HartsyInferenceException($"BailingMoeV2 config: moe_shared_expert_intermediate_size {published} is not {numShared} shared experts of {moeIntermediate}.");
        if (numShared > 1) throw new HartsyInferenceException("BailingMoeV2 config: more than one shared expert is not built.");
        double routedKey = r.Double("routed_scaling_factor", double.NaN);
        float scale = (float)(double.IsNaN(routedKey) ? r.Double("moe_router_topk_scaling_factor", 1d) : routedKey);
        bool normTopK = r.Bool("norm_topk_prob", true);
        if (!normTopK) throw new HartsyInferenceException("BailingMoeV2 config: norm_topk_prob must be true; the routing weights are renormalised.");

        int firstDense = r.Int("first_k_dense_replace", 0);
        int groups = r.Int("n_group");
        int groupsKept = r.Int("topk_group");
        if (experts % groups != 0 || groupsKept <= 0 || groupsKept > groups)
            throw new HartsyInferenceException($"BailingMoeV2 config: {experts} experts do not split into {groups} groups keeping {groupsKept}.");

        // Widths come from the config; the engine's shape checks catch any mismatch with the weights.
        return Build(
            numLayers: r.Int("num_hidden_layers"), hiddenSize: hidden, numHeads: numHeads, numKvHeads: numKvHeads, headDim: headDim,
            intermediateSize: r.Int("intermediate_size"), vocabSize: r.Int("vocab_size"),
            maxPositions: r.Int("max_position_embeddings", 32_768), ropeTheta: (float)r.Double("rope_theta"),
            rmsNormEps: (float)r.Double("rms_norm_eps", 1e-6d), rotaryDim: rotaryDim,
            routerNames: routerType == "MultiRouter" ? MultiRouterNames : null,
            experts: experts, expertsPerToken: r.Int("num_experts_per_tok"), moeIntermediate: moeIntermediate,
            sharedIntermediate: sharedIntermediate, firstDense: firstDense, groups: groups, groupsKept: groupsKept,
            routedScale: scale, normTopK: normTopK);
    }

    /// <summary>The shared shape of every BailingMoeV2 config, with the per-checkpoint numbers passed in.</summary>
    private static TransformerConfig Build(int numLayers, int hiddenSize, int numHeads, int numKvHeads, int headDim, int intermediateSize,
        int vocabSize, int maxPositions, float ropeTheta, float rmsNormEps, int rotaryDim, IReadOnlyList<string>? routerNames,
        int experts = 256, int expertsPerToken = 8, int moeIntermediate = 512, int sharedIntermediate = 512, int firstDense = 1,
        int groups = 8, int groupsKept = 4, float routedScale = 2.5f, bool normTopK = true) => new()
    {
        HiddenSize = hiddenSize,
        NumLayers = numLayers,
        NumHeads = numHeads,
        NumKvHeads = numKvHeads,
        HeadDim = headDim,
        RotaryDim = rotaryDim,
        IntermediateSize = intermediateSize,
        VocabSize = vocabSize,
        MaxPositionEmbeddings = maxPositions,
        RopeTheta = ropeTheta,
        RmsNormEps = rmsNormEps,
        AttentionBias = false,
        QkNorm = true,
        QkNormFullDim = false,
        TieWordEmbeddings = false,
        Rope = RopeStyle.SplitHalf,
        Activation = ActivationKind.Silu,
        GatedFfn = true,
        NormPlacement = NormPlacement.PreNorm,
        Architecture = "bailing_moe_v2",
        Moe = new MoeConfig
        {
            NumExperts = experts,
            NumExpertsPerTok = expertsPerToken,
            MoeIntermediateSize = moeIntermediate,
            NormTopKProb = normTopK,
            Scoring = MoeScoring.Sigmoid,
            SharedExpertIntermediateSize = sharedIntermediate,
            Activation = ActivationKind.Silu,
            FirstDenseLayers = firstDense,
            ExpertGroupCount = groups,
            ExpertGroupUsedCount = groupsKept,
            RoutedScalingFactor = routedScale,
            RenormConvention = RenormConvention.AddEpsilon,
            RenormEpsilon = 1e-20f,
            RouterNames = routerNames,
        },
    };

    /// <summary>Refuses a config flag that is true when the engine does not build the feature it turns on.</summary>
    private static void RequireFalse(HfConfigFields r, string name, string refusal)
    {
        if (r.Bool(name, false)) throw new HartsyInferenceException($"BailingMoeV2 config: {refusal}");
    }

    private static void RequireZero(HfConfigFields r, string name, string? refusal = null)
    {
        double value = r.Double(name, 0d);
        if (value != 0d) throw new HartsyInferenceException($"BailingMoeV2 config: {name} is {value}; {refusal ?? "the engine runs with zero dropout."}");
    }
}
