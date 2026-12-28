using System.Text.Json;
using HartsyInference.Core.Backends.Latent;
using HartsyInference.Core.Backends.Rotary;
using HartsyInference.LLM.Transformer;
using HartsyInference.LLM.Transformer.Dsa;

namespace HartsyInference.LLM.GlmLoop;

/// <summary>Shape of the GLM-5.4 text path. Text positions advance all rotary axes together.</summary>
internal sealed class GlmLoopTextConfig
{
    public GlmLoopSchedule Schedule { get; }
    public DsaAttentionSettings Attention { get; }
    public MoeConfig Experts { get; }
    public int DenseLayers { get; }
    public int Intermediate { get; }
    public int Vocabulary { get; }
    public int MaxPositions { get; }
    public double Theta { get; }

    public GlmLoopTextConfig(JsonElement config)
    {
        Schedule = new GlmLoopSchedule(config);
        JsonElement text = config.GetProperty("text_config");
        HfConfigFields r = new(text, "text_config", "GLM loop");
        HfConfigFields rope = r.Object("rope_parameters");
        if (rope.OptionalString("rope_type") != "default" || rope.Double("partial_rotary_factor", 1) != 1
            || !r.Bool("rope_interleave", false) || !r.Bool("indexer_rope_interleave", false))
            throw new InvalidDataException("GLM loop text requires unscaled interleaved RoPE in both attention and indexer.");
        if (r.Bool("attention_bias", false) || r.Bool("tie_word_embeddings", false) || r.OptionalString("hidden_act") != "silu"
            || r.Int("num_attention_heads") != r.Int("num_key_value_heads"))
            throw new InvalidDataException("Expected bias-free MLA, separate input and output embeddings and a SiLU feed-forward.");
        if (r.OptionalString("scoring_func") != "sigmoid" || r.OptionalString("topk_method") != "noaux_tc"
            || r.Int("n_group") != 1 || r.Int("topk_group") != 1 || !r.Bool("norm_topk_prob", false))
            throw new InvalidDataException("Expected a single GLM loop routing group with normalized sigmoid top-k scores.");
        Theta = rope.Double("rope_theta");
        MaxPositions = r.Int("max_position_embeddings");
        Vocabulary = r.Int("vocab_size");
        Intermediate = r.Int("intermediate_size");
        DenseLayers = r.Int("first_k_dense_replace");
        int physical = Schedule.Plan.PhysicalLayers;
        if (!double.IsFinite(Theta) || Theta <= 0 || MaxPositions < 1 || Vocabulary < 1 || Intermediate < 1
            || DenseLayers < 0 || DenseLayers > physical)
            throw new InvalidDataException("Invalid GLM loop position, vocabulary or feed-forward dimensions.");
        CheckTypes(text, "layer_types", physical, physical, "indexed_attention", "indexed_attention");
        CheckTypes(text, "mlp_layer_types", physical, DenseLayers, "dense", "sparse");

        Attention = new DsaAttentionSettings
        {
            Dim = r.Int("hidden_size"), Heads = r.Int("num_attention_heads"), QLoraRank = r.Int("q_lora_rank"),
            KvLoraRank = r.Int("kv_lora_rank"), QkNopeDim = r.Int("qk_nope_head_dim"), QkRopeDim = r.Int("qk_rope_head_dim"),
            VDim = r.Int("v_head_dim"), Window = 0, NormEps = (float)r.Double("rms_norm_eps"),
            Indexer = new DsaIndexerSettings
            {
                Heads = r.Int("index_n_heads"), HeadDim = r.Int("index_head_dim"), TopK = r.Int("index_topk"),
                RopeDim = r.Int("qk_rope_head_dim"), RopePairing = RotaryPairing.Interleaved, RopeLeading = true,
                Hadamard = true, KeyEncoding = LatentEncoding.F32, QueryEncoding = LatentEncoding.F32,
            },
        };
        Attention.Validate();
        if (r.Int("qk_head_dim", Attention.QkHeadDim) != Attention.QkHeadDim || Attention.NormEps <= 0 || !float.IsFinite(Attention.NormEps))
            throw new InvalidDataException("Invalid GLM loop query width or RMS epsilon.");
        Experts = new MoeConfig
        {
            NumExperts = r.Int("n_routed_experts"), NumExpertsPerTok = r.Int("num_experts_per_tok"),
            MoeIntermediateSize = r.Int("moe_intermediate_size"), Scoring = MoeScoring.Sigmoid,
            SharedExpertIntermediateSize = checked(r.Int("n_shared_experts") * r.Int("moe_intermediate_size")),
            RoutedScalingFactor = (float)r.Double("routed_scaling_factor"),
        };
        if (Experts.NumExpertsPerTok < 1 || Experts.NumExpertsPerTok > Experts.NumExperts || Experts.MoeIntermediateSize < 1
            || Experts.SharedExpertIntermediateSize < 1 || !float.IsFinite(Experts.RoutedScalingFactor) || Experts.RoutedScalingFactor <= 0)
            throw new InvalidDataException("Invalid GLM loop expert dimensions or routing scale.");
    }

    private static void CheckTypes(JsonElement text, string key, int count, int split, string first, string rest)
    {
        if (!text.TryGetProperty(key, out JsonElement entries)) return;
        if (entries.ValueKind != JsonValueKind.Array || entries.GetArrayLength() != count)
            throw new InvalidDataException($"Expected {count} entries for {key}.");
        for (int i = 0; i < count; i++)
            if (entries[i].ValueKind != JsonValueKind.String || entries[i].GetString() != (i < split ? first : rest))
                throw new InvalidDataException($"Unsupported GLM loop {key} at layer {i}.");
    }
}
