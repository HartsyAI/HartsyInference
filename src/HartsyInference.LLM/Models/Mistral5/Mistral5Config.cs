using System.Text.Json;
using HartsyInference.Core.Moe;

namespace HartsyInference.LLM.Models.Mistral5;

/// <summary>Architecture contract for the native NemoChonk preview checkpoint family.</summary>
public sealed record Mistral5Config
{
    /// <summary>Text decoder width.</summary>
    public required int HiddenSize { get; init; }
    /// <summary>Intermediate width of a dense FFN.</summary>
    public required int DenseIntermediateSize { get; init; }
    /// <summary>Token embedding and output vocabulary size.</summary>
    public required int VocabularySize { get; init; }
    /// <summary>Maximum checkpoint context length.</summary>
    public required int ContextLength { get; init; }
    /// <summary>RMS normalization epsilon.</summary>
    public required float NormEpsilon { get; init; }
    /// <summary>Query heads in sparse attention.</summary>
    public required int AttentionHeads { get; init; }
    /// <summary>Sparse attention head width.</summary>
    public required int AttentionHeadSize { get; init; }
    /// <summary>Key/value heads in sparse attention.</summary>
    public required int KvHeads { get; init; }
    /// <summary>Heads used to score candidate attention positions.</summary>
    public required int IndexHeads { get; init; }
    /// <summary>Sparse index head width.</summary>
    public required int IndexHeadSize { get; init; }
    /// <summary>The maximum number of selected positions.</summary>
    public required int IndexTopK { get; init; }
    /// <summary>LayerNorm epsilon in the sparse indexer.</summary>
    public required float IndexNormEpsilon { get; init; }
    /// <summary>Whether the sparse indexer round-trips Q and K through FP8.</summary>
    public required bool IndexUsesFp8 { get; init; }
    /// <summary>Whether sparse attention stores the main key and value cache as packed FP8 rows.</summary>
    public bool KeyValueUsesFp8 { get; init; }
    /// <summary>Query heads in the gated DeltaProduct mixer.</summary>
    public required int DeltaQueryHeads { get; init; }
    /// <summary>Value heads in the gated DeltaProduct mixer.</summary>
    public required int DeltaValueHeads { get; init; }
    /// <summary>Query and key head width in the DeltaProduct mixer.</summary>
    public required int DeltaQueryHeadSize { get; init; }
    /// <summary>Value head width in the DeltaProduct mixer.</summary>
    public required int DeltaValueHeadSize { get; init; }
    /// <summary>Causal depthwise convolution width.</summary>
    public required int DeltaConvolutionSize { get; init; }
    /// <summary>Consecutive delta-rule updates per token.</summary>
    public required int DeltaUpdates { get; init; }
    /// <summary>Optional minimum log decay.</summary>
    public required float? DeltaDecayFloor { get; init; }
    /// <summary>Number of routed experts per MoE block.</summary>
    public required int Experts { get; init; }
    /// <summary>Routed experts selected per token.</summary>
    public required int ExpertsPerToken { get; init; }
    /// <summary>Intermediate width of a routed expert.</summary>
    public required int ExpertIntermediateSize { get; init; }
    /// <summary>Width of the latent expert input and output.</summary>
    public required int ExpertLatentSize { get; init; }
    /// <summary>Post-renormalization routing weight scale.</summary>
    public required float RouterScale { get; init; }
    /// <summary>The space where the selection-only router bias applies.</summary>
    public required SelectionBiasSpace RouterBiasSpace { get; init; }
    /// <summary>Tanh scale used by the squared-ReLU activation.</summary>
    public required float FeedForwardClamp { get; init; }
    /// <summary>Number of parallel wide-residual streams.</summary>
    public required int ResidualStreams { get; init; }
    /// <summary>Maximum forget coefficient of a residual writer.</summary>
    public required float ResidualMaxForget { get; init; }
    /// <summary>Whether the checkpoint includes FP8 projection scale companions.</summary>
    public required bool UsesFp8Projections { get; init; }
    /// <summary>Ordered decoder block plan.</summary>
    public required IReadOnlyList<Mistral5Block> Blocks { get; init; }

    /// <summary>Reads the Mistral native params file and checks the supported decoder layout.</summary>
    public static Mistral5Config Parse(string json)
    {
        using JsonDocument document = JsonDocument.Parse(json);
        JsonElement root = document.RootElement;
        JsonElement delta = Member(root, "gdp");
        JsonElement decay = Member(delta, "decay");
        JsonElement moe = Member(root, "moe");
        JsonElement sparse = Member(root, "dsa");
        JsonElement residual = Member(Member(root, "residual"), "wide_residual");
        JsonElement retention = Member(residual, "retention");

        Require(root, "layer_naming_convention", "megatron");
        Require(root, "nope", "nope");
        Require(root, "ffn_type", "squared_relu");
        Require(moe, "renorm_strategy", "NORMALIZED_SIGMOID");
        Require(moe, "experts_fake_quant", "mxfp4");
        Require(decay, "activation", "softplus");
        Require(delta, "output_gate", "mamba2");

        bool fp8 = root.TryGetProperty("quantization", out JsonElement quantization)
            && quantization.ValueKind != JsonValueKind.Null;
        if (fp8)
        {
            Require(quantization, "qformat_weight", "fp8_e4m3");
            Require(quantization, "qscheme_weight", "BLOCK");
            if (Positive(quantization, "block_size_out") != 1 || Positive(quantization, "block_size_in") != 32)
                throw new NotSupportedException("Mistral 5 FP8 projections require one scale per 32 input columns.");
        }

        string pattern = String(root, "hybrid_layer_pattern");
        if (pattern.Length != Positive(root, "n_layers"))
            throw new InvalidDataException("Mistral 5 layer pattern length disagrees with the checkpoint slot count.");

        string[] sharing = String(sparse, "sharing").Split(',');
        if (sharing.Length != pattern.Length)
            throw new InvalidDataException("Mistral 5 indexer sharing layout disagrees with the checkpoint slot count.");

        SelectionBiasSpace bias = String(moe, "router_bias_space") switch
        {
            "score" => SelectionBiasSpace.Score,
            "logit" => SelectionBiasSpace.Logit,
            _ => throw new NotSupportedException("Unknown Mistral 5 router bias space."),
        };
        JsonElement floor = Member(decay, "lower_bound");
        Mistral5Config config = new()
        {
            HiddenSize = Positive(root, "dim"),
            DenseIntermediateSize = Positive(root, "hidden_dim"),
            VocabularySize = Positive(root, "vocab_size"),
            ContextLength = Positive(root, "max_position_embeddings"),
            NormEpsilon = Float(root, "norm_eps"),
            AttentionHeads = Positive(root, "n_heads"),
            AttentionHeadSize = Positive(root, "head_dim"),
            KvHeads = Positive(root, "n_kv_heads"),
            IndexHeads = Positive(sparse, "n_heads"),
            IndexHeadSize = Positive(sparse, "head_dim"),
            IndexTopK = Positive(sparse, "topk"),
            IndexNormEpsilon = sparse.TryGetProperty("norm_eps", out JsonElement indexEps) ? Finite(indexEps, "norm_eps") : 1e-6f,
            IndexUsesFp8 = !sparse.TryGetProperty("fp8_indexer", out JsonElement indexFp8) || indexFp8.GetBoolean(),
            KeyValueUsesFp8 = sparse.TryGetProperty("fp8_kv_cache", out JsonElement cacheFp8) && cacheFp8.GetBoolean(),
            DeltaQueryHeads = Positive(delta, "n_qk_heads"),
            DeltaValueHeads = Positive(delta, "n_v_heads"),
            DeltaQueryHeadSize = Positive(delta, "qk_head_dim"),
            DeltaValueHeadSize = Positive(delta, "v_head_dim"),
            DeltaConvolutionSize = Positive(delta, "conv_kernel_size"),
            DeltaUpdates = Positive(delta, "num_householder"),
            DeltaDecayFloor = floor.ValueKind == JsonValueKind.Null ? null : Finite(floor, "lower_bound"),
            Experts = Positive(moe, "num_experts"),
            ExpertsPerToken = Positive(moe, "num_experts_per_tok"),
            ExpertIntermediateSize = Positive(moe, "expert_hidden_dim"),
            ExpertLatentSize = Positive(moe, "expert_latent_dim"),
            RouterScale = Float(moe, "routed_scale"),
            RouterBiasSpace = bias,
            FeedForwardClamp = Float(root, "squared_relu_tanh_clamp_scale"),
            ResidualStreams = Positive(residual, "num_residuals"),
            ResidualMaxForget = Float(retention, "max_forget"),
            UsesFp8Projections = fp8,
            Blocks = Array.AsReadOnly(ParseBlocks(pattern, sharing)),
        };
        if (config.ExpertsPerToken > config.Experts || config.AttentionHeads % config.KvHeads != 0
            || config.DeltaValueHeads % config.DeltaQueryHeads != 0 || config.NormEpsilon <= 0
            || config.IndexNormEpsilon <= 0 || config.RouterScale <= 0 || config.FeedForwardClamp <= 0 || config.ResidualMaxForget is <= 0 or >= 1
            || config.DeltaDecayFloor is > 0)
        {
            throw new InvalidDataException("Invalid Mistral 5 decoder dimensions or coefficients.");
        }
        return config;
    }

    /// <summary>Reads the single native MTP layer settings while retaining target projection and MoE dimensions.</summary>
    internal static Mistral5Config ParseDraft(string json, Mistral5Config target)
    {
        using JsonDocument document = JsonDocument.Parse(json);
        JsonElement mtp = Member(document.RootElement, "mtp");
        Require(mtp, "norm_strategy", "megatron");
        Require(mtp, "target_activation_layers", "-1");
        Require(mtp, "nope", "nope");
        if (Positive(mtp, "n_layers") != 1 || Positive(mtp, "depth") != 3
            || !Member(mtp, "is_moe").GetBoolean() || !Member(mtp, "shortcut_moe").GetBoolean()
            || HasValue(mtp, "dspark") || HasValue(mtp, "ragged_attention") || Enabled(mtp, "index_share_for_mtp_iteration"))
        {
            throw new NotSupportedException("Mistral 5 MTP requires one sequential shortcut MoE layer at draft depth three.");
        }

        JsonElement sparse = Member(mtp, "dsa");
        if (HasValue(sparse, "sharing") || Enabled(sparse, "fp8_kv_cache") || Enabled(sparse, "ssmax_scaling")
            || (sparse.TryGetProperty("rope_head_dim", out JsonElement rope) && rope.GetInt32() != 0))
        {
            throw new NotSupportedException("Mistral 5 MTP requires unshared NoPE attention with a 16-bit main K/V cache.");
        }

        float normEpsilon = sparse.TryGetProperty("norm_eps", out JsonElement epsilon) ? Finite(epsilon, "norm_eps") : 1e-6f;
        if (normEpsilon <= 0)
            throw new InvalidDataException("Mistral 5 MTP indexer norm epsilon must be positive.");
        return target with
        {
            IndexHeads = Positive(sparse, "n_heads"),
            IndexHeadSize = Positive(sparse, "head_dim"),
            IndexTopK = Positive(sparse, "topk"),
            IndexNormEpsilon = normEpsilon,
            IndexUsesFp8 = !sparse.TryGetProperty("fp8_indexer", out JsonElement fp8) || fp8.GetBoolean(),
            KeyValueUsesFp8 = false,
            ResidualStreams = 1,
            Blocks = Array.AsReadOnly(new Mistral5Block[] { new(0, 0, false, true, true) }),
        };
    }

    private static bool HasValue(JsonElement parent, string name)
        => parent.TryGetProperty(name, out JsonElement value) && value.ValueKind != JsonValueKind.Null;

    private static bool Enabled(JsonElement parent, string name)
        => parent.TryGetProperty(name, out JsonElement value) && value.GetBoolean();

    private static Mistral5Block[] ParseBlocks(string pattern, string[] sharing)
    {
        List<Mistral5Block> blocks = new();
        for (int slot = 0; slot < pattern.Length; slot++)
        {
            char mixer = pattern[slot];
            if (mixer is not ('M' or '*'))
                throw new InvalidDataException($"Mistral 5 slot {slot} has no mixer before its feed-forward operation.");

            string indexer = sharing[slot];
            if (mixer == '*' ? indexer != "full" : indexer != "off")
                throw new NotSupportedException($"Unsupported Mistral 5 indexer mode '{indexer}' at slot {slot}.");

            int mixerSlot = slot;
            bool moe = slot + 1 < pattern.Length && pattern[slot + 1] == 'E';
            int? feedForwardSlot = null;
            if (slot + 1 < pattern.Length && pattern[slot + 1] is '-' or 'E')
            {
                feedForwardSlot = ++slot;
                if (sharing[slot] != "off")
                    throw new InvalidDataException($"Mistral 5 feed-forward slot {slot} has an unexpected indexer.");
            }
            blocks.Add(new(mixerSlot, feedForwardSlot, mixer == 'M', moe, indexer == "full"));
        }
        return blocks.ToArray();
    }

    private static JsonElement Member(JsonElement parent, string name)
        => parent.TryGetProperty(name, out JsonElement value) ? value
            : throw new InvalidDataException($"Missing Mistral 5 setting '{name}'.");

    private static string String(JsonElement parent, string name)
        => Member(parent, name).GetString() ?? throw new InvalidDataException($"Missing Mistral 5 value for '{name}'.");

    private static void Require(JsonElement parent, string name, string value)
    {
        if (!string.Equals(String(parent, name), value, StringComparison.Ordinal))
            throw new NotSupportedException($"Unsupported Mistral 5 setting '{name}'; expected '{value}'.");
    }

    private static int Positive(JsonElement parent, string name)
    {
        if (!Member(parent, name).TryGetInt32(out int value) || value <= 0)
            throw new InvalidDataException($"Mistral 5 setting '{name}' must be positive.");
        return value;
    }

    private static float Float(JsonElement parent, string name) => Finite(Member(parent, name), name);

    private static float Finite(JsonElement element, string name)
        => element.TryGetSingle(out float value) && float.IsFinite(value) ? value
            : throw new InvalidDataException($"Mistral 5 setting '{name}' must be finite.");
}
