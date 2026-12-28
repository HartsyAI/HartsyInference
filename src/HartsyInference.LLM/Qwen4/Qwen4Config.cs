using System.Text.Json;
using HartsyInference.ModelAssets.BlockScale;

namespace HartsyInference.LLM.Qwen4;

/// <summary>The text trunk of a Qwen4 MoE checkpoint (<c>text_config</c>), as the phase 1 reference reads it.
/// Values the reference does not build are refused here by name, not ignored.</summary>
public sealed record Qwen4Config
{
    /// <summary>The indexer pooling group size when a checkpoint names none (<c>indexer_compress_ratio</c>, and the GGUF's per-layer <c>compress_ratios</c>).</summary>
    public const int DefaultIndexerCompressRatio = 4;

    /// <summary>The PLE head count for an n-gram order and heads per order: <c>(ngram_size - 1) * heads_per_ngram</c>.</summary>
    public static int PleHeadsOf(int ngramSize, int headsPerNgram) => (ngramSize - 1) * headsPerNgram;

    /// <summary>Rows in the physical attention cache. The indexer pools whole groups, including
    /// a final partial page. This padding does not extend the logical context.</summary>
    public static int AttentionCacheRows(int rows, int compressRatio) => checked((int)WholePages(rows, compressRatio));

    private static long WholePages(long rows, int ratio) => checked((rows + ratio - 1) / ratio * ratio);

    /// <summary>Device bytes one token adds to a full-attention layer's cache (<c>Qwen4AttentionCache</c>): an F32 key row and an F32
    /// value row, each <paramref name="kvHeads"/> × <paramref name="headDim"/>.</summary>
    public static long AttentionCacheBytesPerToken(long kvHeads, long headDim) => 2 * kvHeads * headDim * sizeof(float);

    /// <summary>The most rows a full-attention layer holds for the indexer while every key is still visible: past this count the selection
    /// drops a group, the indexer goes live and the waiting rows are freed.</summary>
    public static int PendingRowsBound(int indexerBudget, int compressRatio) => (indexerBudget / compressRatio + 1) * compressRatio - 1;

    /// <summary>Device bytes one full-attention layer's cache holds when preallocated for <paramref name="contextTokens"/>
    /// (<c>Qwen4Model.ReservedContextTokens</c>): the K/V rows for the whole context, the F32 hidden rows waiting for the indexer, at
    /// most <see cref="PendingRowsBound"/> of them; no device indexer keys.</summary>
    public static long AttentionLayerReserveBytes(long contextTokens, int kvHeads, int headDim, int hidden, int indexerBudget, int compressRatio) =>
        AttentionLayerReserveBytes(contextTokens, kvHeads, headDim, hidden, indexerBudget, compressRatio, indexerHeadDim: 0);

    /// <summary><see cref="AttentionLayerReserveBytes(long, int, int, int, int, int)"/> with the device indexer's keys of the whole context,
    /// <paramref name="indexerHeadDim"/> wide (the waiting rows and the keys are both held at the moment the indexer goes live).</summary>
    public static long AttentionLayerReserveBytes(long contextTokens, int kvHeads, int headDim, int hidden, int indexerBudget, int compressRatio,
        int indexerHeadDim)
    {
        long rows = WholePages(contextTokens, compressRatio);
        // Pending hidden rows use the logical reserve. Only K/V and indexer keys occupy whole pages.
        return checked(rows * AttentionCacheBytesPerToken(kvHeads, headDim)
            + PendingReserveBytes(contextTokens, hidden, indexerBudget, compressRatio)
            + IndexerReserveBytes(rows, indexerHeadDim, compressRatio));
    }

    /// <summary>Bytes one Gated DeltaNet layer's carried state holds: its F32 conv history (<c>kernel - 1</c> rows of the conv width) and its
    /// recurrent state (value heads x value dim x key dim).</summary>
    public static long DeltaNetStateBytes(int convKernel, int keyHeads, int keyHeadDim, int valueHeads, int valueHeadDim) =>
        ((long)(convKernel - 1) * DeltaNetConvDim(keyHeads, keyHeadDim, valueHeads,
            valueHeadDim) + (long)valueHeads * valueHeadDim * keyHeadDim) * sizeof(float);

    /// <summary>The width of a Gated DeltaNet layer's causal conv: its query and key heads and its value heads side by side.</summary>
    public static int DeltaNetConvDim(int keyHeads, int keyHeadDim, int valueHeads, int valueHeadDim) =>
        2 * keyHeads * keyHeadDim + valueHeads * valueHeadDim;

    /// <summary><see cref="DeltaNetStateBytes(int, int, int, int, int)"/> of this config's Gated DeltaNet layers.</summary>
    public long DeltaNetStateBytes() =>
        DeltaNetStateBytes(LinearConvKernel, LinearNumKeyHeads, LinearKeyHeadDim, LinearNumValueHeads, LinearValueHeadDim);

    /// <summary>The device indexer's share of <see cref="AttentionLayerReserveBytes"/>: an F32 raw key per token and a pooled key per group.</summary>
    public static long IndexerReserveBytes(long contextTokens, int indexerHeadDim, int compressRatio) =>
        (contextTokens + contextTokens / Math.Max(1, compressRatio)) * indexerHeadDim * sizeof(float);

    /// <summary>The waiting hidden rows' share of <see cref="AttentionLayerReserveBytes"/>: F32 rows for the context, at most
    /// <see cref="PendingRowsBound"/>.</summary>
    public static long PendingReserveBytes(long contextTokens, int hidden, int indexerBudget, int compressRatio) =>
        Math.Min(contextTokens, PendingRowsBound(indexerBudget, compressRatio)) * hidden * sizeof(float);

    /// <summary>The indexer group size a <c>qwen4exp</c> GGUF declares for its trunk's full-attention layers.</summary>
    public static int GgufIndexerCompressRatio(ModelAssets.Gguf.GgufMetadata metadata) => Qwen4GgufConfig.CompressRatio(metadata);

    /// <summary>The PLE layer's heads. Each writes one table row of <c>PleEmbedDim / PleHeads</c> values into the embedding.</summary>
    public int PleHeads => PleHeadsOf(NgramSize, HeadsPerNgram);

    public required int HiddenSize { get; init; }
    public required int NumLayers { get; init; }
    public required int VocabSize { get; init; }
    public required int NumHeads { get; init; }
    public required int NumKvHeads { get; init; }
    public required int HeadDim { get; init; }
    public required int RotaryDim { get; init; }
    public required double RopeTheta { get; init; }

    /// <summary>The M-RoPE section sizes (temporal, height, width) of <c>rope_parameters.mrope_section</c>, or empty when the checkpoint has none.
    /// Only an image's placeholder run reads the height and width axes; text positions are the same on all three, so an empty section is text RoPE.</summary>
    public int[] MropeSection { get; init; } = [];
    public required float RmsNormEps { get; init; }
    public required bool[] LinearLayers { get; init; }
    public required int LinearConvKernel { get; init; }
    public required int LinearKeyHeadDim { get; init; }
    public required int LinearValueHeadDim { get; init; }
    public required int LinearNumKeyHeads { get; init; }
    public required int LinearNumValueHeads { get; init; }
    public required int NumExperts { get; init; }
    public required int NumExpertsPerTok { get; init; }
    public required int MoeIntermediateSize { get; init; }
    public required int SharedExpertIntermediateSize { get; init; }
    public required int HcCount { get; init; }
    public required int HcLowRank { get; init; }
    public required int IndexerBudget { get; init; }

    /// <summary>Indexer query heads, key heads (must be 1), head width and the pooling group size (indexer_compress_ratio).</summary>
    public required int IndexerHeads { get; init; }
    public required int IndexerKvHeads { get; init; }
    public required int IndexerHeadDim { get; init; }
    public required int IndexerCompressRatio { get; init; }

    /// <summary>The Gated DeltaNet output gate: SiLU when the config names it (or leaves it to <c>hidden_act</c>, which is SiLU), sigmoid when it names sigmoid.</summary>
    public required bool OutputGateSilu { get; init; }

    /// <summary>Layers that carry the per-layer n-gram embedding, as layer indices (the config's <c>ple_layer_ids</c> are index + 1).</summary>
    public required int[] PleLayers { get; init; }

    /// <summary>Width of the n-gram embedding that feeds each PLE layer (<c>ple_embed_dim</c>).</summary>
    public required int PleEmbedDim { get; init; }

    /// <summary>Depthwise conv kernel of the PLE block (<c>ple_conv_kernel_size</c>).</summary>
    public required int PleConvKernel { get; init; }

    public required int NgramSize { get; init; }
    public required int HeadsPerNgram { get; init; }
    public required int NgramVocabSizeBase { get; init; }
    public required int EosTokenId { get; init; }

    /// <summary>The EOS id the n-gram hashing uses: the first entry when the config gives a list. Without PLE it is not read, so a
    /// missing value only matters when a PLE layer is present (then it is required).</summary>
    private static int ReadEos(JsonElement t, bool hasPle)
    {
        if (t.TryGetProperty("eos_token_id", out JsonElement eos))
        {
            if (eos.ValueKind == JsonValueKind.Number) return eos.GetInt32();
            if (eos.ValueKind == JsonValueKind.Array && eos.GetArrayLength() > 0) return eos[0].GetInt32();
        }
        if (hasPle) throw new InvalidDataException("The n-gram hashing needs eos_token_id, and the config does not give one.");
        return -1;
    }

    /// <summary>The block of a block-FP8 checkpoint, <c>quantization_config.weight_block_size</c> as <c>(rows, cols)</c>; 128 by 128 when the config names none
    /// (the DeepSeek and Qwen FP8 layout). Read from the root or the <c>text_config</c>.</summary>
    /// <exception cref="InvalidDataException">The block is not two positive integers.</exception>
    public static (int Rows, int Cols) Fp8WeightBlock(string json)
    {
        using JsonDocument doc = JsonDocument.Parse(json);
        JsonElement root = doc.RootElement;
        JsonElement q = default;
        bool found = root.TryGetProperty("quantization_config", out q)
            || (root.TryGetProperty("text_config", out JsonElement nested) && nested.TryGetProperty("quantization_config", out q));
        if (!found || !q.TryGetProperty("weight_block_size", out JsonElement block))
            return (Fp8BlockF32Codec.DefaultBlock, Fp8BlockF32Codec.DefaultBlock);
        int[] v = block.EnumerateArray().Select(e => e.GetInt32()).ToArray();
        if (v.Length != 2 || v[0] <= 0 || v[1] <= 0) throw new InvalidDataException("quantization_config.weight_block_size must be two positive integers.");
        return (v[0], v[1]);
    }

    /// <summary>True for a Gated DeltaNet layer, false for full attention.</summary>
    public bool IsLinear(int layer) => LinearLayers[layer];

    /// <summary>Parses <c>config.json</c> (the conditional-generation wrapper with a nested <c>text_config</c>).</summary>
    /// <exception cref="InvalidDataException">A feature this reference does not build is set in the config.</exception>
    public static Qwen4Config FromJson(string json)
    {
        using JsonDocument doc = JsonDocument.Parse(json);
        JsonElement root = doc.RootElement;
        JsonElement t = root.TryGetProperty("text_config", out JsonElement nested) ? nested : root;

        int numLayers = t.GetProperty("num_hidden_layers").GetInt32();
        string[] layerTypes = t.GetProperty("layer_types").EnumerateArray().Select(e => e.GetString() ?? "").ToArray();
        if (layerTypes.Length != numLayers)
            throw new InvalidDataException($"layer_types has {layerTypes.Length} entries for {numLayers} layers.");

        int[] pleLayers = t.TryGetProperty("ple_layer_ids", out JsonElement ple)
            ? ple.EnumerateArray().Select(e => e.GetInt32() - 1).ToArray()
            : [];
        foreach (int pl in pleLayers)
            if (pl < 0 || pl >= numLayers) throw new InvalidDataException($"ple_layer_ids names layer {pl + 1}, outside the model.");
        string hiddenAct = t.TryGetProperty("hidden_act", out JsonElement ha) ? ha.GetString() ?? "silu" : "silu";
        if (hiddenAct != "silu")
            throw new InvalidDataException($"hidden_act '{hiddenAct}' is not built in the reference (silu is).");
        // The reference uses `output_gate_type or hidden_act`; absent or null means the hidden activation.
        string gateType = t.TryGetProperty("output_gate_type", out JsonElement og) && og.ValueKind == JsonValueKind.String
            ? og.GetString() ?? hiddenAct : hiddenAct;
        if (gateType != "sigmoid" && gateType != "silu")
            throw new InvalidDataException($"Unsupported output_gate_type '{gateType}' (sigmoid and silu are built).");
        if (t.TryGetProperty("attention_bias", out JsonElement ab) && ab.ValueKind == JsonValueKind.True)
            throw new InvalidDataException("attention_bias=true is not built in the reference (its q/k/v/o biases would be dropped).");
        int indexerKvHeads = t.TryGetProperty("indexer_kv_heads", out JsonElement ikv) ? ikv.GetInt32() : 1;
        if (indexerKvHeads != 1)
            throw new InvalidDataException($"indexer_kv_heads {indexerKvHeads} is not built (the reference indexer has one shared key head).");
        int compress = t.TryGetProperty("indexer_compress_ratio", out JsonElement icr) ? icr.GetInt32() : DefaultIndexerCompressRatio;
        int budget = t.GetProperty("indexer_budget").GetInt32();
        if (compress < 1 || budget < compress || budget % compress != 0)
            throw new InvalidDataException($"indexer_budget {budget} must be a positive multiple of indexer_compress_ratio {compress}.");
        int indexerHeadDim = t.TryGetProperty("indexer_head_dim", out JsonElement ihd0) ? ihd0.GetInt32() : 128;
        if (indexerHeadDim <= 0 || t.GetProperty("head_dim").GetInt32() <= 0)
            throw new InvalidDataException("Head widths must be positive.");
        if (t.TryGetProperty("norm_topk_prob", out JsonElement ntp) && ntp.ValueKind == JsonValueKind.False)
            throw new InvalidDataException("norm_topk_prob=false is not built in the reference.");

        JsonElement rope = t.GetProperty("rope_parameters");
        if (rope.GetProperty("rope_type").GetString() != "default")
            throw new InvalidDataException("Only the default RoPE is built in the reference.");
        double theta = rope.GetProperty("rope_theta").GetDouble();
        double partial = rope.TryGetProperty("partial_rotary_factor", out JsonElement pf) ? pf.GetDouble() : 1.0;
        if (rope.TryGetProperty("mrope_interleaved", out JsonElement mi) && mi.ValueKind == JsonValueKind.False)
            throw new InvalidDataException("mrope_interleaved=false is not built in the reference (its M-RoPE layout is the interleaved one).");
        int[] mropeSection = rope.TryGetProperty("mrope_section", out JsonElement ms) ? ms.EnumerateArray().Select(e => e.GetInt32()).ToArray() : [];
        if (mropeSection.Length != 0 && mropeSection.Length != 3)
            throw new InvalidDataException($"mrope_section must hold three sizes (temporal, height, width), got {mropeSection.Length}.");
        int headDim = t.GetProperty("head_dim").GetInt32();
        if ((int)(headDim * partial) > (t.TryGetProperty("indexer_head_dim", out JsonElement ihd1) ? ihd1.GetInt32() : 128))
            throw new InvalidDataException("The rotary width must not exceed indexer_head_dim (the indexer rotates the same pairs).");

        return new Qwen4Config
        {
            HiddenSize = t.GetProperty("hidden_size").GetInt32(),
            NumLayers = numLayers,
            VocabSize = t.GetProperty("vocab_size").GetInt32(),
            NumHeads = t.GetProperty("num_attention_heads").GetInt32(),
            NumKvHeads = t.GetProperty("num_key_value_heads").GetInt32(),
            HeadDim = headDim,
            RotaryDim = (int)(headDim * partial),
            RopeTheta = theta,
            MropeSection = mropeSection,
            RmsNormEps = (float)t.GetProperty("rms_norm_eps").GetDouble(),
            LinearLayers = layerTypes.Select(s => s == "linear_attention").ToArray(),
            LinearConvKernel = t.GetProperty("linear_conv_kernel_dim").GetInt32(),
            LinearKeyHeadDim = t.GetProperty("linear_key_head_dim").GetInt32(),
            LinearValueHeadDim = t.GetProperty("linear_value_head_dim").GetInt32(),
            LinearNumKeyHeads = t.GetProperty("linear_num_key_heads").GetInt32(),
            LinearNumValueHeads = t.GetProperty("linear_num_value_heads").GetInt32(),
            NumExperts = t.GetProperty("num_experts").GetInt32(),
            NumExpertsPerTok = t.GetProperty("num_experts_per_tok").GetInt32(),
            MoeIntermediateSize = t.GetProperty("moe_intermediate_size").GetInt32(),
            SharedExpertIntermediateSize = t.GetProperty("shared_expert_intermediate_size").GetInt32(),
            HcCount = t.GetProperty("hc_count").GetInt32(),
            HcLowRank = t.GetProperty("hc_lowrank").GetInt32(),
            IndexerBudget = budget,
            IndexerHeads = t.TryGetProperty("indexer_n_heads", out JsonElement inh) ? inh.GetInt32() : 4,
            IndexerKvHeads = indexerKvHeads,
            IndexerHeadDim = t.TryGetProperty("indexer_head_dim", out JsonElement ihd) ? ihd.GetInt32() : 128,
            IndexerCompressRatio = compress,
            OutputGateSilu = gateType == "silu",
            PleLayers = pleLayers,
            PleEmbedDim = t.TryGetProperty("ple_embed_dim", out JsonElement ped) ? ped.GetInt32() : t.GetProperty("hidden_size").GetInt32(),
            PleConvKernel = t.TryGetProperty("ple_conv_kernel_size", out JsonElement pck) ? pck.GetInt32() : 4,
            NgramSize = t.TryGetProperty("ngram_size", out JsonElement ng) ? ng.GetInt32() : 3,
            HeadsPerNgram = t.TryGetProperty("heads_per_ngram", out JsonElement hpn) ? hpn.GetInt32() : 8,
            NgramVocabSizeBase = t.TryGetProperty("ngram_vocab_size_base", out JsonElement nvb) ? nvb.GetInt32() : 10_000_000,
            EosTokenId = ReadEos(t, pleLayers.Length > 0),
        };
    }
}
