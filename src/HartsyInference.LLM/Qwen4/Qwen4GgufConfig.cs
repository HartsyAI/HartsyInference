using HartsyInference.ModelAssets.Gguf;

namespace HartsyInference.LLM.Qwen4;

/// <summary>Reads the <see cref="Qwen4Config"/> a <c>qwen4exp</c> or <c>clef2</c> GGUF (<see cref="Qwen4GgufArchitecture"/>) declares in its metadata, for a load that has no <c>config.json</c>.</summary>
internal static class Qwen4GgufConfig
{
    /// <summary>The context length the GGUF declares (<c>context_length</c>), or <see cref="int.MaxValue"/> when it declares none.</summary>
    public static int ContextLength(GgufMetadata m) => (int)Math.Min(int.MaxValue, m.GetUInt32($"{Qwen4GgufArchitecture.Of(m)}.context_length", uint.MaxValue));

    /// <param name="m">The file's metadata.</param>
    /// <param name="vocabSize">The vocabulary size, the row count of the token embedding.</param>
    /// <param name="pleTableWidth">The row width of <c>per_layer_token_embd.weight</c> (<see cref="Qwen4GgufWeights.PleTableWidth"/>), 0 when the checkpoint has no PLE table.</param>
    /// <exception cref="InvalidDataException">A key the reader needs is missing, or the PLE layers have no table width.</exception>
    internal static Qwen4Config Read(GgufMetadata m, int vocabSize, long pleTableWidth)
    {
        // Per-layer arrays carry the draft blocks too; the trunk reads its own layers only.
        int trunk = Qwen4MtpLayout.TrunkLayers(m);
        bool[] linearAll = m.GetBoolArray($"{Qwen4GgufArchitecture.Of(m)}.attention.recurrent_layers") ?? throw Missing(m, "attention.recurrent_layers");
        if (linearAll.Length < trunk) throw new InvalidDataException($"The qwen4exp GGUF's attention.recurrent_layers has {linearAll.Length} entries for {trunk} trunk layers.");
        bool[] linear = linearAll[..trunk];
        int[] compress = [.. (m.GetIntArray($"{Qwen4GgufArchitecture.Of(m)}.attention.compress_ratios") ?? []).Take(trunk)];
        int valueHeads = (int)Required(m, "ssm.time_step_rank");
        int innerSize = (int)Required(m, "ssm.inner_size");
        int[] pleLayers = [.. (m.GetIntArray($"{Qwen4GgufArchitecture.Of(m)}.ple.layers") ?? []).Where(layer => layer < trunk)];
        int ngramSize = (int)Required(m, "ple.ngram_size");
        int headsPerNgram = (int)Required(m, "ple.heads_per_ngram");
        return new Qwen4Config
        {
            HiddenSize = (int)Required(m, "embedding_length"),
            NumLayers = trunk,
            VocabSize = vocabSize,
            NumHeads = (int)Required(m, "attention.head_count"),
            NumKvHeads = (int)Required(m, "attention.head_count_kv"),
            HeadDim = (int)Required(m, "attention.key_length"),
            RotaryDim = (int)Required(m, "rope.dimension_count"),
            RopeTheta = Required(m, "rope.freq_base"),
            MropeSection = MropeSectionOf(m.GetIntArray($"{Qwen4GgufArchitecture.Of(m)}.rope.dimension_sections"), (int)Required(m, "rope.dimension_count") / 2),
            RmsNormEps = m.GetFloat32($"{Qwen4GgufArchitecture.Of(m)}.attention.layer_norm_rms_epsilon", 1e-6f),
            LinearLayers = linear,
            LinearConvKernel = (int)Required(m, "ssm.conv_kernel"),
            LinearKeyHeadDim = (int)Required(m, "ssm.state_size"),
            LinearValueHeadDim = innerSize / valueHeads,
            LinearNumKeyHeads = (int)Required(m, "ssm.group_count"),
            LinearNumValueHeads = valueHeads,
            NumExperts = (int)Required(m, "expert_count"),
            NumExpertsPerTok = (int)Required(m, "expert_used_count"),
            MoeIntermediateSize = (int)Required(m, "expert_feed_forward_length"),
            SharedExpertIntermediateSize = (int)Required(m, "expert_shared_feed_forward_length"),
            HcCount = (int)Required(m, "hyper_connection.count"),
            HcLowRank = (int)Required(m, "hyper_connection.low_rank"),
            IndexerBudget = (int)Required(m, "attention.indexer.top_k"),
            IndexerHeads = (int)Required(m, "attention.indexer.head_count"),
            IndexerKvHeads = 1,
            IndexerHeadDim = (int)Required(m, "attention.indexer.key_length"),
            IndexerCompressRatio = CompressRatio(compress, linear),
            // qwen4exp is sigmoid-gated; the GGUF carries no flag for the output gate, so the reader fixes it here.
            OutputGateSilu = false,
            PleLayers = pleLayers,
            PleEmbedDim = PleEmbedDimOf(m, pleLayers, pleTableWidth, Qwen4Config.PleHeadsOf(ngramSize, headsPerNgram)),
            PleConvKernel = (int)Required(m, "ple.conv_kernel"),
            NgramSize = ngramSize,
            HeadsPerNgram = headsPerNgram,
            // The trunk reads the per-head vocabulary sizes from the table metadata; the base is not used, so the GGUF carries none.
            NgramVocabSizeBase = 0,
            EosTokenId = (int)Required(m, "ple.eos_token_id"),
        };
    }

    /// <summary>The PLE layer's total embedding width, which is the one owner of that value. The layer writes each head's block into one
    /// embedding of <c>heads x row width</c>, so the total is taken from the table. The qwen4exp GGUF stores the per-head row width under
    /// <c>embedding_length_per_layer_input</c> (128 for the 35B-A3B; its config says <c>ple_embed_dim</c> 2048 = 128 x 16), so that key is
    /// read only for a checkpoint without PLE layers.</summary>
    internal static int PleEmbedDimOf(GgufMetadata m, int[] pleLayers, long pleTableWidth, int pleHeads)
    {
        if (pleLayers.Length == 0) return (int)Required(m, "embedding_length_per_layer_input");
        if (pleTableWidth <= 0) throw new InvalidDataException("The qwen4exp GGUF has PLE layers but no per-layer token table width was given.");
        return checked((int)(pleTableWidth * pleHeads));
    }

    /// <summary>The indexer's pooling group size <paramref name="m"/> declares for its trunk layers (<see cref="CompressRatio"/>).</summary>
    internal static int CompressRatio(GgufMetadata m)
    {
        int trunk = Qwen4MtpLayout.TrunkLayers(m);
        bool[] linear = (m.GetBoolArray($"{Qwen4GgufArchitecture.Of(m)}.attention.recurrent_layers") ?? throw Missing(m, "attention.recurrent_layers")).Take(trunk).ToArray();
        return CompressRatio([.. (m.GetIntArray($"{Qwen4GgufArchitecture.Of(m)}.attention.compress_ratios") ?? []).Take(trunk)], linear);
    }

    /// <summary>The indexer's pooling group size. The GGUF stores one ratio per layer (0 on the linear-attention layers, the group size on the
    /// full-attention ones); the trunk reads one value, so every full-attention layer must agree. No array means the config default.</summary>
    internal static int CompressRatio(int[] compress, bool[] linear)
    {
        if (compress.Length == 0) return Qwen4Config.DefaultIndexerCompressRatio;
        int[] full = [.. compress.Where((_, i) => i < linear.Length && !linear[i])];
        if (full.Length == 0) return Qwen4Config.DefaultIndexerCompressRatio;
        if (full[0] < 1) throw new InvalidDataException($"The qwen4exp GGUF's full-attention compress ratio is {full[0]}; it must be at least 1.");
        if (full.Any(r => r != full[0]))
            throw new InvalidDataException("The qwen4exp GGUF's full-attention compress ratios differ between layers; the trunk reads one indexer_compress_ratio.");
        return full[0];
    }

    /// <summary>The M-RoPE sections (temporal, height, width) from llama.cpp's <c>rope.dimension_sections</c>, which pads them to four with a
    /// trailing zero; empty when the file has none (text RoPE).</summary>
    /// <exception cref="InvalidDataException">The array is not three sizes, plus an optional zero fourth, that sum to <paramref name="rotaryPairs"/>.</exception>
    internal static int[] MropeSectionOf(int[]? sections, int rotaryPairs)
    {
        if (sections is null || sections.Length == 0) return [];
        if (sections.Length is < 3 or > 4 || (sections.Length == 4 && sections[3] != 0) || sections[..3].Any(s => s < 0)
            || sections[..3].Sum() != rotaryPairs)
        {
            throw new InvalidDataException($"The qwen4exp GGUF's rope.dimension_sections [{string.Join(", ", sections)}] is not three M-RoPE "
                + $"sizes (temporal, height, width), with an optional zero fourth, that sum to its {rotaryPairs} rotary pairs.");
        }
        return sections[..3];
    }

    private static double Required(GgufMetadata m, string key)
    {
        if (!m.TryGetValue($"{Qwen4GgufArchitecture.Of(m)}.{key}", out object? value) || value is null) throw Missing(m, key);
        return System.Convert.ToDouble(value);
    }

    private static InvalidDataException Missing(GgufMetadata m, string key) => new($"The {Qwen4GgufArchitecture.Of(m)} GGUF has no '{Qwen4GgufArchitecture.Of(m)}.{key}'.");
}
