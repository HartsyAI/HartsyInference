using HartsyInference.ModelAssets.Gguf;

namespace HartsyInference.LLM.Qwen4;

/// <summary>Reads the <see cref="Qwen4Config"/> a <c>qwen4exp</c> GGUF declares in its metadata, for a load that has no <c>config.json</c>.</summary>
internal static class Qwen4GgufConfig
{
    private const string Arch = "qwen4exp";

    /// <param name="m">The file's metadata.</param>
    /// <param name="vocabSize">The vocabulary size, the row count of the token embedding.</param>
    /// <exception cref="InvalidDataException">A key the reader needs is missing.</exception>
    internal static Qwen4Config Read(GgufMetadata m, int vocabSize)
    {
        bool[] linear = m.GetBoolArray($"{Arch}.attention.recurrent_layers") ?? throw Missing("attention.recurrent_layers");
        int[] compress = m.GetIntArray($"{Arch}.attention.compress_ratios") ?? [];
        int valueHeads = (int)Required(m, "ssm.time_step_rank");
        int innerSize = (int)Required(m, "ssm.inner_size");
        return new Qwen4Config
        {
            HiddenSize = (int)Required(m, "embedding_length"),
            NumLayers = (int)Required(m, "block_count"),
            VocabSize = vocabSize,
            NumHeads = (int)Required(m, "attention.head_count"),
            NumKvHeads = (int)Required(m, "attention.head_count_kv"),
            HeadDim = (int)Required(m, "attention.key_length"),
            RotaryDim = (int)Required(m, "rope.dimension_count"),
            RopeTheta = Required(m, "rope.freq_base"),
            RmsNormEps = m.GetFloat32($"{Arch}.attention.layer_norm_rms_epsilon", 1e-6f),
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
            PleLayers = m.GetIntArray($"{Arch}.ple.layers") ?? [],
            PleEmbedDim = (int)Required(m, "embedding_length_per_layer_input"),
            PleConvKernel = (int)Required(m, "ple.conv_kernel"),
            NgramSize = (int)Required(m, "ple.ngram_size"),
            HeadsPerNgram = (int)Required(m, "ple.heads_per_ngram"),
            // The trunk reads the per-head vocabulary sizes from the table metadata; the base is not used, so the GGUF carries none.
            NgramVocabSizeBase = 0,
            EosTokenId = (int)Required(m, "ple.eos_token_id"),
        };
    }

    /// <summary>The indexer's pooling group size. The GGUF stores one ratio per layer (0 on the linear-attention layers, the group size on the
    /// full-attention ones); the trunk reads one value, so every full-attention layer must agree. No array means the config default, 4.</summary>
    internal static int CompressRatio(int[] compress, bool[] linear)
    {
        if (compress.Length == 0) return 4;
        int[] full = [.. compress.Where((_, i) => i < linear.Length && !linear[i])];
        if (full.Length == 0) return 4;
        if (full[0] < 1) throw new InvalidDataException($"The qwen4exp GGUF's full-attention compress ratio is {full[0]}; it must be at least 1.");
        if (full.Any(r => r != full[0]))
            throw new InvalidDataException("The qwen4exp GGUF's full-attention compress ratios differ between layers; the trunk reads one indexer_compress_ratio.");
        return full[0];
    }

    private static double Required(GgufMetadata m, string key)
    {
        if (!m.TryGetValue($"{Arch}.{key}", out object? value) || value is null) throw Missing(key);
        return System.Convert.ToDouble(value);
    }

    private static InvalidDataException Missing(string key) => new($"The qwen4exp GGUF has no '{Arch}.{key}'.");
}
