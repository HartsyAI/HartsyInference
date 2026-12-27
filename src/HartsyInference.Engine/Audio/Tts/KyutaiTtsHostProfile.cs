using HartsyInference.Audio.Models.Codecs.Mimi;
using HartsyInference.Audio.Models.Kyutai;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.Engine.Audio;

/// <summary>Private CPU storage of the Kyutai 1.6B speaker model and its DSM Mimi decoder.</summary>
internal readonly record struct KyutaiTtsHostProfile(long MappedBytes, long OwnedBytes, long LoadPeakBytes,
    long VoiceBytes, long DecodeCacheBytes)
{
    private const int Layers = 16;
    private const int Dim = MoshiTransformer.Dim;
    private const int Depth = MoshiDepformer.Dim;

    /// <summary>Read only the two local headers. Voice and utterance allocations belong to the request.</summary>
    internal static KyutaiTtsHostProfile? Read(string dsmPath, string mimiPath)
    {
        if (!File.Exists(dsmPath) || !File.Exists(mimiPath)) return null;
        return Read(SafeTensorHeaderReader.Read(dsmPath).Tensors, SafeTensorHeaderReader.Read(mimiPath).Tensors);
    }

    /// <summary>Validate the actual loader's descriptors before constructing either network.</summary>
    internal static KyutaiTtsHostProfile? Read(IReadOnlyDictionary<string, SafeTensorDescriptor> backbone,
        IReadOnlyDictionary<string, SafeTensorDescriptor> mimi)
    {
        long mapped = checked(MappedExtent(backbone) + MappedExtent(mimi));
        if (!mimi.ContainsKey("quantizer.rvq_first.output_proj.weight")) return null;
        Dictionary<string, SafeTensorDescriptor> adapted = new(StringComparer.Ordinal);
        foreach ((string key, SafeTensorDescriptor value) in mimi)
        {
            if (key.Contains(".parametrizations.weight.", StringComparison.Ordinal) ||
                !adapted.TryAdd(MimiDsmWeights.Remap(key), value)) return null;
        }
        // DSM leaves encoder.model.* unmapped. Only a hybrid layout would also initialize the HF encoder.
        if (adapted.ContainsKey("encoder.layers.0.conv.weight") && adapted.ContainsKey("downsample.conv.weight")) return null;
        Inventory generator = new(backbone), codec = new(adapted);
        Moshi(generator);
        Decoder(codec, MimiConfig.Mimi24kHzDsm);
        if (!generator.Supported || !codec.Supported) return null;
        long retained = checked(generator.Owned + codec.Owned);
        return new(mapped, retained, checked(generator.Owned + codec.Peak), 0, 0);
    }

    /// <summary>Alternative codec exports can still use the generic Mimi loader. The pinned Moshi
    /// backbone always indexes fixed-size projections, including on backends without a CPU profile.</summary>
    internal static void ValidateUnprofiled(IReadOnlyDictionary<string, SafeTensorDescriptor> backbone,
        IReadOnlyDictionary<string, SafeTensorDescriptor> mimi)
    {
        Inventory generator = new(backbone);
        Moshi(generator);
        if (!generator.Supported)
            throw new InvalidDataException("Invalid Kyutai TTS backbone. Check the 1.6B model dimensions and tensor types.");
        if (!mimi.ContainsKey("quantizer.rvq_first.output_proj.weight")) return;
        Inventory decoder = new(mimi.ToDictionary(pair => MimiDsmWeights.Remap(pair.Key), pair => pair.Value, StringComparer.Ordinal));
        Decoder(decoder, MimiConfig.Mimi24kHzDsm);
        if (!decoder.Supported)
            throw new InvalidDataException("Invalid Kyutai Mimi decoder. Check the DSM tensor dimensions and types.");
    }

    /// <summary>The voice loader transposes F32 channel-first data into one retained F32 speaker buffer.</summary>
    internal static int VoiceFrames(string path) => VoiceFrames(SafeTensorHeaderReader.Read(path).Tensors);

    /// <summary>Check the speaker shape and extent against the mapping before transposition.</summary>
    internal static int VoiceFrames(IReadOnlyDictionary<string, SafeTensorDescriptor> descriptors)
    {
        if (!descriptors.TryGetValue("speaker_wavs", out SafeTensorDescriptor? voice) ||
            voice.DType != DType.F32 || voice.Shape.Rank != 3 || voice.Shape[0] != 1 ||
            voice.Shape[1] != MoshiConditioner.SpeakerDim || voice.Shape[2] <= 0 ||
            voice.Shape[2] > int.MaxValue / MoshiConditioner.MaxSpeakers ||
            voice.ByteLength != voice.Shape[2] * MoshiConditioner.SpeakerDim * sizeof(float))
            throw new InvalidDataException("Kyutai TTS requires speaker_wavs as F32 [1, 512, frames].");
        return (int)voice.Shape[2];
    }

    /// <summary>Request-local conditioning and KV in Generate, excluding the transposed voice.</summary>
    internal static long CacheBytes(int voiceFrames, int maxFrames)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(voiceFrames);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(maxFrames);
        checked
        {
            int rows = voiceFrames * MoshiConditioner.MaxSpeakers;
            long cross = (long)rows * Dim * sizeof(float);
            long conditioning = cross + Dim * sizeof(float);
            long crossKv = 2 * Layers * cross;
            long remaining = AfterCrossBytes(maxFrames);
            // The last cross layer holds unpermuted K/V until both destinations exist, before the self cache.
            return conditioning + crossKv + Math.Max(2 * cross, remaining);
        }
    }

    /// <summary>Remaining after computing all cross projections and releasing the unpermuted tensors.</summary>
    internal static long AfterCrossBytes(int maxFrames) =>
        checked(2L * Layers * Dim * (maxFrames + 1) * sizeof(float) + DepthBytes(maxFrames));

    /// <summary>Only the reusable per-frame depth allowance remains once both backbone caches exist.</summary>
    internal static long DepthBytes(int maxFrames) => maxFrames <= 16 ? 0
        : 2L * MoshiDepformer.Layers * Depth * MoshiDepformer.DepQ * sizeof(float);

    /// <summary>Bulk Mimi output phase for an actual number of generated frames, after Generate releases KV.</summary>
    internal static long CodecBytes(int frames)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(frames);
        MimiConfig config = MimiConfig.Mimi24kHzDsm;
        // The last SEANet residual add holds input, projection and result while Decode still owns ctxCf.
        long samples = checked((long)frames * config.SampleRate / config.FrameRate * Mimi.UpStride);
        return checked((3 * config.EncoderDim * samples + (long)Mimi.UpStride * config.LatentDim * frames) * sizeof(float));
    }

    /// <summary>Only new private storage at the start of a streaming decode. Existing generator KV,
    /// old codec history and queued PCM are already reflected in the fresh free-memory reading.</summary>
    internal static long StreamChunkBytes(int priorRows, int frames)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(priorRows);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(frames);
        MimiConfig codec = MimiConfig.Mimi24kHzDsm;
        checked
        {
            long rows = (long)frames * Mimi.UpStride;
            long width = codec.TransformerDim;
            long growth = 2 * width * rows * codec.TransformerLayers * sizeof(float);
            // During the last layer's append, new K and V coexist with their old rows. The input,
            // current state, permuted Q/K/V and mask are still live. SEANet follows after append.
            long append = (2 * width * priorRows + 5 * rows * width + rows * (priorRows + rows)) * sizeof(float);
            // In the last streamed residual block x, ELU(x), its two-sample history extension
            // and the half-width convolution output coexist. Bulk decoding instead pads virtually.
            long samples = rows * codec.SampleRate / codec.FrameRate;
            long residual = CodecBytes(frames) + (codec.EncoderDim / 2 * samples + 2L * codec.EncoderDim) * sizeof(float);
            if (priorRows == 0)
            {
                // At this point in the first chunk we also own the upsampler overlap, initial
                // k7 history and all four pairs of transpose tails and k3 residual histories.
                long tails = (Mimi.UpStride + 6L) * codec.LatentDim;
                int channels = codec.EncoderDim << codec.EncoderRates.Count;
                foreach (int ratio in codec.EncoderRates)
                {
                    channels /= 2;
                    tails += channels * (ratio + 2L);
                }
                residual += tails * sizeof(float);
            }
            return growth + Math.Max(append, residual);
        }
    }

    private static long MappedExtent(IReadOnlyDictionary<string, SafeTensorDescriptor> tensors)
    {
        long end = 0;
        foreach (SafeTensorDescriptor t in tensors.Values)
        {
            if (t.DataOffset < 0 || t.ByteLength != t.DType.ComputeByteCount(t.Shape.ElementCount))
                throw new InvalidDataException($"Invalid Kyutai tensor extent for {t.Name}.");
            end = Math.Max(end, checked(t.DataOffset + t.ByteLength));
        }
        return end;
    }

    private static void Moshi(Inventory weights)
    {
        for (int i = 0; i < Layers; i++)
        {
            string p = $"transformer.layers.{i}";
            weights.Take($"{p}.self_attn.in_proj_weight", new(3 * Dim, Dim));
            weights.Take($"{p}.self_attn.out_proj.weight", new(Dim, Dim));
            weights.Take($"{p}.cross_attention.in_proj_weight", new(3 * Dim, Dim), copy: true);
            weights.Take($"{p}.cross_attention.out_proj.weight", new(Dim, Dim));
            weights.Take($"{p}.norm1.alpha", new(1, 1, Dim), copy: true);
            weights.Take($"{p}.norm2.alpha", new(1, 1, Dim), copy: true);
            weights.Take($"{p}.norm_cross.weight", new(Dim));
            weights.Take($"{p}.norm_cross.bias", new(Dim));
            weights.Take($"{p}.gating.linear_in.weight", new(2 * MoshiTransformer.GateInner, Dim));
            weights.Take($"{p}.gating.linear_out.weight", new(Dim, MoshiTransformer.GateInner));
        }
        weights.Take("out_norm.alpha", new(1, 1, Dim), copy: true);
        Depformer(weights);
        const string Provider = "condition_provider.conditioners";
        weights.Take($"{Provider}.cfg.embed.weight", new(8, MoshiConditioner.CfgInner));
        weights.Take($"{Provider}.cfg.output_proj.weight", new(Dim, MoshiConditioner.CfgInner));
        weights.Take($"{Provider}.control.embed.weight", new(2, Dim));
        weights.Take($"{Provider}.control.output_proj.weight", new(Dim, Dim));
        weights.Take($"{Provider}.speaker_wavs.output_proj.weight", new(Dim, MoshiConditioner.SpeakerDim));
        weights.Take($"{Provider}.speaker_wavs.learnt_padding", new(1, 1, Dim));
        weights.Take("text_emb.weight", new(MoshiTtsGenerator.TextCard + 1, Dim));
        weights.Take("text_emb.out1.weight", new(Dim, Dim));
        weights.Take("text_emb.out2.weight", new(Dim, Dim));
        weights.Take("text_linear.weight", new(MoshiTtsGenerator.TextCard, Dim));
        for (int i = 0; i < MoshiTtsGenerator.NumCodebooks; i++)
            weights.Take($"emb.{i}.weight", new(MoshiTtsGenerator.AudioCard + 1, Dim));
    }

    private static void Depformer(Inventory weights)
    {
        const int Sets = MoshiDepformer.Sets, Inner = MoshiDepformer.GateInner, Rank = MoshiDepformer.LowRank;
        for (int i = 0; i < Sets; i++) weights.Take($"depformer_in.{i}.weight", new(Depth, Dim));
        for (int i = 0; i < MoshiDepformer.DepQ - 1; i++)
        {
            weights.Take($"depformer_emb.{i}.weight", new(MoshiDepformer.Card + 1, Rank));
            weights.Take($"depformer_emb.{i}.low_rank.weight", new(Depth, Rank));
        }
        weights.Take("depformer_text_emb.weight", new(MoshiDepformer.TextCard + 1, Rank));
        weights.Take("depformer_text_emb.out1.weight", new(Depth, Rank));
        weights.Take("depformer_text_emb.out2.weight", new(Depth, Rank));
        for (int layer = 0; layer < MoshiDepformer.Layers; layer++)
        {
            string p = $"depformer.layers.{layer}";
            weights.Take($"{p}.self_attn.in_proj_weight", new(Sets * 3 * Depth, Depth), copy: true);
            weights.Take($"{p}.self_attn.out_proj.weight", new(Sets * Depth, Depth), copy: true);
            weights.Take($"{p}.norm1.alpha", new(1, 1, Depth), copy: true);
            weights.Take($"{p}.norm2.alpha", new(1, 1, Depth), copy: true);
            for (int set = 0; set < Sets; set++)
            {
                weights.Take($"{p}.gating.{set}.linear_in.weight", new(2 * Inner, Depth), copy: true);
                weights.Take($"{p}.gating.{set}.linear_out.weight", new(Depth, Inner));
            }
        }
        for (int cb = 0; cb < MoshiDepformer.DepQ; cb++) weights.Take($"linears.{cb}.weight", new(MoshiDepformer.Card, Depth));
    }

    private static void Decoder(Inventory weights, MimiConfig config)
    {
        int dim = config.CodebookDim, latent = config.LatentDim;
        for (int i = 0; i < config.TotalCodebooks; i++)
        {
            bool first = i < config.NumSemanticCodebooks;
            string group = first ? "semantic" : "acoustic";
            int index = first ? i : i - config.NumSemanticCodebooks;
            string prefix = $"quantizer.{group}_residual_vector_quantizer.layers.{index}.codebook";
            weights.Codebook(prefix, new(config.CodebookSize, dim));
        }
        foreach (string group in new[] { "semantic", "acoustic" })
        {
            string p = $"quantizer.{group}_residual_vector_quantizer";
            weights.Take($"{p}.output_proj.weight", new(latent, dim, 1));
            weights.Take($"{p}.output_proj.bias", new(latent), optional: true);
            weights.Take($"{p}.input_proj.weight", new(dim, latent, 1), optional: true);
            weights.Take($"{p}.input_proj.bias", new(dim), optional: true);
        }
        int width = config.TransformerDim;
        for (int i = 0; i < config.TransformerLayers; i++)
        {
            string p = $"decoder_transformer.transformer.layers.{i}";
            for (int j = 1; j <= 2; j++)
            {
                weights.Take($"{p}.norm{j}.weight", new(width));
                weights.Take($"{p}.norm{j}.bias", new(width));
                weights.Take($"{p}.layer_scale_{j}.scale", new(width));
            }
            weights.Take($"{p}.self_attn.in_proj_weight", new(3 * width, width), copy: true);
            weights.Take($"{p}.self_attn.out_proj.weight", new(width, width));
            weights.Take($"{p}.linear1.weight", new(config.TransformerFfnDim, width));
            weights.Take($"{p}.linear2.weight", new(width, config.TransformerFfnDim));
        }
        int channels = config.EncoderDim << config.EncoderRates.Count;
        Conv("0", latent, channels, 7);
        for (int i = 0; i < config.EncoderRates.Count; i++)
        {
            int up = 2 + 3 * i;
            Conv($"{up}", channels, channels / 2, 2 * config.EncoderRates[i], transpose: true);
            channels /= 2;
            Conv($"{up + 1}.block.1", channels, channels / 2, 3);
            Conv($"{up + 1}.block.3", channels / 2, channels, 1);
        }
        Conv("14", channels, config.Channels, 3);
        weights.Take("upsample.conv.weight", new(latent, 1, 4));

        void Conv(string layer, int input, int output, int kernel, bool transpose = false)
        {
            TensorShape shape = transpose ? new(input, output, kernel) : new(output, input, kernel);
            weights.Take($"decoder.layers.{layer}.conv.weight", shape);
            weights.Take($"decoder.layers.{layer}.conv.bias", new(output));
        }
    }

    private sealed class Inventory(IReadOnlyDictionary<string, SafeTensorDescriptor> tensors)
    {
        internal long Owned { get; private set; }
        internal long Peak { get; private set; }
        internal bool Supported { get; private set; } = true;

        // Alpha flattening and projection splitting allocate their F32 destinations even for an F32 source.
        internal void Take(string name, TensorShape shape, bool copy = false, bool optional = false)
        {
            if (optional && !tensors.ContainsKey(name)) return;
            long widened = Widening(name, shape);
            Owned = checked(Owned + (copy ? shape.ElementCount * sizeof(float) : widened));
            Peak = Math.Max(Peak, Owned);
        }

        internal void Codebook(string name, TensorShape shape)
        {
            long sums = Widening(name + ".embed_sum", shape);
            long usage = Widening(name + ".cluster_usage", new(shape[0]));
            Owned = checked(Owned + shape.ElementCount * sizeof(float));
            Peak = Math.Max(Peak, checked(Owned + sums + usage));
        }

        private long Widening(string name, TensorShape shape)
        {
            if (!tensors.TryGetValue(name, out SafeTensorDescriptor? t) || t.Shape != shape ||
                t.DType != DType.F32 && t.DType != DType.BF16 && t.DType != DType.F16)
            {
                Supported = false;
                return 0;
            }
            return t.DType == DType.F32 ? 0 : checked(shape.ElementCount * sizeof(float));
        }
    }
}
