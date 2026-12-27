using HartsyInference.Audio.Models.Codecs.Oobleck;
using HartsyInference.Core.Models;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Requests;
using HartsyInference.ModelAssets.SafeTensors;
using Table = System.Collections.Generic.IReadOnlyDictionary<string, HartsyInference.ModelAssets.SafeTensors.SafeTensorDescriptor>;

namespace HartsyInference.Engine.Audio;

/// <summary>Stable Audio Open Small CPU allocations for the released F32 Diffusers layout.</summary>
internal sealed record StableAudioHostProfile(long MappedBytes, long VaeCopies, long Frequencies) : MusicHostProfile(MappedBytes)
{
    internal override long OwnedBytes => checked(VaeCopies + Frequencies);

    protected override string FamilyId => "stableaudio";

    /// <summary>Use preview headers or the actual four open mappings before Oobleck constructs its first private copy.</summary>
    internal static StableAudioHostProfile? Read(Table transformer, Table vae, Table conditioner, Table text)
    {
        long mapped = 0;
        foreach (Table table in new[] { transformer, vae, conditioner, text })
        {
            foreach (SafeTensorDescriptor tensor in table.Values)
            {
                if (tensor.ByteLength != Tensor.ComputeByteSize(tensor.Shape, tensor.DType))
                    throw new InvalidDataException("Stable Audio tensor length does not match its shape.");
                if (tensor.DType != DType.F32) return null;
                mapped = checked(mapped + tensor.ByteLength);
            }
        }
        StableAudioDitConfig config;
        try
        {
            config = StableAudioDitConfig.FromShapes(transformer.ToDictionary(p => p.Key, p => p.Value.Shape));
        }
        catch (NotSupportedException)
        {
            return null;
        }
        T5TextEncoderConfig t5 = T5TextEncoderConfig.T5Base;
        const string timing = "conditioners.seconds_total.embedder.embedding.";
        if (config.HasSecondsStart || config.MaxLatentTokens > IAudioLatentDecoder.DefaultPartFrames
            || !Matches(transformer, "transformer.project_in.weight", new(config.HiddenSize, config.IoChannels))
            || !Matches(transformer, "transformer.project_out.weight", new(config.IoChannels, config.HiddenSize))
            || !Matches(transformer, "transformer.rotary_pos_emb.inv_freq", new(config.RopeDim / 2))
            || !Matches(conditioner, timing + "0.weights", new(128))
            || !Matches(conditioner, timing + "1.weight", new(config.CondTokenDim, 257))
            || !Matches(conditioner, timing + "1.bias", new(config.CondTokenDim))
            || !Matches(text, "shared.weight", new(t5.VocabSize, t5.DModel))
            || !Matches(text, "encoder.final_layer_norm.weight", new(t5.DModel))
            || !Matches(text, $"encoder.block.{t5.NumLayers - 1}.layer.1.DenseReluDense.wi.weight", new(t5.DFf, t5.DModel)))
            return null;

        OobleckConfig codec = OobleckConfig.StableAudioOpen;
        Table flat = OobleckKeyRemap.ToFlatSequentialLayout(vae, codec);
        if (flat.Count != vae.Count) return null;
        long copies = 0;
        foreach ((string key, TensorShape shape, bool owned) in VaeWeights(codec))
        {
            if (!Matches(flat, key, shape)) return null;
            if (owned) copies = checked(copies + flat[key].ByteLength);
        }
        return new StableAudioHostProfile(mapped, copies, transformer["transformer.rotary_pos_emb.inv_freq"].ByteLength);
    }

    private static bool Matches(Table table, string key, TensorShape expected) =>
        table.TryGetValue(key, out SafeTensorDescriptor? tensor) && tensor.Shape == expected;

    /// <summary>Oobleck loads both stacks. A fused weight has the shape of weight_v and each snake table
    /// is exponentiated into a new vector. F32 biases and gains do not require private copies.</summary>
    internal static IReadOnlyList<(string Key, TensorShape Shape, bool Owned)> VaeWeights(OobleckConfig codec)
    {
        List<(string, TensorShape, bool)> weights = [];
        int[] widths = codec.DecoderWidths();
        int[] strides = codec.DecoderStrides();
        int count = strides.Length;
        foreach (bool encoder in new[] { false, true })
        {
            string side = encoder ? "encoder.layers" : "decoder.layers";
            int first = encoder ? widths[^1] : widths[0];
            int last = encoder ? widths[0] : widths[^1];
            int input = encoder ? codec.AudioChannels : codec.DecoderInputChannels;
            Conv(side + ".0", new(first, input, 7), first);
            for (int i = 0; i < count; i++)
            {
                int index = encoder ? count - i - 1 : i;
                int wide = widths[index], narrow = widths[index + 1];
                string prefix = $"{side}.{i + 1}.layers";
                Snake(prefix + (encoder ? ".3" : ".0"), encoder ? narrow : wide);
                TensorShape upDown = new(wide, narrow, 2 * strides[index]);
                Conv(prefix + (encoder ? ".4" : ".1"), upDown, encoder ? wide : narrow);
                for (int j = 0; j < OobleckResidualUnit.Dilations.Length; j++)
                {
                    string unit = $"{prefix}.{j + (encoder ? 0 : 2)}.layers";
                    Snake(unit + ".0", narrow);
                    Snake(unit + ".2", narrow);
                    Conv(unit + ".1", new(narrow, narrow, OobleckResidualUnit.Kernel), narrow);
                    Conv(unit + ".3", new(narrow, narrow, 1), narrow);
                }
            }
            Snake($"{side}.{count + 1}", last);
            int output = encoder ? codec.EncoderHiddenSize : codec.AudioChannels;
            Conv($"{side}.{count + 2}", new(output, last, encoder ? 3 : 7), encoder ? output : 0);
        }
        return weights;

        void Conv(string prefix, TensorShape shape, int bias)
        {
            weights.Add((prefix + ".weight_g", new(shape[0], 1, 1), false));
            weights.Add((prefix + ".weight_v", shape, true));
            if (bias > 0) weights.Add((prefix + ".bias", new(bias), false));
        }

        void Snake(string prefix, int channels)
        {
            weights.Add((prefix + ".alpha", new(1, channels, 1), true));
            weights.Add((prefix + ".beta", new(1, channels, 1), true));
        }
    }

    /// <summary>Decode always runs over the trained window. Trimming holds the full PCM and two result arrays later.</summary>
    internal static (int Samples, long TrimBytes, long DecodeBytes) Geometry(double seconds)
    {
        StableAudioDitConfig config = StableAudioDitConfig.OpenSmall;
        OobleckConfig codec = OobleckConfig.StableAudioOpen;
        int frames = config.MaxLatentTokens;
        long full = codec.DecodedLength(frames);
        int samples = (int)Math.Min(full, seconds * config.SampleRate);
        long trim = checked((full + samples) * codec.AudioChannels * sizeof(float));
        long latent = checked((long)frames * config.IoChannels * sizeof(float));
        // Generate retains both the seed noise and the final ping-pong latent until the trim finishes.
        return (samples, trim, checked(2 * latent + Math.Max(codec.DecodeActivationBytes(frames), trim)));
    }

    internal override (int Batch, int Capacity, PartialHostAdmission Admission) Plan(MusicRequest request)
    {
        HostMemoryEstimate weights = new()
        {
            OwnedBytes = OwnedBytes, StagedBytes = OwnedBytes, MappedBytes = MappedBytes, Declared = false,
            Parts = [new HostMemoryPart("Stable Audio DiT, conditioner, Oobleck and T5", OwnedBytes, MappedBytes, Firm: true)],
        };
        long workspace = Geometry(request.Duration.Filled()).DecodeBytes;
        return (1, StableAudioDitConfig.OpenSmall.MaxLatentTokens, new PartialHostAdmission(
            "Stable Audio Open Small", weights, workspace, "Stable Audio Oobleck decode", false));
    }

    protected override string Describe(MusicRequest request) =>
        $"CPU Stable Audio Open Small decodes the full window, then trims to {Geometry(request.Duration.Filled()).Samples} samples per channel. "
        + "The minimum includes fused VAE weights, snake tables, latents and decoder buffers. "
        + "Tokenizer, T5, denoising and other temporary allocation peaks are unknown.";
}
