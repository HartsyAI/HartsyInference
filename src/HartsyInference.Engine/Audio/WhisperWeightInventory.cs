using System.Diagnostics.CodeAnalysis;
using System.Text.Json;
using HartsyInference.Audio.Models.Whisper;
using HartsyInference.Audio.Pipelines;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Dispatch;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.Engine.Audio;

/// <summary>Batch Whisper weights and one decode state. Excludes the waveform, temporary workspaces and allocator reserve.</summary>
internal sealed record WhisperWeightInventory(string Repo, WhisperConfig Config, long MappedBytes, long MaterializedBytes,
    long BorrowedBytes, long EncoderDeviceBytes, long DecoderDeviceBytes, bool TiedOutput)
{
    /// <summary>Cold host footprint if the entire source mapping stays paged in during F32 conversion.</summary>
    internal long HostWeightBytes => checked(MappedBytes + MaterializedBytes);

    /// <summary>Resident device weights across both phases. The decoder does not evict the encoder.</summary>
    internal long DeviceWeightBytes => checked(EncoderDeviceBytes + DecoderDeviceBytes);

    /// <summary>One serial window, including the preallocated self-attention cache and the full cross-attention cache.</summary>
    internal long DecodeCacheBytes => checked(2L * sizeof(float) * Config.DecoderLayers * Config.HiddenSize
        * (Config.MaxAudioPositions + Config.MaxTextPositions));

    /// <summary>Uses the same selector as TranscribeService, including its per-family variant resolution.</summary>
    internal static bool TryRead(ModelSpec spec, [NotNullWhen(true)] out WhisperWeightInventory? inventory, out string reason)
    {
        AudioModelSelector selector = AudioModelSelector.Parse(spec);
        if (spec.Modality != Modality.Transcribe || !SttCatalog.IsWhisperFamily(selector.Id))
        {
            inventory = null;
            reason = "Only batch Whisper and DistilWhisper have this weight profile.";
            return false;
        }
        return TryRead(SttCatalog.Resolve(selector.Id).ResolveRepo(selector.Variant), out inventory, out reason);
    }

    /// <summary>Reads an already-resolved batch Whisper repo locally. An incomplete installation has no forecast.</summary>
    internal static bool TryRead(string repo, [NotNullWhen(true)] out WhisperWeightInventory? inventory, out string reason)
        => TryInspect(() =>
        {
            (WhisperConfig config, SafeTensorHeader header) = WhisperPipeline.ReadLocalHeader(repo);
            return Read(repo, config, header);
        }, out inventory, out reason);

    /// <summary>Inspects a caller-selected Whisper directory without falling back to a cached release or downloading files.</summary>
    internal static bool TryReadFolder(string folder, string? modelName, [NotNullWhen(true)] out WhisperWeightInventory? inventory,
        out string reason)
        => TryInspect(() =>
        {
            (string name, WhisperConfig config, SafeTensorHeader header) = WhisperPipeline.ReadFolderHeader(folder, modelName);
            if (config.EncoderLayers < 0 || config.DecoderLayers < 0 || config.MaxAudioPositions <= 0 || config.MaxTextPositions <= 0
                || config.HiddenSize <= 0 || config.NumHeads <= 0 || config.HiddenSize % config.NumHeads != 0
                || config.IntermediateSize <= 0 || config.NumMelBins <= 0 || config.VocabSize <= 0)
                throw new InvalidDataException("Invalid Whisper geometry in config.json.");
            return Read(name, config, header);
        }, out inventory, out reason);

    private static bool TryInspect(Func<WhisperWeightInventory> inspect, [NotNullWhen(true)] out WhisperWeightInventory? inventory,
        out string reason)
    {
        try
        {
            inventory = inspect();
            reason = string.Empty;
            return true;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or InvalidDataException or JsonException
            or HartsyInferenceException or NotSupportedException or ArgumentException or OverflowException or InvalidOperationException)
        {
            inventory = null;
            reason = ex switch
            {
                FileNotFoundException { FileName: string name } when WhisperPipeline.ModelFiles.Any(f => f.Name == name)
                    => $"The local Whisper installation lacks {name}.",
                ArgumentException => "The requested Whisper release has no known configuration.",
                InvalidDataException or NotSupportedException => ex.Message,
                _ => "The local Whisper configuration or weight header could not be read. Check the installation.",
            };
            return false;
        }
    }

    /// <summary>Checks the tensors consumed by WhisperEncoder and WhisperDecoder without opening the mapped payload.</summary>
    internal static WhisperWeightInventory Read(string repo, WhisperConfig config, SafeTensorHeader header)
    {
        IReadOnlyDictionary<string, SafeTensorDescriptor> tensors = header.Tensors;
        long converted = 0;
        long borrowed = 0;
        int d = config.HiddenSize;
        int f = config.IntermediateSize;

        long Weight(string key, TensorShape expected)
        {
            if (!tensors.TryGetValue(key, out SafeTensorDescriptor? tensor))
                throw new InvalidDataException($"Missing Whisper weight '{key}'.");
            if (tensor.Shape != expected || tensor.ByteLength != Tensor.ComputeByteSize(tensor.Shape, tensor.DType))
                throw new InvalidDataException($"Invalid Whisper weight '{key}', expected {expected} with a complete payload.");
            long bytes = checked(expected.ElementCount * sizeof(float));
            if (tensor.DType == DType.F32)
                borrowed = checked(borrowed + bytes);
            else if (tensor.DType == DType.F16 || tensor.DType == DType.BF16)
                converted = checked(converted + bytes);
            else
                throw new NotSupportedException($"Whisper weight '{key}' has unprofiled dtype {tensor.DType.Name}.");
            return bytes;
        }

        long Norm(string key) => Weight(key + ".weight", new(d)) + Weight(key + ".bias", new(d));

        void Positions(string key, int minimumRows)
        {
            if (!tensors.TryGetValue(key, out SafeTensorDescriptor? tensor)
                || tensor.Shape.Rank != 2 || tensor.Shape[0] < minimumRows)
                throw new InvalidDataException($"Whisper needs {minimumRows} position rows in '{key}'.");
            Weight(key, new(tensor.Shape[0], d));
        }

        long Attention(string key, bool optionalKeyBias)
        {
            long bytes = Norm(key + "_layer_norm");
            foreach (string projection in new[] { "q_proj", "k_proj", "v_proj", "out_proj" })
            {
                string prefix = $"{key}.{projection}";
                bytes += Weight(prefix + ".weight", new(d, d));
                if (projection != "k_proj" || (optionalKeyBias && tensors.ContainsKey(prefix + ".bias")))
                    bytes += Weight(prefix + ".bias", new(d));
            }
            return bytes;
        }

        long Layers(string component, int count, bool decoder)
        {
            long bytes = Norm(component + ".layer_norm");
            for (int i = 0; i < count; i++)
            {
                string layer = $"{component}.layers.{i}";
                bytes += Attention(layer + ".self_attn", optionalKeyBias: !decoder);
                if (decoder) bytes += Attention(layer + ".encoder_attn", optionalKeyBias: false);
                bytes += Norm(layer + ".final_layer_norm");
                bytes += Weight(layer + ".fc1.weight", new(f, d)) + Weight(layer + ".fc1.bias", new(f));
                bytes += Weight(layer + ".fc2.weight", new(d, f)) + Weight(layer + ".fc2.bias", new(d));
            }
            return bytes;
        }

        // Batch one adds the encoder's position rows on device. Decoder lookup reads both tables on the host.
        long encoder = Layers("model.encoder", config.EncoderLayers, decoder: false);
        encoder += Weight("model.encoder.conv1.weight", new(d, config.NumMelBins, 3)) + Weight("model.encoder.conv1.bias", new(d));
        encoder += Weight("model.encoder.conv2.weight", new(d, d, 3)) + Weight("model.encoder.conv2.bias", new(d));
        Positions("model.encoder.embed_positions.weight", config.MaxAudioPositions);
        encoder += (long)config.MaxAudioPositions * d * sizeof(float);
        long decoder = Layers("model.decoder", config.DecoderLayers, decoder: true);
        Positions("model.decoder.embed_positions.weight", config.MaxTextPositions);
        TensorShape vocabulary = new(config.VocabSize, d);
        long embedding = Weight("model.decoder.embed_tokens.weight", vocabulary);
        bool tied = !tensors.ContainsKey("proj_out.weight");
        decoder += tied ? embedding : Weight("proj_out.weight", vocabulary);
        return new WhisperWeightInventory(repo, config, header.FileLength, converted, borrowed, encoder, decoder, tied);
    }
}
