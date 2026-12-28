using System.IO.Compression;
using System.Text.Json;
using HartsyInference.Audio.Io;
using HartsyInference.Audio.Models.DeFormer;
using HartsyInference.Audio.Pipelines;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.PyTorch;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.Engine.Audio;

/// <summary>Local release metadata only. A matching header never substitutes for the loader's SHA-256 check.</summary>
internal static class DeFormerWeightInventory
{
    private const int MaxHeader = 8 << 20;

    internal static AudioLoadProfile Read(FileStream source, string variant)
    {
        try
        {
            long length = source.Length;
            if (DeFormerPipeline.Release(variant, length).Exported)
            {
                SafeTensorHeader header = SafeTensorHeaderReader.Read(source, MaxHeader);
                return Measure(variant, header.FileLength, header.Tensors.Select(static pair =>
                    (pair.Key, pair.Value.Shape, pair.Value.DType, false)));
            }

            // The original release stores the tensor table in data.pkl. Bound its expanded size before
            // asking the restricted reader to inspect this as-yet unverified archive during a preview.
            using (ZipArchive zip = new(source, ZipArchiveMode.Read, leaveOpen: true))
            {
                if (zip.Entries.Any(static entry => entry.Name == "data.pkl" && entry.Length > MaxHeader))
                    throw new InvalidDataException("DeFormer tensor table exceeds the metadata limit.");
            }
            source.Position = 0;
            return Measure(variant, length, PytorchEnvelopeReader.Inspect(source, "model", "").Select(static tensor =>
                (tensor.Name["model.".Length..], tensor.Shape, tensor.DType, tensor.RequiresReorder)));
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException or InvalidDataException or JsonException
            or HartsyInferenceException or NotSupportedException or ArgumentException or OverflowException or InvalidOperationException)
        {
            throw new InvalidDataException("Invalid local DeFormer checkpoint. Check the selected S or M release and its tensor table.");
        }
    }

    internal static AudioLoadProfile Measure(string variant, long fileBytes,
        IEnumerable<(string Name, TensorShape Shape, DType Type, bool Reorder)> tensors)
    {
        bool mapped = DeFormerPipeline.Release(variant, fileBytes).Exported;
        int count = 0;
        bool embedding = false;
        long bytes = 0, peak = 0;
        foreach ((string name, TensorShape shape, DType type, bool reorder) in tensors)
        {
            if (type != DType.F32 || shape.ElementCount <= 0)
                throw new InvalidDataException("Expected FP32 DeFormer tensors.");
            if (name == "bottleneck.embed")
                embedding = shape.Rank == 4 && shape[3] == Width(variant);
            count++;
            long size = checked(shape.ElementCount * sizeof(float));
            bytes = checked(bytes + size);
            // ReadTensor may temporarily copy this source to make it row-major. Earlier rows are already owned.
            peak = Math.Max(peak, checked(bytes + (reorder ? size : 0)));
        }
        if (!embedding || count != (variant == "deformer_s" ? 385 : 517) || bytes > fileBytes)
            throw new InvalidDataException("Unexpected DeFormer tensor inventory.");
        // Placement of individual GPU weights and kernel scratch is unknown.
        return mapped ? new AudioLoadProfile(fileBytes, 0, 0, 0)
            : new AudioLoadProfile(0, bytes, 0, 0) { LoadScratchBytes = peak - bytes };
    }

    private static int Width(string variant) => variant switch
    {
        "deformer_s" => 512,
        "deformer_m" => 768,
        _ => throw new ArgumentException("Choose deformer_s or deformer_m.", nameof(variant)),
    };

    /// <summary>The four-second window is padded even for short input. Blend also holds one coverage vector
    /// and twelve stereo outputs during Demix. A preview without an input length omits those arrays.</summary>
    internal static long WorkspaceBytes(string variant, int samples, bool cpu = true, bool encode = false)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(samples);
        long outputs = 2L * DeFormerPipeline.Sources.Count * samples * sizeof(float);
        long forward = checked(DeFormerNetwork.HostWorkspaceBytes(Width(variant), cpu) + outputs + (long)samples * sizeof(float));
        return encode ? Math.Max(forward, checked(outputs + EncodingBytes(samples))) : forward;
    }

    /// <summary>The last stereo WAV overlaps the previous files. The caller already owns the stems.</summary>
    internal static long EncodingBytes(int samples)
    {
        long final = WavFile.EncodePeakBytes(samples, 2, WavSampleFormat.Pcm16);
        return checked(final + (DeFormerPipeline.Sources.Count - 1) * WavFile.FileBytes(samples, 2, WavSampleFormat.Pcm16));
    }
}
