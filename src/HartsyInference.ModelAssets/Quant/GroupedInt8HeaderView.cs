using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Models;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.SafeTensors;
using Microsoft.Win32.SafeHandles;

namespace HartsyInference.ModelAssets.Quant;

/// <summary>A safetensors header with each ComfyUI grouped INT8 weight (<c>asym_w4a8_int8</c>, <c>w6a8_int8</c>) described
/// by its logical <c>[N, K]</c> shape and decoded dtype (<see cref="W4A8ConvRotCodec"/>), instead of its
/// packed <c>[N, K·bits/8]</c> storage.</summary>
/// <remarks><para>A planner checks weight shapes from the header alone, and a packed width cannot say its K: a W6A8 row of
/// 4032 bytes is K = 5376 at 6 bits or K = 8064 at 4. ComfyUI takes K as <c>s_rel</c> columns times the layer's
/// <c>group_size</c>, which lives in the layer's <c>.comfy_quant</c> blob, so this reads those blobs (tens of bytes each)
/// and nothing else of the payload.</para>
/// <para>A rewritten descriptor keeps its data offset; its <see cref="SafeTensorDescriptor.ByteLength"/> is
/// the decoded grid's, N·K, so shape, dtype and length agree. It describes what the load holds, not where to read. The load
/// decodes those weights into owned host memory at open (<c>CheckpointSource</c>), which is why
/// <see cref="GroupedInt8Header.DecodedWeights"/> names them: a memory estimate counts them as owned, not as mapped file
/// pages.</para></remarks>
public static class GroupedInt8HeaderView
{
    /// <summary><see cref="Apply(string, IReadOnlyDictionary{string, SafeTensorDescriptor})"/> over a header already read from
    /// <paramref name="path"/>; a GGUF header, which carries no ComfyUI descriptors, passes through.</summary>
    public static GroupedInt8Header Apply(string path, CheckpointHeader header)
    {
        ArgumentNullException.ThrowIfNull(header);
        return header.Format == ModelFormat.SafeTensors
            ? Apply(path, header.Descriptors)
            : new GroupedInt8Header(header.Descriptors, NoWeights);
    }

    /// <summary>Returns <paramref name="descriptors"/> with every grouped INT8 weight at its logical shape, and those weights'
    /// keys; the same dictionary and no keys when the file has none.</summary>
    /// <exception cref="HartsyInferenceException">A layer declares a grouped format but its companions are missing or its
    /// packed width does not hold the declared codes.</exception>
    public static GroupedInt8Header Apply(string path, IReadOnlyDictionary<string, SafeTensorDescriptor> descriptors)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);
        ArgumentNullException.ThrowIfNull(descriptors);
        // Only a header that has grouped scales is opened again, so every other file costs one key scan.
        if (!HasGroupedScales(descriptors))
            return new GroupedInt8Header(descriptors, NoWeights);
        using SafeFileHandle handle = File.OpenHandle(path, FileMode.Open, FileAccess.Read, FileShare.Read);
        return Apply(descriptors, blob => ReadBlob(handle, blob, path), path);
    }

    /// <summary><see cref="Apply(string, IReadOnlyDictionary{string, SafeTensorDescriptor})"/> with the
    /// <c>.comfy_quant</c> bytes supplied by <paramref name="readBlob"/> rather than read from a file.</summary>
    /// <param name="source">Names the checkpoint in a refusal.</param>
    public static GroupedInt8Header Apply(IReadOnlyDictionary<string, SafeTensorDescriptor> descriptors,
        Func<SafeTensorDescriptor, byte[]> readBlob, string source)
    {
        ArgumentNullException.ThrowIfNull(descriptors);
        ArgumentNullException.ThrowIfNull(readBlob);
        if (!HasGroupedScales(descriptors))
            return new GroupedInt8Header(descriptors, NoWeights);

        Dictionary<string, SafeTensorDescriptor>? result = null;
        HashSet<string> decoded = new(StringComparer.Ordinal);
        foreach ((string key, SafeTensorDescriptor blob) in descriptors)
        {
            if (!key.EndsWith(ComfyQuantDescriptor.Suffix, StringComparison.Ordinal)
                || blob.DType != DType.U8 || blob.ByteLength is <= 0 or > 4096)
            {
                continue;
            }
            ComfyQuantDescriptor? quant = ComfyQuantDescriptor.TryParsePadded(readBlob(blob));
            if (quant is null || !W4A8ConvRotCodec.IsFormat(quant.Format))
                continue;
            string stem = key[..^ComfyQuantDescriptor.Suffix.Length];
            (result ??= new Dictionary<string, SafeTensorDescriptor>(descriptors, StringComparer.Ordinal))[stem + ".weight"] =
                Logical(stem, quant, descriptors, source);
            decoded.Add(stem + ".weight");
        }
        return new GroupedInt8Header(result ?? descriptors, decoded);
    }

    private static readonly IReadOnlySet<string> NoWeights = new HashSet<string>(StringComparer.Ordinal);

    private static bool HasGroupedScales(IReadOnlyDictionary<string, SafeTensorDescriptor> descriptors) =>
        descriptors.Keys.Any(key => key.EndsWith(".weight_s_rel", StringComparison.Ordinal));

    private static SafeTensorDescriptor Logical(string stem, ComfyQuantDescriptor quant,
        IReadOnlyDictionary<string, SafeTensorDescriptor> descriptors, string path)
    {
        if (!descriptors.TryGetValue(stem + ".weight", out SafeTensorDescriptor? weight)
            || !descriptors.TryGetValue(stem + ".weight_s_rel", out SafeTensorDescriptor? sRel)
            || !descriptors.TryGetValue(stem + ".weight_s_channel", out SafeTensorDescriptor? sChannel))
        {
            throw new HartsyInferenceException(
                $"'{path}': '{stem}' declares {quant.Format} but lacks its weight, weight_s_rel or weight_s_channel.");
        }
        int group = quant.EffectiveGroupSize;
        int rank = weight.Shape.Rank;
        bool matching = rank >= 2 && sRel.Shape.Rank == rank;
        long rows = 1;
        for (int i = 0; i < rank - 1 && matching; i++)
        {
            matching = weight.Shape[i] == sRel.Shape[i];
            rows *= weight.Shape[i];
        }
        long k = matching ? sRel.Shape[rank - 1] * group : -1;
        int? bits = matching ? W4A8ConvRotCodec.TryBitsFor(weight.Shape[rank - 1], k) : null;
        int declared = W4A8ConvRotCodec.DeclaredBits(quant.Format);
        if (weight.DType != DType.I8 || bits is null || declared > 0 && bits != declared
            || sRel.DType != DType.F8E4M3 && sRel.DType != DType.F32 && sRel.DType != DType.F16 && sRel.DType != DType.BF16
                && sRel.DType != DType.U8
            || sChannel.Shape.ElementCount != rows)
        {
            throw new HartsyInferenceException(
                $"'{path}': '{stem}' declares {quant.Format} with group {group}, but its weight {weight.DType} {weight.Shape}, "
                + $"s_rel {sRel.DType} {sRel.Shape} and s_channel {sChannel.DType} {sChannel.Shape} are not that layout.");
        }
        DType decodedType = !descriptors.ContainsKey(stem + ".weight_correction") && sChannel.DType == DType.F32
            ? DType.I8 : DType.BF16;
        Span<long> dimensions = stackalloc long[rank];
        weight.Shape.CopyDimsTo(dimensions);
        dimensions[rank - 1] = k;
        return new SafeTensorDescriptor
        {
            Name = weight.Name,
            DType = decodedType,
            Shape = new TensorShape(dimensions),
            DataOffset = weight.DataOffset,
            ByteLength = decodedType.ComputeByteCount(rows * k),
        };
    }

    private static byte[] ReadBlob(SafeFileHandle handle, SafeTensorDescriptor blob, string path)
    {
        byte[] bytes = new byte[blob.ByteLength];
        int done = 0;
        while (done < bytes.Length)
        {
            int read = RandomAccess.Read(handle, bytes.AsSpan(done), blob.DataOffset + done);
            if (read == 0)
                throw new HartsyInferenceException($"'{path}' ended inside the '{blob.Name}' descriptor; the file is truncated.");
            done += read;
        }
        return bytes;
    }
}

/// <summary>A header as <see cref="GroupedInt8HeaderView"/> reads it.</summary>
/// <param name="Descriptors">Every tensor, grouped INT8 weights at their logical <c>[N, K]</c> shape.</param>
/// <param name="DecodedWeights">The <c>.weight</c> keys of the grouped layers the load decodes into owned memory.</param>
public sealed record GroupedInt8Header(IReadOnlyDictionary<string, SafeTensorDescriptor> Descriptors,
    IReadOnlySet<string> DecodedWeights);
