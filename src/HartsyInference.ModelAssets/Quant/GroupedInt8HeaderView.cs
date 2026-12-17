using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.SafeTensors;
using Microsoft.Win32.SafeHandles;

namespace HartsyInference.ModelAssets.Quant;

/// <summary>A safetensors header with each ComfyUI grouped INT8 weight (<c>asym_w4a8_int8</c>, <c>w6a8_int8</c>) described
/// by its logical <c>[N, K]</c> shape, the INT8 grid the load decodes it to (<see cref="W4A8ConvRotCodec"/>), instead of its
/// packed <c>[N, K·bits/8]</c> storage.</summary>
/// <remarks><para>A planner checks weight shapes from the header alone, and a packed width cannot say its K: a W6A8 row of
/// 4032 bytes is K = 5376 at 6 bits or K = 8064 at 4. ComfyUI takes K as <c>s_rel</c> columns times the layer's
/// <c>group_size</c>, which lives in the layer's <c>.comfy_quant</c> blob, so this reads those blobs (tens of bytes each)
/// and nothing else of the payload.</para>
/// <para>A rewritten descriptor keeps its dtype (I8) and data offset; its <see cref="SafeTensorDescriptor.ByteLength"/> is
/// the decoded grid's, N·K, so shape, dtype and length agree. It describes what the load holds, not where to read.</para></remarks>
public static class GroupedInt8HeaderView
{
    /// <summary>Returns <paramref name="descriptors"/> with every grouped INT8 weight at its logical shape, or the same
    /// dictionary when the file has none.</summary>
    /// <exception cref="HartsyInferenceException">A layer declares a grouped format but its companions are missing or its
    /// packed width does not hold the declared codes.</exception>
    public static IReadOnlyDictionary<string, SafeTensorDescriptor> Apply(string path,
        IReadOnlyDictionary<string, SafeTensorDescriptor> descriptors)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);
        ArgumentNullException.ThrowIfNull(descriptors);
        // Only a header that has grouped scales is opened again, so every other file costs one key scan.
        if (!HasGroupedScales(descriptors))
            return descriptors;
        using SafeFileHandle handle = File.OpenHandle(path, FileMode.Open, FileAccess.Read, FileShare.Read);
        return Apply(descriptors, blob => ReadBlob(handle, blob, path), path);
    }

    /// <summary><see cref="Apply(string, IReadOnlyDictionary{string, SafeTensorDescriptor})"/> with the
    /// <c>.comfy_quant</c> bytes supplied by <paramref name="readBlob"/> rather than read from a file.</summary>
    /// <param name="source">Names the checkpoint in a refusal.</param>
    public static IReadOnlyDictionary<string, SafeTensorDescriptor> Apply(
        IReadOnlyDictionary<string, SafeTensorDescriptor> descriptors, Func<SafeTensorDescriptor, byte[]> readBlob,
        string source)
    {
        ArgumentNullException.ThrowIfNull(descriptors);
        ArgumentNullException.ThrowIfNull(readBlob);
        if (!HasGroupedScales(descriptors))
            return descriptors;

        Dictionary<string, SafeTensorDescriptor>? result = null;
        foreach ((string key, SafeTensorDescriptor blob) in descriptors)
        {
            if (!key.EndsWith(ComfyQuantDescriptor.Suffix, StringComparison.Ordinal)
                || blob.DType != DType.U8 || blob.ByteLength is <= 0 or > 4096)
            {
                continue;
            }
            ComfyQuantDescriptor? quant = ComfyQuantDescriptor.TryParse(TrimPadding(readBlob(blob)));
            if (quant is null || !W4A8ConvRotCodec.IsFormat(quant.Format))
                continue;
            string stem = key[..^ComfyQuantDescriptor.Suffix.Length];
            (result ??= new Dictionary<string, SafeTensorDescriptor>(descriptors, StringComparer.Ordinal))[stem + ".weight"] =
                Logical(stem, quant, descriptors, source);
        }
        return result ?? descriptors;
    }

    private static bool HasGroupedScales(IReadOnlyDictionary<string, SafeTensorDescriptor> descriptors) =>
        descriptors.Keys.Any(key => key.EndsWith(".weight_s_rel", StringComparison.Ordinal));

    /// <summary>A fixed-width U8 blob can carry trailing NUL padding, as CheckpointConvertUtils.TryReadComfyQuant allows.</summary>
    private static ReadOnlySpan<byte> TrimPadding(ReadOnlySpan<byte> bytes)
    {
        int end = bytes.Length;
        while (end > 0 && bytes[end - 1] == 0) end--;
        return bytes[..end];
    }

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
        // ComfyUI's default group, as CheckpointConvertUtils.DequantW4A8 decodes it.
        int group = quant.GroupSize > 0 ? quant.GroupSize : 16;
        long rows = weight.Shape.Rank == 2 ? weight.Shape[0] : -1;
        long k = sRel.Shape.Rank == 2 ? sRel.Shape[1] * group : -1;
        int? bits = rows < 0 ? null : W4A8ConvRotCodec.TryBitsFor(weight.Shape[1], k);
        int declared = W4A8ConvRotCodec.DeclaredBits(quant.Format);
        if (weight.DType != DType.I8 || bits is null || declared > 0 && bits != declared || sRel.Shape[0] != rows
            || sRel.DType != DType.F8E4M3 && sRel.DType != DType.F32 && sRel.DType != DType.U8
            || sChannel.DType != DType.F32 || sChannel.Shape.ElementCount != rows)
        {
            throw new HartsyInferenceException(
                $"'{path}': '{stem}' declares {quant.Format} with group {group}, but its weight {weight.DType} {weight.Shape}, "
                + $"s_rel {sRel.DType} {sRel.Shape} and s_channel {sChannel.DType} {sChannel.Shape} are not that layout.");
        }
        return new SafeTensorDescriptor
        {
            Name = weight.Name,
            DType = DType.I8,
            Shape = new TensorShape(rows, k),
            DataOffset = weight.DataOffset,
            ByteLength = rows * k,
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
