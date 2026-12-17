using System.Buffers.Binary;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Tensors;

namespace HartsyInference.ModelAssets.SafeTensors;

/// <summary>Writes and reads a whole safetensors file as a byte array: the container for a small bundle of arrays and string notes that travels as one value,
/// where <see cref="SafeTensorsWriter"/> and <see cref="SafeTensorHeaderReader"/> work on files.</summary>
public static class SafeTensorsBlob
{
    /// <summary>The file for <paramref name="entries"/>, back to back in order, with <paramref name="metadata"/> as its <c>__metadata__</c> object.</summary>
    public static byte[] Write(IReadOnlyList<SafeTensorsBlobEntry> entries, IReadOnlyDictionary<string, string>? metadata = null)
    {
        ArgumentNullException.ThrowIfNull(entries);
        byte[] header = SafeTensorsStreamWriter.BuildHeader(
            [.. entries.Select(entry => (entry.Name, entry.DType, new TensorShape(entry.Shape.AsSpan())))], metadata);
        long total = 8 + header.Length + entries.Sum(entry => (long)entry.Data.Length);
        byte[] file = new byte[checked((int)total)];
        BinaryPrimitives.WriteInt64LittleEndian(file, header.Length);
        header.CopyTo(file.AsSpan(8));
        int at = 8 + header.Length;
        foreach (SafeTensorsBlobEntry entry in entries)
        {
            long expected = entry.DType.ComputeByteCount(new TensorShape(entry.Shape.AsSpan()).ElementCount);
            if (expected != entry.Data.Length)
                throw new ArgumentException($"Array '{entry.Name}' holds {entry.Data.Length} bytes but its shape and type need {expected}.", nameof(entries));
            entry.Data.Span.CopyTo(file.AsSpan(at));
            at += entry.Data.Length;
        }
        return file;
    }

    /// <summary>Reads <paramref name="bytes"/> as a safetensors file. Everything is checked before any array is copied: the length against <paramref name="limits"/>,
    /// the header's own length, its JSON, every array's extent against the file and against its type and shape.</summary>
    /// <param name="label">What to call the blob in an error.</param>
    /// <exception cref="HartsyInferenceException">The bytes are not a safetensors file, or are over a limit.</exception>
    public static SafeTensorsBlobContents Read(ReadOnlyMemory<byte> bytes, SafeTensorsBlobLimits limits, string label)
    {
        if (bytes.Length > limits.MaxBytes)
            throw new HartsyInferenceException($"{label} is {bytes.Length} bytes, over the {limits.MaxBytes}-byte limit.");
        if (bytes.Length < 8)
            throw new HartsyInferenceException($"{label} is {bytes.Length} bytes, too small to be a safetensors file.");
        long headerLength = SafeTensorHeaderReader.CheckHeaderLength(BinaryPrimitives.ReadUInt64LittleEndian(bytes.Span), bytes.Length, limits.MaxHeaderBytes, label);
        SafeTensorHeader header = SafeTensorHeaderReader.Parse(bytes.Slice(8, (int)headerLength), headerLength, bytes.Length, label);
        if (header.Tensors.Count > limits.MaxTensors)
            throw new HartsyInferenceException($"{label} holds {header.Tensors.Count} arrays, over the limit of {limits.MaxTensors}.");
        return new SafeTensorsBlobContents(bytes, header);
    }
}
