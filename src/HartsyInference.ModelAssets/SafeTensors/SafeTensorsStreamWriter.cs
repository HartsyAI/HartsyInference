using System.Text;
using System.Text.Json;
using HartsyInference.Core.Tensors;

namespace HartsyInference.ModelAssets.SafeTensors;

/// <summary>Writes a safetensors file one tensor at a time. Each entry is materialized, written and released before the
/// next, so the size of the file does not bound host memory the way <see cref="SafeTensorsWriter.Save"/> does.</summary>
public static unsafe class SafeTensorsStreamWriter
{
    private const int WriteChunkBytes = 1 << 28;

    /// <summary>One tensor to write. <paramref name="Materialize"/> returns the tensor's bytes; <c>Owned</c> says whether the writer
    /// releases it after writing (a conversion) or leaves it alone (a source view).</summary>
    public readonly record struct Entry(string Name, DType DType, TensorShape Shape, Func<(Tensor Tensor, bool Owned)> Materialize);

    /// <summary>Writes <paramref name="entries"/> in order to <paramref name="path"/> through a staging file that is moved into place.</summary>
    public static void Write(string path, IReadOnlyList<Entry> entries, IReadOnlyDictionary<string, string>? metadata = null)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);
        ArgumentNullException.ThrowIfNull(entries);

        byte[] header8 = BuildHeader([.. entries.Select(entry => (entry.Name, entry.DType, entry.Shape))], metadata);
        int padded = header8.Length;

        string staging = $"{path}.{Guid.NewGuid():N}.staging";
        try
        {
            using (FileStream file = new(staging, FileMode.CreateNew, FileAccess.Write, FileShare.None, 1 << 20))
            {
                Span<byte> length = stackalloc byte[8];
                BitConverter.TryWriteBytes(length, (long)padded);
                file.Write(length);
                file.Write(header8, 0, header8.Length);
                foreach (Entry entry in entries)
                {
                    (Tensor tensor, bool owned) = entry.Materialize();
                    try
                    {
                        long bytes = entry.DType.ComputeByteCount(entry.Shape.ElementCount);
                        long available = tensor.DType.ComputeByteCount(tensor.ElementCount);
                        if (tensor.DType != entry.DType || available != bytes)
                        {
                            throw new InvalidOperationException(
                                $"Tensor '{entry.Name}' materialized as {tensor.DType} ({available} bytes), expected {entry.DType} ({bytes} bytes).");
                        }
                        for (long written = 0; written < bytes; written += WriteChunkBytes)
                        {
                            file.Write(new ReadOnlySpan<byte>((byte*)tensor.DataPointer + written, (int)Math.Min(WriteChunkBytes, bytes - written)));
                        }
                    }
                    finally
                    {
                        if (owned)
                        {
                            tensor.Dispose();
                        }
                    }
                }
            }
            File.Move(staging, path, overwrite: true);
        }
        finally
        {
            if (File.Exists(staging))
            {
                File.Delete(staging);
            }
        }
    }

    /// <summary>The JSON header for <paramref name="tensors"/> laid out back to back in order, padded with spaces to an 8-byte boundary as the safetensors format expects.</summary>
    internal static byte[] BuildHeader(IReadOnlyList<(string Name, DType DType, TensorShape Shape)> tensors, IReadOnlyDictionary<string, string>? metadata)
    {
        using MemoryStream headerStream = new();
        using (Utf8JsonWriter header = new(headerStream))
        {
            header.WriteStartObject();
            if (metadata is { Count: > 0 })
            {
                header.WritePropertyName("__metadata__");
                header.WriteStartObject();
                foreach (KeyValuePair<string, string> entry in metadata)
                {
                    header.WriteString(entry.Key, entry.Value);
                }
                header.WriteEndObject();
            }
            long offset = 0;
            foreach ((string name, DType dtype, TensorShape shape) in tensors)
            {
                long bytes = dtype.ComputeByteCount(shape.ElementCount);
                header.WritePropertyName(name);
                header.WriteStartObject();
                header.WriteString("dtype", SafeTensorName(dtype));
                header.WritePropertyName("shape");
                header.WriteStartArray();
                for (int d = 0; d < shape.Rank; d++)
                {
                    header.WriteNumberValue(shape[d]);
                }
                header.WriteEndArray();
                header.WritePropertyName("data_offsets");
                header.WriteStartArray();
                header.WriteNumberValue(offset);
                header.WriteNumberValue(offset + bytes);
                header.WriteEndArray();
                header.WriteEndObject();
                offset += bytes;
            }
            header.WriteEndObject();
        }
        byte[] headerBytes = headerStream.ToArray();
        byte[] padded = new byte[(headerBytes.Length + 7) & ~7];
        Array.Fill(padded, (byte)' ');
        Buffer.BlockCopy(headerBytes, 0, padded, 0, headerBytes.Length);
        return padded;
    }

    private static string SafeTensorName(DType dtype) => dtype.IsQuantized
        ? throw new NotSupportedException($"Streaming safetensors writer does not support {dtype}.")
        : dtype.Name;
}
