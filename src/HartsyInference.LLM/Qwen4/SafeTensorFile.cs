using System.Buffers.Binary;
using System.Text.Json;
using Microsoft.Win32.SafeHandles;

namespace HartsyInference.LLM.Qwen4;

/// <summary>Reads tensors out of one safetensors file by positional reads (no whole-file load, no mapping), converting
/// BF16 and F32 to F32. Used by the phase 1 reference; the engine's loaders stay the production route.</summary>
public sealed class SafeTensorFile : IDisposable, IRowTable
{
    // A bare handle, not a FileStream: FileStream.SafeFileHandle flushes the stream's read buffer (a seek) on each access, which raced when
    // threads read at once.
    private readonly SafeFileHandle _handle;
    private readonly long _dataStart;
    private readonly Dictionary<string, Entry> _entries;

    private readonly record struct Entry(string Dtype, int[] Shape, long Begin, long End);

    private SafeTensorFile(SafeFileHandle handle, long dataStart, Dictionary<string, Entry> entries)
    {
        _handle = handle;
        _dataStart = dataStart;
        _entries = entries;
    }

    public IEnumerable<string> Keys => _entries.Keys;

    public static SafeTensorFile Open(string path)
    {
        SafeFileHandle handle = File.OpenHandle(path, FileMode.Open, FileAccess.Read, FileShare.Read, FileOptions.RandomAccess);
        try
        {
            byte[] lenBytes = new byte[8];
            ReadAt(handle, 0, lenBytes);
            long headerLen = BinaryPrimitives.ReadInt64LittleEndian(lenBytes);
            if (headerLen <= 0 || headerLen > 100_000_000) throw new InvalidDataException($"'{path}' has a bad header length.");
            byte[] header = new byte[headerLen];
            ReadAt(handle, 8, header);
            Dictionary<string, Entry> entries = new(StringComparer.Ordinal);
            using JsonDocument doc = JsonDocument.Parse(header);
            foreach (JsonProperty p in doc.RootElement.EnumerateObject())
            {
                if (p.Name == "__metadata__") continue;
                string dtype = p.Value.GetProperty("dtype").GetString() ?? "";
                int[] shape = p.Value.GetProperty("shape").EnumerateArray().Select(e => e.GetInt32()).ToArray();
                JsonElement off = p.Value.GetProperty("data_offsets");
                entries[p.Name] = new Entry(dtype, shape, off[0].GetInt64(), off[1].GetInt64());
            }
            return new SafeTensorFile(handle, 8 + headerLen, entries);
        }
        catch
        {
            handle.Dispose();
            throw;
        }
    }

    /// <summary>Reads one tensor as F32; <paramref name="shape"/> is its safetensors shape.</summary>
    public float[] ReadF32(string key, out int[] shape)
    {
        if (!_entries.TryGetValue(key, out Entry e)) throw new KeyNotFoundException($"No tensor '{key}' in this file.");
        shape = e.Shape;
        long bytes = e.End - e.Begin;
        byte[] raw = new byte[bytes];
        ReadAt(_dataStart + e.Begin, raw);
        switch (e.Dtype)
        {
            case "F32":
                {
                    float[] f = new float[bytes / 4];
                    Buffer.BlockCopy(raw, 0, f, 0, raw.Length);
                    return f;
                }
            case "BF16":
                {
                    float[] f = new float[bytes / 2];
                    for (int i = 0; i < f.Length; i++)
                    {
                        uint bits = (uint)BinaryPrimitives.ReadUInt16LittleEndian(raw.AsSpan(i * 2, 2)) << 16;
                        f[i] = BitConverter.Int32BitsToSingle((int)bits);
                    }
                    return f;
                }
            default:
                throw new InvalidDataException($"Tensor '{key}' has dtype {e.Dtype}; the reference reads F32 and BF16.");
        }
    }

    /// <summary>Reads one tensor's stored bytes unconverted (for example a <c>U8</c> embedded file such as a tokenizer's JSON).</summary>
    public byte[] ReadBytes(string key)
    {
        if (!_entries.TryGetValue(key, out Entry e)) throw new KeyNotFoundException($"No tensor '{key}' in this file.");
        byte[] raw = new byte[e.End - e.Begin];
        ReadAt(_dataStart + e.Begin, raw);
        return raw;
    }

    /// <summary>Reads <paramref name="rowCount"/> rows of a 2-D F32 or BF16 tensor starting at <paramref name="firstRow"/>, as F32 with
    /// the row width of the tensor. Positional reads only, so a table far larger than RAM can be gathered row by row.</summary>
    public float[] ReadRowsF32(string key, long firstRow, int rowCount, out int width)
    {
        if (!_entries.TryGetValue(key, out Entry e)) throw new KeyNotFoundException($"No tensor '{key}' in this file.");
        if (e.Shape.Length != 2) throw new InvalidDataException($"Tensor '{key}' is not 2-D.");
        width = e.Shape[1];
        int elem = e.Dtype switch { "F32" => 4, "BF16" => 2, _ => throw new InvalidDataException($"Tensor '{key}' has dtype {e.Dtype}; rows are read as F32 or BF16.") };
        long rowBytes = (long)width * elem;
        if (firstRow < 0 || firstRow + rowCount > e.Shape[0]) throw new ArgumentOutOfRangeException(nameof(firstRow), $"Rows {firstRow}+{rowCount} are outside '{key}' ({e.Shape[0]} rows).");
        byte[] raw = new byte[rowBytes * rowCount];
        ReadAt(_dataStart + e.Begin + firstRow * rowBytes, raw);
        float[] f = new float[(long)width * rowCount];
        if (e.Dtype == "F32")
        {
            Buffer.BlockCopy(raw, 0, f, 0, raw.Length);
        }
        else
        {
            for (int i = 0; i < f.Length; i++)
            {
                uint bits = (uint)BinaryPrimitives.ReadUInt16LittleEndian(raw.AsSpan(i * 2, 2)) << 16;
                f[i] = BitConverter.Int32BitsToSingle((int)bits);
            }
        }
        return f;
    }

    /// <summary>The safetensors dtype string of a tensor (<c>F32</c>, <c>BF16</c>, <c>F8_E4M3</c>, <c>U8</c>, ...).</summary>
    public string DtypeOf(string key) =>
        _entries.TryGetValue(key, out Entry e) ? e.Dtype : throw new KeyNotFoundException($"No tensor '{key}' in this file.");

    /// <summary>Reads one tensor's raw bytes in its stored layout, for the quantized formats the codecs decode (F8_E4M3, U8).</summary>
    public byte[] ReadRawBytes(string key, out int[] shape)
    {
        if (!_entries.TryGetValue(key, out Entry e)) throw new KeyNotFoundException($"No tensor '{key}' in this file.");
        shape = e.Shape;
        byte[] raw = new byte[e.End - e.Begin];
        ReadAt(_dataStart + e.Begin, raw);
        return raw;
    }

    /// <summary>Reads an I64 tensor (the n-gram hash buffers are stored this way).</summary>
    public long[] ReadI64(string key)
    {
        if (!_entries.TryGetValue(key, out Entry e)) throw new KeyNotFoundException($"No tensor '{key}' in this file.");
        if (e.Dtype != "I64") throw new InvalidDataException($"Tensor '{key}' has dtype {e.Dtype}; expected I64.");
        long bytes = e.End - e.Begin;
        byte[] raw = new byte[bytes];
        ReadAt(_dataStart + e.Begin, raw);
        long[] v = new long[bytes / 8];
        for (int i = 0; i < v.Length; i++) v[i] = BinaryPrimitives.ReadInt64LittleEndian(raw.AsSpan(i * 8, 8));
        return v;
    }

    /// <summary>Shape of a tensor in this file.</summary>
    public int[] ShapeOf(string key) =>
        _entries.TryGetValue(key, out Entry e) ? e.Shape : throw new KeyNotFoundException($"No tensor '{key}' in this file.");

    /// <summary>Every read is positioned on the file handle (no shared seek), so the two stages of a pipelined prefill may read at once.</summary>
    public bool ConcurrentReads => true;

    private void ReadAt(long offset, byte[] buffer) => ReadAt(_handle, offset, buffer);

    /// <summary>Fills <paramref name="buffer"/> from <paramref name="offset"/> with positioned reads on <paramref name="handle"/>, looping over
    /// short reads; the handle has no shared position, so any number of threads may read at once.</summary>
    private static void ReadAt(SafeFileHandle handle, long offset, byte[] buffer)
    {
        int done = 0;
        while (done < buffer.Length)
        {
            int read = RandomAccess.Read(handle, buffer.AsSpan(done), offset + done);
            if (read == 0) throw new EndOfStreamException($"The file ends before byte {offset + buffer.Length}.");
            done += read;
        }
    }

    public void Dispose() => _handle.Dispose();
}
