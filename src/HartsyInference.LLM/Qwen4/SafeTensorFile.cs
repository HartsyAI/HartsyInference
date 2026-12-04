using System.Buffers.Binary;
using System.Text.Json;

namespace HartsyInference.LLM.Qwen4;

/// <summary>Reads tensors out of one safetensors file by positional reads (no whole-file load, no mapping), converting
/// BF16 and F32 to F32. Used by the phase 1 reference; the engine's loaders stay the production route.</summary>
public sealed class SafeTensorFile : IDisposable
{
    private readonly FileStream _stream;
    private readonly long _dataStart;
    private readonly Dictionary<string, Entry> _entries;

    private readonly record struct Entry(string Dtype, int[] Shape, long Begin, long End);

    private SafeTensorFile(FileStream stream, long dataStart, Dictionary<string, Entry> entries)
    {
        _stream = stream;
        _dataStart = dataStart;
        _entries = entries;
    }

    public IEnumerable<string> Keys => _entries.Keys;

    public static SafeTensorFile Open(string path)
    {
        FileStream fs = new(path, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 16, FileOptions.RandomAccess);
        try
        {
            Span<byte> lenBytes = stackalloc byte[8];
            fs.ReadExactly(lenBytes);
            long headerLen = BinaryPrimitives.ReadInt64LittleEndian(lenBytes);
            if (headerLen <= 0 || headerLen > 100_000_000) throw new InvalidDataException($"'{path}' has a bad header length.");
            byte[] header = new byte[headerLen];
            fs.ReadExactly(header);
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
            return new SafeTensorFile(fs, 8 + headerLen, entries);
        }
        catch
        {
            fs.Dispose();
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
        _stream.Seek(_dataStart + e.Begin, SeekOrigin.Begin);
        _stream.ReadExactly(raw);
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

    public void Dispose() => _stream.Dispose();
}
