using System.Buffers.Binary;
using System.Text.Json;

namespace HartsyInference.Engine.Tests.Dexter;

/// <summary>Reads the safetensors file <c>tools/parity/dump_dexter_trunk_reference.py</c> writes: float32, int64 and uint8 tensors by name, and the
/// metadata strings of its header. The file is the reference's own output, so nothing here is checked beyond what a reader needs.</summary>
internal sealed class DexterReferenceFile
{
    private readonly byte[] _bytes;
    private readonly long _dataStart;
    private readonly JsonElement _header;

    internal DexterReferenceFile(string path)
    {
        _bytes = File.ReadAllBytes(path);
        long headerLength = (long)BinaryPrimitives.ReadUInt64LittleEndian(_bytes);
        _header = JsonDocument.Parse(_bytes.AsMemory(8, (int)headerLength)).RootElement.Clone();
        _dataStart = 8 + headerLength;
    }

    /// <summary>The metadata string <paramref name="key"/>.</summary>
    internal string Meta(string key) => _header.GetProperty("__metadata__").GetProperty(key).GetString()!;

    /// <summary>The shape of tensor <paramref name="name"/>.</summary>
    internal long[] Shape(string name) => _header.GetProperty(name).GetProperty("shape").EnumerateArray().Select(e => e.GetInt64()).ToArray();

    /// <summary>The float32 values of tensor <paramref name="name"/>.</summary>
    internal float[] Floats(string name)
    {
        (long start, long length) = Locate(name, "F32");
        float[] values = new float[length / 4];
        System.Buffer.BlockCopy(_bytes, (int)start, values, 0, (int)length);
        return values;
    }

    /// <summary>The bytes of the uint8 tensor <paramref name="name"/>.</summary>
    internal byte[] Bytes(string name)
    {
        (long start, long length) = Locate(name, "U8");
        return _bytes.AsSpan((int)start, (int)length).ToArray();
    }

    /// <summary>The int64 values of tensor <paramref name="name"/>, narrowed to int.</summary>
    internal int[] Ints(string name)
    {
        (long start, long length) = Locate(name, "I64");
        int[] values = new int[length / 8];
        for (int i = 0; i < values.Length; i++)
        {
            values[i] = checked((int)BinaryPrimitives.ReadInt64LittleEndian(_bytes.AsSpan((int)start + (i * 8), 8)));
        }
        return values;
    }

    private (long Start, long Length) Locate(string name, string dtype)
    {
        JsonElement entry = _header.GetProperty(name);
        if (entry.GetProperty("dtype").GetString() != dtype)
        {
            throw new InvalidDataException($"{name} is {entry.GetProperty("dtype").GetString()}, not {dtype}.");
        }
        long start = entry.GetProperty("data_offsets")[0].GetInt64(), end = entry.GetProperty("data_offsets")[1].GetInt64();
        return (_dataStart + start, end - start);
    }
}
