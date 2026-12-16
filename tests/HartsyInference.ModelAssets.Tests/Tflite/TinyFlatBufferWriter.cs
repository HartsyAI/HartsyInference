using System.Buffers.Binary;
using System.Text;

namespace HartsyInference.ModelAssets.Tests.Tflite;

/// <summary>A FlatBuffers value for <see cref="TinyFlatBufferWriter"/>.</summary>
internal abstract record FbValue;

/// <summary>An inline scalar field, stored as its little-endian bytes.</summary>
internal sealed record FbScalar(byte[] Bytes) : FbValue
{
    public static FbScalar U8(byte value) => new([value]);

    public static FbScalar I32(int value) => new(Le(b => BinaryPrimitives.WriteInt32LittleEndian(b, value), 4));

    public static FbScalar U32(uint value) => new(Le(b => BinaryPrimitives.WriteUInt32LittleEndian(b, value), 4));

    public static FbScalar U64(ulong value) => new(Le(b => BinaryPrimitives.WriteUInt64LittleEndian(b, value), 8));

    public static FbScalar Bool(bool value) => new([value ? (byte)1 : (byte)0]);

    private static byte[] Le(Action<byte[]> write, int size)
    {
        byte[] bytes = new byte[size];
        write(bytes);
        return bytes;
    }
}

/// <summary>A string field.</summary>
internal sealed record FbString(string Text) : FbValue;

/// <summary>A vector of scalars, stored as raw little-endian element bytes.</summary>
internal sealed record FbVector(byte[] Bytes, int ElementSize, int Alignment) : FbValue
{
    public static FbVector Ints(params int[] values) => new(MemoryMarshal.AsBytes(values.AsSpan()).ToArray(), 4, 4);

    public static FbVector Floats(params float[] values) =>
        new(MemoryMarshal.AsBytes(values.AsSpan()).ToArray(), 4, 4);

    public static FbVector Longs(params long[] values) => new(MemoryMarshal.AsBytes(values.AsSpan()).ToArray(), 8, 8);

    public static FbVector Data(byte[] bytes) => new(bytes, 1, 16);
}

/// <summary>A vector of tables.</summary>
internal sealed record FbTables(params FbTable[] Tables) : FbValue;

/// <summary>A vector of <paramref name="Count"/> offsets that all point at one table, as a hostile file may.</summary>
internal sealed record FbSharedTables(FbTable Table, int Count) : FbValue;

/// <summary>A table: field id to value.</summary>
internal sealed record FbTable(params (int Field, FbValue Value)[] Fields) : FbValue;

/// <summary>Writes a FlatBuffers image byte by byte, parents before children, so every offset points forward as the
/// format requires. Only the subset the TFLite reader tests need.</summary>
internal sealed class TinyFlatBufferWriter
{
    private readonly List<byte> _bytes = [];
    private byte _padding;

    /// <summary>Serializes <paramref name="root"/> with a four-character file identifier; alignment padding is
    /// filled with <paramref name="padding"/>, which a reader must never interpret.</summary>
    public static byte[] Write(FbTable root, string identifier, byte padding = 0)
    {
        TinyFlatBufferWriter writer = new() { _padding = padding };
        writer._bytes.AddRange(new byte[4]);
        writer._bytes.AddRange(Encoding.ASCII.GetBytes(identifier));
        int rootPosition = writer.WriteTable(root);
        writer.PatchUOffset(0, rootPosition);
        return [.. writer._bytes];
    }

    private int WriteTable(FbTable table)
    {
        int maxField = table.Fields.Length == 0 ? -1 : table.Fields.Max(f => f.Field);
        int vtableSize = 4 + (2 * (maxField + 1));
        (int Field, FbValue Value, int Size)[] fields = table.Fields
            .Select(f => (f.Field, f.Value, f.Value is FbScalar s ? s.Bytes.Length : 4))
            .OrderByDescending(f => f.Item3)
            .ToArray();
        int[] inlineOffsets = new int[fields.Length];
        int tableSize = 4;
        for (int i = 0; i < fields.Length; i++)
        {
            tableSize = Align(tableSize, fields[i].Size);
            inlineOffsets[i] = tableSize;
            tableSize += fields[i].Size;
        }
        Pad(2);
        int vtablePosition = _bytes.Count;
        ushort[] vtable = new ushort[vtableSize / 2];
        vtable[0] = (ushort)vtableSize;
        vtable[1] = (ushort)tableSize;
        for (int i = 0; i < fields.Length; i++)
        {
            vtable[2 + fields[i].Field] = (ushort)inlineOffsets[i];
        }
        foreach (ushort entry in vtable)
        {
            AppendU16(entry);
        }
        Pad(8);
        int tablePosition = _bytes.Count;
        _bytes.AddRange(new byte[tableSize]);
        WriteI32(tablePosition, tablePosition - vtablePosition);
        for (int i = 0; i < fields.Length; i++)
        {
            if (fields[i].Value is FbScalar scalar)
            {
                for (int b = 0; b < scalar.Bytes.Length; b++)
                {
                    _bytes[tablePosition + inlineOffsets[i] + b] = scalar.Bytes[b];
                }
            }
        }
        for (int i = 0; i < fields.Length; i++)
        {
            if (fields[i].Value is not FbScalar)
            {
                int child = WriteChild(fields[i].Value);
                PatchUOffset(tablePosition + inlineOffsets[i], child);
            }
        }
        return tablePosition;
    }

    private int WriteChild(FbValue value)
    {
        switch (value)
        {
            case FbTable table:
                return WriteTable(table);
            case FbString text:
            {
                byte[] utf8 = Encoding.UTF8.GetBytes(text.Text);
                int position = WriteVectorHeader(utf8.Length, 4);
                _bytes.AddRange(utf8);
                _bytes.Add(0);
                return position;
            }
            case FbVector vector:
            {
                int position = WriteVectorHeader(vector.Bytes.Length / vector.ElementSize, vector.Alignment);
                _bytes.AddRange(vector.Bytes);
                return position;
            }
            case FbTables tables:
            {
                int position = WriteVectorHeader(tables.Tables.Length, 4);
                int slots = _bytes.Count;
                _bytes.AddRange(new byte[4 * tables.Tables.Length]);
                for (int i = 0; i < tables.Tables.Length; i++)
                {
                    PatchUOffset(slots + (4 * i), WriteTable(tables.Tables[i]));
                }
                return position;
            }
            case FbSharedTables shared:
            {
                int position = WriteVectorHeader(shared.Count, 4);
                int slots = _bytes.Count;
                _bytes.AddRange(new byte[4 * shared.Count]);
                int target = WriteTable(shared.Table);
                for (int i = 0; i < shared.Count; i++)
                {
                    PatchUOffset(slots + (4 * i), target);
                }
                return position;
            }
            default:
                throw new ArgumentException($"Unsupported value {value}.", nameof(value));
        }
    }

    private int WriteVectorHeader(int count, int elementAlignment)
    {
        while ((_bytes.Count + 4) % Math.Max(elementAlignment, 4) != 0)
        {
            _bytes.Add(_padding);
        }
        int position = _bytes.Count;
        _bytes.AddRange(new byte[4]);
        WriteI32(position, count);
        return position;
    }

    private void PatchUOffset(int at, int target) => WriteI32(at, target - at);

    private void WriteI32(int at, int value)
    {
        Span<byte> bytes = stackalloc byte[4];
        BinaryPrimitives.WriteInt32LittleEndian(bytes, value);
        for (int i = 0; i < 4; i++)
        {
            _bytes[at + i] = bytes[i];
        }
    }

    private void AppendU16(ushort value)
    {
        _bytes.Add((byte)value);
        _bytes.Add((byte)(value >> 8));
    }

    private void Pad(int alignment)
    {
        while (_bytes.Count % alignment != 0)
        {
            _bytes.Add(_padding);
        }
    }

    private static int Align(int value, int alignment) => (value + alignment - 1) / alignment * alignment;
}
