using System.Buffers.Binary;
using System.Text;

namespace HartsyInference.ModelAssets.Tflite;

/// <summary>Bounds-checked reads of a little-endian FlatBuffers image at a fixed base address; every position is
/// absolute from the image start.</summary>
internal readonly unsafe struct FlatBufferView
{
    private readonly byte* _base;

    public FlatBufferView(byte* basePointer, long length)
    {
        if (basePointer == null && length != 0)
        {
            throw new ArgumentNullException(nameof(basePointer));
        }
        ArgumentOutOfRangeException.ThrowIfNegative(length);
        _base = basePointer;
        Length = length;
    }

    /// <summary>Image length in bytes.</summary>
    public long Length { get; }

    /// <summary>Returns a borrowed view of <paramref name="count"/> bytes at <paramref name="position"/>.</summary>
    public ReadOnlySpan<byte> Slice(long position, long count)
    {
        CheckRange(position, count);
        if (count > int.MaxValue)
        {
            throw new InvalidDataException($"A {count}-byte FlatBuffers region is larger than one span can address.");
        }
        return new ReadOnlySpan<byte>(_base + position, (int)count);
    }

    /// <summary>Returns the address of <paramref name="position"/> after checking that <paramref name="count"/> bytes
    /// fit there.</summary>
    public byte* Pointer(long position, long count)
    {
        CheckRange(position, count);
        return _base + position;
    }

    public byte ReadByte(long position) => Slice(position, 1)[0];

    public ushort ReadUInt16(long position) => BinaryPrimitives.ReadUInt16LittleEndian(Slice(position, 2));

    public int ReadInt32(long position) => BinaryPrimitives.ReadInt32LittleEndian(Slice(position, 4));

    public uint ReadUInt32(long position) => BinaryPrimitives.ReadUInt32LittleEndian(Slice(position, 4));

    public long ReadInt64(long position) => BinaryPrimitives.ReadInt64LittleEndian(Slice(position, 8));

    public ulong ReadUInt64(long position) => BinaryPrimitives.ReadUInt64LittleEndian(Slice(position, 8));

    public float ReadSingle(long position) => BinaryPrimitives.ReadSingleLittleEndian(Slice(position, 4));

    /// <summary>Follows the unsigned offset stored at <paramref name="position"/>.</summary>
    public long Follow(long position)
    {
        long target = position + ReadUInt32(position);
        CheckRange(target, 0);
        return target;
    }

    /// <summary>Absolute position of a table field, or -1 when the field is absent from the table's vtable.</summary>
    public long FieldPosition(long table, int field)
    {
        long vtable = table - ReadInt32(table);
        CheckRange(vtable, 4);
        int vtableSize = ReadUInt16(vtable);
        int slot = 4 + (2 * field);
        if (slot + 2 > vtableSize)
        {
            return -1;
        }
        int offset = ReadUInt16(vtable + slot);
        return offset == 0 ? -1 : table + offset;
    }

    public byte ReadByteField(long table, int field, byte defaultValue)
    {
        long position = FieldPosition(table, field);
        return position < 0 ? defaultValue : ReadByte(position);
    }

    public bool ReadBoolField(long table, int field, bool defaultValue)
    {
        long position = FieldPosition(table, field);
        return position < 0 ? defaultValue : ReadByte(position) != 0;
    }

    public int ReadInt32Field(long table, int field, int defaultValue)
    {
        long position = FieldPosition(table, field);
        return position < 0 ? defaultValue : ReadInt32(position);
    }

    public uint ReadUInt32Field(long table, int field, uint defaultValue)
    {
        long position = FieldPosition(table, field);
        return position < 0 ? defaultValue : ReadUInt32(position);
    }

    public ulong ReadUInt64Field(long table, int field, ulong defaultValue)
    {
        long position = FieldPosition(table, field);
        return position < 0 ? defaultValue : ReadUInt64(position);
    }

    public float ReadSingleField(long table, int field, float defaultValue)
    {
        long position = FieldPosition(table, field);
        return position < 0 ? defaultValue : ReadSingle(position);
    }

    /// <summary>Position of a child table, or -1 when the field is absent.</summary>
    public long ReadTableField(long table, int field)
    {
        long position = FieldPosition(table, field);
        return position < 0 ? -1 : Follow(position);
    }

    /// <summary>First element position and element count of a vector field; count 0 when the field is absent.</summary>
    public (long Start, int Count) ReadVectorField(long table, int field, int elementSize)
    {
        long position = FieldPosition(table, field);
        if (position < 0)
        {
            return (0, 0);
        }
        long vector = Follow(position);
        uint count = ReadUInt32(vector);
        if (count > int.MaxValue)
        {
            throw new InvalidDataException($"FlatBuffers vector at {vector} claims {count} elements.");
        }
        CheckRange(vector + 4, (long)count * elementSize);
        return (vector + 4, (int)count);
    }

    public string? ReadStringField(long table, int field)
    {
        if (FieldPosition(table, field) < 0)
        {
            return null;
        }
        (long start, int count) = ReadVectorField(table, field, 1);
        return Encoding.UTF8.GetString(Slice(start, count));
    }

    public int[] ReadInt32VectorField(long table, int field)
    {
        (long start, int count) = ReadVectorField(table, field, 4);
        int[] values = new int[count];
        for (int i = 0; i < count; i++)
        {
            values[i] = ReadInt32(start + (4L * i));
        }
        return values;
    }

    public float[] ReadSingleVectorField(long table, int field)
    {
        (long start, int count) = ReadVectorField(table, field, 4);
        float[] values = new float[count];
        for (int i = 0; i < count; i++)
        {
            values[i] = ReadSingle(start + (4L * i));
        }
        return values;
    }

    public long[] ReadInt64VectorField(long table, int field)
    {
        (long start, int count) = ReadVectorField(table, field, 8);
        long[] values = new long[count];
        for (int i = 0; i < count; i++)
        {
            values[i] = ReadInt64(start + (8L * i));
        }
        return values;
    }

    /// <summary>Positions of the tables in a vector-of-tables field.</summary>
    public long[] ReadTableVectorField(long table, int field)
    {
        (long start, int count) = ReadVectorField(table, field, 4);
        long[] tables = new long[count];
        for (int i = 0; i < count; i++)
        {
            tables[i] = Follow(start + (4L * i));
        }
        return tables;
    }

    private void CheckRange(long position, long count)
    {
        if (position < 0 || count < 0 || position > Length - count)
        {
            throw new InvalidDataException(
                $"FlatBuffers read of {count} bytes at {position} is outside the {Length}-byte image; the file is "
                + "truncated or corrupt.");
        }
    }
}
