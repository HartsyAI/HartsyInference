using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Text;

namespace HartsyInference.ModelAssets.Tflite;

/// <summary>Bounds-checked reads of a little-endian FlatBuffers image at a fixed base address; every position is
/// absolute from the image start. Every vector and string the view materializes is charged to a budget: FlatBuffers
/// lets many offsets share one large vector, so without it a small hostile file could ask for memory quadratic in
/// its size.</summary>
internal readonly unsafe struct FlatBufferView
{
    /// <summary>The longest string the view reads; names and descriptions are far shorter.</summary>
    public const int MaxStringBytes = 1 << 20;

    // Materialized bytes allowed per image byte, on top of a fixed allowance for tiny files.
    private const long BudgetPerImageByte = 4;
    private const long BudgetFloor = 16L << 20;

    private readonly byte* _base;
    private readonly ReadBudget _budget;

    public FlatBufferView(byte* basePointer, long length)
    {
        if (basePointer == null && length != 0)
        {
            throw new ArgumentNullException(nameof(basePointer));
        }
        ArgumentOutOfRangeException.ThrowIfNegative(length);
        _base = basePointer;
        Length = length;
        _budget = new ReadBudget(BudgetFloor + (BudgetPerImageByte * length));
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
        if (count > MaxStringBytes)
        {
            throw new InvalidDataException($"FlatBuffers string at {start} is {count} bytes, over the "
                + $"{MaxStringBytes}-byte limit.");
        }
        Charge(count * 2L);
        return Encoding.UTF8.GetString(Slice(start, count));
    }

    /// <summary>Reads an <c>[int]</c> field of at most <paramref name="maxCount"/> elements.</summary>
    public int[] ReadInt32VectorField(long table, int field, int maxCount = int.MaxValue)
    {
        (long start, int count) = ReadVectorField(table, field, 4);
        if (count > maxCount)
        {
            throw new InvalidDataException($"FlatBuffers vector at {start} has {count} elements; at most {maxCount} "
                + "are allowed there.");
        }
        Charge(count * 4L);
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
        Charge(count * 4L);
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
        Charge(count * 8L);
        long[] values = new long[count];
        for (int i = 0; i < count; i++)
        {
            values[i] = ReadInt64(start + (8L * i));
        }
        return values;
    }

    /// <summary>The most fields a table may declare for <see cref="HashRawFields"/>; TFLite option tables have far
    /// fewer.</summary>
    public const int MaxRawFields = 64;

    /// <summary>Appends each field present in the table to <paramref name="hash"/> as one id byte and its stored
    /// bytes. A field's width is not in the vtable, so it runs to the next field's start or the table's inline end, at
    /// most eight bytes; padding between fields is included, which writers zero. Cost is linear in the field count,
    /// which is capped at <see cref="MaxRawFields"/>.</summary>
    /// <exception cref="InvalidDataException">The table declares more than <see cref="MaxRawFields"/> fields.
    /// </exception>
    public void HashRawFields(long table, IncrementalHash hash)
    {
        long vtable = table - ReadInt32(table);
        CheckRange(vtable, 4);
        int vtableSize = ReadUInt16(vtable);
        int inlineSize = ReadUInt16(vtable + 2);
        CheckRange(vtable, vtableSize);
        CheckRange(table, inlineSize);
        int declared = Math.Max(0, (vtableSize - 4) / 2);
        if (declared > MaxRawFields)
        {
            throw new InvalidDataException($"FlatBuffers table at {table} declares {declared} fields; at most "
                + $"{MaxRawFields} are hashed.");
        }
        Span<int> offsets = stackalloc int[MaxRawFields];
        Span<int> fields = stackalloc int[MaxRawFields];
        int present = 0;
        for (int field = 0; field < declared; field++)
        {
            int offset = ReadUInt16(vtable + 4 + (2 * field));
            if (offset != 0)
            {
                offsets[present] = offset;
                fields[present] = field;
                present++;
            }
        }
        offsets[..present].Sort(fields[..present]);
        Span<byte> id = stackalloc byte[1];
        for (int k = 0; k < present; k++)
        {
            int end = k + 1 < present ? Math.Min(offsets[k + 1], inlineSize) : inlineSize;
            int width = Math.Clamp(end - offsets[k], 0, 8);
            id[0] = (byte)fields[k];
            hash.AppendData(id);
            hash.AppendData(Slice(table + offsets[k], width));
        }
    }

    /// <summary>Positions of the tables in a vector-of-tables field.</summary>
    public long[] ReadTableVectorField(long table, int field)
    {
        (long start, int count) = ReadVectorField(table, field, 4);
        // Each entry becomes a parsed object, so charge an object's worth, not the offset's eight bytes.
        Charge(count * 64L);
        long[] tables = new long[count];
        for (int i = 0; i < count; i++)
        {
            tables[i] = Follow(start + (4L * i));
        }
        return tables;
    }

    /// <summary>Ends budgeting once the file is parsed.</summary>
    public void SealBudget() => _budget.Seal();

    private void Charge(long bytes)
    {
        if (!_budget.TryTake(bytes))
        {
            throw new InvalidDataException($"Reading the FlatBuffers image would materialize more than "
                + $"{_budget.Limit} bytes for a {Length}-byte file; offsets are shared to inflate it.");
        }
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
