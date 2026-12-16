namespace HartsyInference.ModelAssets.Tests.Tflite;

/// <summary>Builds a small TFLite flatbuffer by hand: three subgraphs (main plus a WHILE condition and body), an inline
/// constant, a constant stored past the flatbuffer through the large-model offset fields, an operator code above 127
/// that only the int32 field can hold, a quantized tensor, a scalar, a signature and metadata.</summary>
internal static class TinyTfliteModel
{
    public const int WhileOptionsUnionType = 93;
    public static readonly float[] InlineValues = [1f, -2f, 3.5f, 4f];
    public static readonly float[] OffsetValues = [10f, 20f, 30f, 40f, 50f, 60f];

    /// <summary>Returns the file bytes; the offset buffer's data follows the flatbuffer at a 16-byte boundary.
    /// <paramref name="transposedConstant"/> stores the inline constant as <c>[4, 1]</c> instead of <c>[1, 4]</c>, the
    /// same bytes in another layout.</summary>
    public static byte[] Build(bool transposedConstant = false)
    {
        byte[] probe = TinyFlatBufferWriter.Write(Root(0, transposedConstant), "TFL3");
        int dataOffset = (probe.Length + 15) / 16 * 16;
        byte[] flatBuffer = TinyFlatBufferWriter.Write(Root((ulong)dataOffset, transposedConstant), "TFL3");
        if (flatBuffer.Length != probe.Length)
        {
            throw new InvalidOperationException("The offset value changed the flatbuffer layout.");
        }
        byte[] offsetData = MemoryMarshal.AsBytes(OffsetValues.AsSpan()).ToArray();
        byte[] file = new byte[dataOffset + offsetData.Length];
        flatBuffer.CopyTo(file, 0);
        offsetData.CopyTo(file, dataOffset);
        return file;
    }

    private static FbTable Root(ulong dataOffset, bool transposedConstant)
    {
        FbTable[] codes =
        [
            new((0, FbScalar.U8(0)), (3, FbScalar.I32(0))),
            new((0, FbScalar.U8(127)), (2, FbScalar.I32(2)), (3, FbScalar.I32(150))),
            new((0, FbScalar.U8(119)), (3, FbScalar.I32(119)))
        ];
        FbTable[] buffers =
        [
            new(),
            new((0, FbVector.Data(MemoryMarshal.AsBytes(InlineValues.AsSpan()).ToArray()))),
            new((1, FbScalar.U64(dataOffset)), (2, FbScalar.U64((ulong)(OffsetValues.Length * sizeof(float))))),
            new()
        ];
        FbTable whileOptions = new((0, FbScalar.I32(1)), (1, FbScalar.I32(2)));
        FbTable quantization = new((2, FbVector.Floats(0.5f)), (3, FbVector.Longs(3)), (6, FbScalar.I32(0)));
        FbTable main = new(
            (0, new FbTables(
                Tensor("x", 0, [1, 4], 3),
                Tensor("w", 0, transposedConstant ? [4, 1] : [1, 4], 1),
                Tensor("big", 0, [2, 3], 2),
                Tensor("y", 0, [1, 4], 0),
                new FbTable((1, FbScalar.U8(2)), (2, FbScalar.U32(0)), (3, new FbString("count")),
                    (8, FbScalar.Bool(true))),
                new FbTable((0, FbVector.Ints(1, 4)), (1, FbScalar.U8(9)), (2, FbScalar.U32(0)),
                    (3, new FbString("q")), (4, quantization)),
                Tensor("wrong_shape", 0, [2, 3], 1))),
            (1, FbVector.Ints(0)),
            (2, FbVector.Ints(3)),
            (3, new FbTables(
                new FbTable((0, FbScalar.U32(0)), (1, FbVector.Ints(0, 1, -1)), (2, FbVector.Ints(3))),
                new FbTable((0, FbScalar.U32(1)), (1, FbVector.Ints(3)), (2, FbVector.Ints(3))),
                new FbTable((0, FbScalar.U32(2)), (1, FbVector.Ints(3)), (2, FbVector.Ints(3)),
                    (3, FbScalar.U8(WhileOptionsUnionType)), (4, whileOptions)))),
            (4, new FbString("main")));
        FbTable cond = new((0, new FbTables(Tensor("c", 6, [], 0))), (1, FbVector.Ints(0)), (2, FbVector.Ints(0)),
            (4, new FbString("cond")));
        FbTable body = new((0, new FbTables(Tensor("b", 0, [1, 4], 0))), (1, FbVector.Ints(0)), (2, FbVector.Ints(0)),
            (4, new FbString("body")));
        FbTable signature = new(
            (0, new FbTables(new FbTable((0, new FbString("x")), (1, FbScalar.U32(0))))),
            (1, new FbTables(new FbTable((0, new FbString("y")), (1, FbScalar.U32(3))))),
            (2, new FbString("serving_default")),
            (4, FbScalar.U32(0)));
        return new FbTable(
            (0, FbScalar.U32(3)),
            (1, new FbTables(codes)),
            (2, new FbTables(main, cond, body)),
            (3, new FbString("tiny")),
            (4, new FbTables(buffers)),
            (6, new FbTables(new FbTable((0, new FbString("min_runtime_version")), (1, FbScalar.U32(3))))),
            (7, new FbTables(signature)));
    }

    private static FbTable Tensor(string name, byte type, int[] shape, uint buffer) =>
        new((0, FbVector.Ints(shape)), (1, FbScalar.U8(type)), (2, FbScalar.U32(buffer)), (3, new FbString(name)));
}
