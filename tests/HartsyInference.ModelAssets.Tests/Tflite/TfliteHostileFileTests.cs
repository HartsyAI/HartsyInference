using System.Buffers.Binary;
using System.Globalization;
using System.Text;
using HartsyInference.ModelAssets.Tflite;
using Xunit;

namespace HartsyInference.ModelAssets.Tests.Tflite;

/// <summary>Malformed and hostile files: each must be refused with <see cref="InvalidDataException"/> (or
/// <see cref="NotSupportedException"/> for external buffers), never read out of bounds, overflow or allocate without
/// limit.</summary>
public sealed class TfliteHostileFileTests
{
    private const string Marker = "MARKERDESC";
    private static readonly float[] Values = [1f, 2f, 3f, 4f];

    [Fact]
    public void Minimal_ParsesAsTheBaseOfEveryCase()
    {
        using TfliteModel model = TfliteModel.Parse(Minimal());

        Assert.Equal(Marker, model.Description);
        Assert.Equal(Values, model.GetConstant<float>(model.Subgraphs[0].Tensors[1]).ToArray());
    }

    [Fact]
    public void EmptyAndTinyFiles_AreRefused()
    {
        Assert.Throws<InvalidDataException>(() => TfliteModel.Parse([]));
        Assert.Throws<InvalidDataException>(() => TfliteModel.Parse([1, 2, 3]));
        string path = Path.Combine(Path.GetTempPath(), $"tflite-empty-{Guid.NewGuid():N}.tflite");
        File.WriteAllBytes(path, []);
        try
        {
            Assert.Throws<InvalidDataException>(() => TfliteModel.Open(path));
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void RootOffsetOutsideTheFile_IsRefused()
    {
        byte[] file = Minimal();
        BinaryPrimitives.WriteUInt32LittleEndian(file, 0xFFFFFF00);

        Assert.Throws<InvalidDataException>(() => TfliteModel.Parse(file));
    }

    [Fact]
    public void VtableOutsideTheFile_IsRefused()
    {
        byte[] file = Minimal();
        int root = BinaryPrimitives.ReadInt32LittleEndian(file);
        BinaryPrimitives.WriteInt32LittleEndian(file.AsSpan(root), int.MinValue + 5);

        Assert.Throws<InvalidDataException>(() => TfliteModel.Parse(file));
    }

    [Theory]
    [InlineData(0x7FFFFFF0u)]
    [InlineData(0xFFFFFFFFu)]
    public void HugeVectorCount_IsRefused(uint count)
    {
        byte[] file = Minimal();
        BinaryPrimitives.WriteUInt32LittleEndian(file.AsSpan(MarkerLengthPosition(file)), count);

        Assert.Throws<InvalidDataException>(() => TfliteModel.Parse(file));
    }

    [Fact]
    public void StringPastTheEnd_IsRefused()
    {
        byte[] file = Minimal();
        int length = MarkerLengthPosition(file);
        BinaryPrimitives.WriteUInt32LittleEndian(file.AsSpan(length), (uint)(file.Length - length - 4 + 1));

        Assert.Throws<InvalidDataException>(() => TfliteModel.Parse(file));
    }

    [Theory]
    [InlineData(0x10000ul, 4ul)]
    [InlineData(64ul, 0xFFFFFFFFFFFFFF00ul)]
    [InlineData(0xFFFFFFFFFFFFFFF0ul, 16ul)]
    public void BufferOffsetOrSizePastTheFile_IsRefused(ulong offset, ulong size)
    {
        FbTable buffer = new((1, FbScalar.U64(offset)), (2, FbScalar.U64(size)));

        Assert.Throws<InvalidDataException>(() => TfliteModel.Parse(Minimal(constantBuffer: buffer)));
    }

    [Theory]
    [InlineData("opcode")]
    [InlineData("tensor buffer")]
    [InlineData("operator input")]
    [InlineData("operator input below -1")]
    [InlineData("operator output")]
    [InlineData("operator intermediate")]
    [InlineData("subgraph input")]
    [InlineData("subgraph output")]
    [InlineData("signature subgraph")]
    [InlineData("signature tensor")]
    [InlineData("metadata buffer")]
    public void IndexOutOfRange_IsRefused(string which)
    {
        byte[] file = which switch
        {
            "opcode" => Minimal(op: Op(opcode: 5)),
            "tensor buffer" => Minimal(constantTensor: Tensor("w", [1, 4], 9)),
            "operator input" => Minimal(op: Op(inputs: [0, 7])),
            "operator input below -1" => Minimal(op: Op(inputs: [0, -2])),
            "operator output" => Minimal(op: Op(outputs: [2])),
            "operator intermediate" => Minimal(op: Op(intermediates: [2])),
            "subgraph input" => Minimal(subgraphInputs: [4]),
            "subgraph output" => Minimal(subgraphOutputs: [-1]),
            "signature subgraph" => Minimal(signature: Signature(subgraph: 3, tensor: 0)),
            "signature tensor" => Minimal(signature: Signature(subgraph: 0, tensor: 9)),
            "metadata buffer" => Minimal(metadataBuffer: 9),
            _ => throw new ArgumentOutOfRangeException(nameof(which)),
        };

        Assert.Throws<InvalidDataException>(() => TfliteModel.Parse(file));
    }

    [Fact]
    public void WhileSubgraphOutOfRange_IsRefusedByTheCheckedAccessor()
    {
        FbTable options = new((0, FbScalar.I32(1)), (1, FbScalar.I32(9)));
        FbTable op = new((0, FbScalar.U32(1)), (1, FbVector.Ints(0)), (2, FbVector.Ints(0)),
            (3, FbScalar.U8(TfliteModel.WhileOptionsType)), (4, options));
        using TfliteModel model = TfliteModel.Parse(Minimal(op: op, codes: [Code(0), Code(119)]));
        TfliteOperator loop = model.Subgraphs[0].Operators[0];

        Assert.Throws<InvalidDataException>(() => model.GetWhileSubgraphs(loop));
        using TfliteModel plain = TfliteModel.Parse(Minimal());
        Assert.Throws<ArgumentException>(() => plain.GetWhileSubgraphs(plain.Subgraphs[0].Operators[0]));
    }

    [Fact]
    public void ExternalBuffers_AreNotSupported()
    {
        FbTable external = new((0, FbVector.Ints(1, 4)), (1, FbScalar.U8(0)), (2, FbScalar.U32(0)),
            (3, new FbString("e")), (10, FbScalar.U32(1)));

        Assert.Throws<NotSupportedException>(() => TfliteModel.Parse(Minimal(constantTensor: external)));
        Assert.Throws<NotSupportedException>(() => TfliteModel.Parse(Minimal(externalBuffers: true)));
    }

    [Theory]
    [InlineData(new[] { 2, 5, 107367629, 536903681 })]
    [InlineData(new[] { int.MaxValue, int.MaxValue, int.MaxValue })]
    [InlineData(new[] { -1, 8 })]
    [InlineData(new[] { 3 })]
    public void ShapeThatDoesNotFitTheBuffer_IsRefusedWithoutOverflow(int[] shape)
    {
        using TfliteModel model = TfliteModel.Parse(Minimal(constantTensor: Tensor("w", shape, 1)));
        TfliteTensor w = model.Subgraphs[0].Tensors[1];

        Assert.Throws<InvalidDataException>(() => model.GetConstantBytes(w));
        Assert.Throws<InvalidDataException>(() => model.GetConstantTensor(w));
    }

    [Fact]
    public void SharedOffsetsThatInflateTheParse_AreRefused()
    {
        // 20 000 tensor slots share one table with a 64 KB name: a ~150 KB file that would materialize 2.6 GB.
        FbTable named = new((0, FbVector.Ints(1)), (1, FbScalar.U8(0)), (2, FbScalar.U32(0)),
            (3, new FbString(new string('n', 1 << 16))));
        byte[] file = Minimal(tensors: new FbSharedTables(named, 20_000));

        Assert.True(file.Length < 200_000);
        Assert.Throws<InvalidDataException>(() => TfliteModel.Parse(file));
    }

    [Fact]
    public void ManyEmptyTablesSharingOneOffset_AreRefused()
    {
        byte[] file = Minimal(tensors: new FbSharedTables(new FbTable(), 1_000_000));

        Assert.Throws<InvalidDataException>(() => TfliteModel.Parse(file));
    }

    [Fact]
    public void StringOverTheLengthCap_IsRefused()
    {
        string name = new('n', FlatBufferView.MaxStringBytes + 1);

        Assert.Throws<InvalidDataException>(() => TfliteModel.Parse(Minimal(constantTensor: new FbTable(
            (0, FbVector.Ints(1, 4)), (1, FbScalar.U8(0)), (2, FbScalar.U32(1)), (3, new FbString(name))))));
    }

    [Fact]
    public void RankAboveTheLimit_IsRefused()
    {
        int[] shape = [.. Enumerable.Repeat(1, TfliteModel.MaxRank + 1)];

        Assert.Throws<InvalidDataException>(() => TfliteModel.Parse(Minimal(constantTensor: Tensor("w", shape, 1))));
    }

    [Fact]
    public void DeprecatedOperatorByte_IsReadAloneButNotAsThePlaceholder()
    {
        FbTable conv = new((0, FbScalar.U8(3)));
        FbTable placeholderOnly = new((0, FbScalar.U8(127)));
        FbTable placeholderBoth = new((0, FbScalar.U8(127)), (3, FbScalar.I32(127)));

        using TfliteModel model = TfliteModel.Parse(Minimal(codes: [conv]));
        Assert.Equal(TfliteBuiltinOperator.Conv2d, model.OperatorCodes[0].BuiltinCode);
        Assert.Throws<InvalidDataException>(() => TfliteModel.Parse(Minimal(codes: [placeholderOnly])));
        Assert.Throws<InvalidDataException>(() => TfliteModel.Parse(Minimal(codes: [placeholderBoth])));
    }

    [Fact]
    public void ZeroElementConstant_IsAConstantWithNoBytes()
    {
        FbTable empty = new((0, FbVector.Data([])));
        using TfliteModel model = TfliteModel.Parse(Minimal(constantBuffer: empty,
            constantTensor: Tensor("w", [0], 1)));
        TfliteTensor w = model.Subgraphs[0].Tensors[1];

        Assert.True(model.HasConstantData(w));
        Assert.True(model.GetConstantBytes(w).IsEmpty);
        Assert.False(model.HasConstantData(model.Subgraphs[0].Tensors[0]));
    }

    [Fact]
    public void AccessorsAfterParse_DoNotDrawOnTheParseBudget()
    {
        // A 16 KB option vector read 4 000 times materializes 64 MB, four times the budget of this ~17 KB file.
        int[] values = [.. Enumerable.Range(0, 4096)];
        FbTable options = new((0, FbVector.Ints(values)));
        FbTable op = new((0, FbScalar.U32(0)), (1, FbVector.Ints(0, 1)), (2, FbVector.Ints(0)),
            (3, FbScalar.U8(1)), (4, options));
        using TfliteModel model = TfliteModel.Parse(Minimal(op: op));
        TfliteOptions read = model.Subgraphs[0].Operators[0].BuiltinOptions;
        string first = model.ComputeStructureFingerprint();

        for (int i = 0; i < 4_000; i++)
        {
            Assert.Equal(4096, read.GetInt32Array(0).Length);
        }
        for (int i = 0; i < 1_000; i++)
        {
            _ = model.ComputeStructureFingerprint();
        }

        Assert.Equal(first, model.ComputeStructureFingerprint());
    }

    [Fact]
    public void Fingerprint_RefusesAnOptionsTableWithTooManyFields()
    {
        (int, FbValue)[] fields = [.. Enumerable.Range(0, 65).Select(f => (f, (FbValue)FbScalar.U8(1)))];
        FbTable op = new((0, FbScalar.U32(0)), (1, FbVector.Ints(0, 1)), (2, FbVector.Ints(0)),
            (3, FbScalar.U8(1)), (4, new FbTable(fields)));
        using TfliteModel model = TfliteModel.Parse(Minimal(op: op));

        Assert.Throws<InvalidDataException>(() => model.ComputeStructureFingerprint());
    }

    [Fact]
    public void Fingerprint_IncludesTheValuesOfSmallConstantsOnly()
    {
        float[] other = [1f, 2f, 3f, 5f];
        FbTable changed = new((0, FbVector.Data(MemoryMarshal.AsBytes(other.AsSpan()).ToArray())));
        float[] big = [.. Enumerable.Range(0, 8).Select(i => (float)i)];
        float[] bigChanged = [.. big];
        bigChanged[7] = 99f;
        using TfliteModel model = TfliteModel.Parse(Minimal());
        using TfliteModel smallChanged = TfliteModel.Parse(Minimal(constantBuffer: changed));
        using TfliteModel large = TfliteModel.Parse(Minimal(constantTensor: Tensor("w", [2, 4], 1),
            constantBuffer: new FbTable((0, FbVector.Data(MemoryMarshal.AsBytes(big.AsSpan()).ToArray())))));
        using TfliteModel largeChanged = TfliteModel.Parse(Minimal(constantTensor: Tensor("w", [2, 4], 1),
            constantBuffer: new FbTable((0, FbVector.Data(MemoryMarshal.AsBytes(bigChanged.AsSpan()).ToArray())))));

        Assert.NotEqual(model.ComputeStructureFingerprint(), smallChanged.ComputeStructureFingerprint());
        Assert.Equal(large.ComputeStructureFingerprint(), largeChanged.ComputeStructureFingerprint());
    }

    [Fact]
    public void ConstantTensor_AboveTheEngineRank_IsNotSupported()
    {
        int[] shape = [1, 1, 1, 1, 1, 1, 4];
        using TfliteModel model = TfliteModel.Parse(Minimal(constantTensor: Tensor("w", shape, 1)));

        Assert.Equal(Values, model.GetConstant<float>(model.Subgraphs[0].Tensors[1]).ToArray());
        Assert.Throws<NotSupportedException>(() => model.GetConstantTensor(model.Subgraphs[0].Tensors[1]));
    }

    [Fact]
    public void Fingerprint_HashesOptionFieldsToTheirWidthOnly()
    {
        // A one-byte option at the table tail must not pull the padding after the table into the digest.
        FbTable small = new((0, FbScalar.U8(1)));
        FbTable op = new((0, FbScalar.U32(0)), (1, FbVector.Ints(0, 1)), (2, FbVector.Ints(0)),
            (3, FbScalar.U8(1)), (4, small));
        using TfliteModel a = TfliteModel.Parse(Minimal(op: op));
        using TfliteModel b = TfliteModel.Parse(Minimal(op: op, padding: 0xAA));

        Assert.Equal(a.ComputeStructureFingerprint(), b.ComputeStructureFingerprint());
    }

    [Fact]
    public void Fingerprint_FollowsWiringAndIgnoresCulture()
    {
        using TfliteModel model = TfliteModel.Parse(Minimal(op: Op(inputs: [0, 1, -1])));
        using TfliteModel rewired = TfliteModel.Parse(Minimal(op: Op(inputs: [0, 1, -1]), subgraphOutputs: [1]));
        string invariant = model.ComputeStructureFingerprint();
        CultureInfo previous = CultureInfo.CurrentCulture;
        string swedish;
        try
        {
            // sv-SE writes a negative number with U+2212, which would change a culture-sensitive digest.
            CultureInfo.CurrentCulture = new CultureInfo("sv-SE");
            swedish = model.ComputeStructureFingerprint();
        }
        finally
        {
            CultureInfo.CurrentCulture = previous;
        }

        Assert.Equal(invariant, swedish);
        Assert.NotEqual(invariant, rewired.ComputeStructureFingerprint());
    }

    private static int MarkerLengthPosition(byte[] file)
    {
        int marker = file.AsSpan().IndexOf(Encoding.UTF8.GetBytes(Marker));
        Assert.True(marker >= 4);
        return marker - 4;
    }

    private static FbTable Code(int builtin) => new((0, FbScalar.U8((byte)Math.Min(builtin, 127))),
        (3, FbScalar.I32(builtin)));

    private static FbTable Tensor(string name, int[] shape, uint buffer) =>
        new((0, FbVector.Ints(shape)), (1, FbScalar.U8(0)), (2, FbScalar.U32(buffer)), (3, new FbString(name)));

    private static FbTable Op(uint opcode = 0, int[]? inputs = null, int[]? outputs = null, int[]? intermediates = null)
    {
        List<(int, FbValue)> fields = [(0, FbScalar.U32(opcode)), (1, FbVector.Ints(inputs ?? [0, 1])),
            (2, FbVector.Ints(outputs ?? [0]))];
        if (intermediates is not null)
        {
            fields.Add((8, FbVector.Ints(intermediates)));
        }
        return new FbTable([.. fields]);
    }

    private static FbTable Signature(uint subgraph, uint tensor) => new(
        (0, new FbTables(new FbTable((0, new FbString("x")), (1, FbScalar.U32(tensor))))),
        (2, new FbString("serving_default")),
        (4, FbScalar.U32(subgraph)));

    /// <summary>One subgraph: tensor 0 an input, tensor 1 a [1, 4] float constant in buffer 1, one ADD.</summary>
    private static byte[] Minimal(FbTable[]? codes = null, FbTable? constantBuffer = null,
        FbTable? constantTensor = null, FbTable? op = null, int[]? subgraphInputs = null,
        int[]? subgraphOutputs = null, FbTable? signature = null, uint metadataBuffer = 0,
        bool externalBuffers = false, FbValue? tensors = null, byte padding = 0)
    {
        FbTable[] buffers =
        [
            new(),
            constantBuffer ?? new FbTable((0, FbVector.Data(MemoryMarshal.AsBytes(Values.AsSpan()).ToArray()))),
        ];
        FbTable main = new(
            (0, tensors ?? new FbTables(Tensor("x", [1, 4], 0), constantTensor ?? Tensor("w", [1, 4], 1))),
            (1, FbVector.Ints(subgraphInputs ?? [0])),
            (2, FbVector.Ints(subgraphOutputs ?? [0])),
            (3, new FbTables(op ?? Op())),
            (4, new FbString("main")));
        List<(int, FbValue)> root =
        [
            (0, FbScalar.U32(3)),
            (1, new FbTables(codes ?? [Code(0)])),
            (2, new FbTables(main)),
            (3, new FbString(Marker)),
            (4, new FbTables(buffers)),
            (6, new FbTables(new FbTable((0, new FbString("min_runtime_version")), (1, FbScalar.U32(metadataBuffer))))),
        ];
        if (signature is not null)
        {
            root.Add((7, new FbTables(signature)));
        }
        if (externalBuffers)
        {
            root.Add((9, new FbTables(new FbTable((0, FbScalar.U32(1))))));
        }
        return TinyFlatBufferWriter.Write(new FbTable([.. root]), "TFL3", padding);
    }
}
