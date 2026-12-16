using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.Tflite;
using Xunit;

namespace HartsyInference.ModelAssets.Tests.Tflite;

public sealed class TfliteModelTests
{
    [Fact]
    public void Parse_ReadsCodesSubgraphsTensorsSignaturesAndMetadata()
    {
        using TfliteModel model = TfliteModel.Parse(TinyTfliteModel.Build());

        Assert.Equal(3u, model.SchemaVersion);
        Assert.Equal("tiny", model.Description);
        Assert.Equal(
            [TfliteBuiltinOperator.Add, TfliteBuiltinOperator.Gelu, TfliteBuiltinOperator.While],
            model.OperatorCodes.Select(c => c.BuiltinCode));
        Assert.Equal(2, model.OperatorCodes[1].Version);
        Assert.Equal(["main", "cond", "body"], model.Subgraphs.Select(s => s.Name));

        TfliteSubgraph main = model.Subgraphs[0];
        Assert.Equal(["x", "w", "big", "y", "count", "q", "wrong_shape"], main.Tensors.Select(t => t.Name));
        Assert.Equal([2, 3], main.Tensors[2].Shape);
        Assert.Equal(TfliteTensorType.Float32, main.Tensors[2].Type);
        Assert.Equal([0], main.Inputs);
        Assert.Equal([3], main.Outputs);

        TfliteTensor scalar = main.Tensors[4];
        Assert.Empty(scalar.Shape);
        Assert.True(scalar.HasRank);
        Assert.Equal(1, scalar.ElementCount);
        Assert.Equal(TfliteTensorType.Int32, scalar.Type);

        TfliteQuantization? quantization = main.Tensors[5].Quantization;
        Assert.NotNull(quantization);
        Assert.Equal([0.5f], quantization.Scales);
        Assert.Equal([3L], quantization.ZeroPoints);
        Assert.Null(main.Tensors[0].Quantization);

        Assert.Equal([0, 1, -1], main.Operators[0].Inputs);
        Assert.Equal(TfliteBuiltinOperator.Gelu, main.Operators[1].BuiltinCode);
        Assert.False(main.Operators[0].BuiltinOptions.IsPresent);

        TfliteSignature signature = Assert.Single(model.Signatures);
        Assert.Equal("serving_default", signature.Key);
        Assert.Equal(0, signature.SubgraphIndex);
        Assert.Equal([new TfliteSignatureTensor("x", 0)], signature.Inputs);
        Assert.Equal([new TfliteSignatureTensor("y", 3)], signature.Outputs);
        Assert.Equal(new TfliteMetadata("min_runtime_version", 3), Assert.Single(model.Metadata));
    }

    [Fact]
    public void WhileOptions_NameTheConditionAndBodySubgraphs()
    {
        using TfliteModel model = TfliteModel.Parse(TinyTfliteModel.Build());

        TfliteOperator loop = model.Subgraphs[0].Operators[2];
        Assert.Equal(TfliteBuiltinOperator.While, loop.BuiltinCode);
        Assert.True(loop.BuiltinOptions.IsPresent);
        Assert.Equal(TinyTfliteModel.WhileOptionsUnionType, loop.BuiltinOptions.UnionType);
        Assert.Equal("cond", model.Subgraphs[loop.BuiltinOptions.GetInt32(0)].Name);
        Assert.Equal("body", model.Subgraphs[loop.BuiltinOptions.GetInt32(1)].Name);
        Assert.Equal(-7, loop.BuiltinOptions.GetInt32(5, -7));
    }

    [Fact]
    public void Constants_ReadFromInlineAndOffsetBuffersWithoutCopies()
    {
        using TfliteModel model = TfliteModel.Parse(TinyTfliteModel.Build());
        TfliteSubgraph main = model.Subgraphs[0];

        Assert.False(model.HasConstantData(main.Tensors[0]));
        Assert.False(model.Buffers[1].IsOutsideFlatBuffer);
        Assert.Equal(0, model.Buffers[1].Offset % 16);
        Assert.Equal(TinyTfliteModel.InlineValues, model.GetConstant<float>(main.Tensors[1]).ToArray());

        Assert.True(model.Buffers[2].IsOutsideFlatBuffer);
        Assert.Equal(TinyTfliteModel.OffsetValues, model.GetConstant<float>(main.Tensors[2]).ToArray());
        Assert.True(model.GetConstantBytes(main.Tensors[2]) == model.GetBufferBytes(2));
    }

    [Fact]
    public void Constants_RejectAShapeThatDisagreesWithTheBufferOrTheElementType()
    {
        using TfliteModel model = TfliteModel.Parse(TinyTfliteModel.Build());
        TfliteSubgraph main = model.Subgraphs[0];

        Assert.Throws<InvalidDataException>(() => model.GetConstantBytes(main.Tensors[6]));
        Assert.Throws<InvalidDataException>(() => model.GetConstantBytes(main.Tensors[0]));
        Assert.Throws<InvalidOperationException>(() => model.GetConstant<double>(main.Tensors[1]));
    }

    [Fact]
    public void ConstantTensor_BorrowsTheMappedBytesWithTheFileShape()
    {
        using TfliteModel model = TfliteModel.Parse(TinyTfliteModel.Build());
        TfliteTensor big = model.Subgraphs[0].Tensors[2];

        using Tensor view = model.GetConstantTensor(big);
        Assert.Equal(DType.F32, view.DType);
        Assert.Equal(new TensorShape(2, 3), view.Shape);
        Assert.Equal(TinyTfliteModel.OffsetValues, view.AsSpan<float>().ToArray());
        Assert.True(view.AsSpan<byte>() == model.GetConstantBytes(big));
    }

    [Fact]
    public void ConstantTensor_FromAMappedFile_RootsTheMappingSoBackendsSeeAMappedView()
    {
        string path = Path.Combine(Path.GetTempPath(), $"tflite-mapped-{Guid.NewGuid():N}.tflite");
        File.WriteAllBytes(path, TinyTfliteModel.Build());
        try
        {
            using TfliteModel model = TfliteModel.Open(path);
            using Tensor view = model.GetConstantTensor(model.Subgraphs[0].Tensors[2]);

            Assert.True(MappedTensorReads.IsMappedView(view));
            Assert.Equal(TinyTfliteModel.OffsetValues, view.AsSpan<float>().ToArray());
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void StructureFingerprint_IsStableAndPinsConstantShapes()
    {
        using TfliteModel model = TfliteModel.Parse(TinyTfliteModel.Build());
        using TfliteModel again = TfliteModel.Parse(TinyTfliteModel.Build());
        using TfliteModel transposed = TfliteModel.Parse(TinyTfliteModel.Build(transposedConstant: true));

        Assert.Equal(64, model.ComputeStructureFingerprint().Length);
        Assert.Equal(model.ComputeStructureFingerprint(), again.ComputeStructureFingerprint());
        Assert.NotEqual(model.ComputeStructureFingerprint(), transposed.ComputeStructureFingerprint());
    }

    [Fact]
    public void Parse_RejectsTruncatedAndForeignFiles()
    {
        byte[] file = TinyTfliteModel.Build();

        Assert.Throws<InvalidDataException>(() => TfliteModel.Parse(file.AsSpan(0, file.Length / 2)));
        Assert.Throws<InvalidDataException>(() => TfliteModel.Parse(file.AsSpan(0, file.Length - 4)));
        Assert.Throws<InvalidDataException>(() => TfliteModel.Parse(file.AsSpan(0, 6)));
        byte[] foreign = (byte[])file.Clone();
        foreign[7] = (byte)'X';
        Assert.Throws<InvalidDataException>(() => TfliteModel.Parse(foreign));
    }

    [Fact]
    public void Open_MapsTheFileAndRefusesReadsAfterDispose()
    {
        string path = Path.Combine(Path.GetTempPath(), $"tflite-{Guid.NewGuid():N}.tflite");
        File.WriteAllBytes(path, TinyTfliteModel.Build());
        try
        {
            TfliteModel model = TfliteModel.Open(path);
            TfliteTensor big = model.Subgraphs[0].Tensors[2];
            Assert.Equal(path, model.FilePath);
            Assert.Equal(TinyTfliteModel.OffsetValues, model.GetConstant<float>(big).ToArray());
            model.Dispose();
            model.Dispose();
            Assert.Throws<ObjectDisposedException>(() => model.GetBufferBytes(2).Length);
            Assert.Throws<ObjectDisposedException>(() => model.Subgraphs[0].Operators[2].BuiltinOptions.GetInt32(0));
        }
        finally
        {
            File.Delete(path);
        }
    }
}
