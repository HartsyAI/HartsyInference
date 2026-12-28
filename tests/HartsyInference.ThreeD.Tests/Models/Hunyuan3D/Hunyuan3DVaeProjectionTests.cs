using HartsyInference.Core.Tensors;
using HartsyInference.ThreeD.Models.Hunyuan3D;

namespace HartsyInference.ThreeD.Tests.Models.Hunyuan3D;

[Trait("Category", "Unit")]
public sealed class Hunyuan3DVaeProjectionTests
{
    [Theory]
    [InlineData("F16", 2)]
    [InlineData("F16", 3)]
    [InlineData("BF16", 2)]
    [InlineData("BF16", 3)]
    [InlineData("F32", 2)]
    [InlineData("F32", 3)]
    public void SplitMatchesWidenThenDeinterleaveAndLeavesCheckpointIntact(string format, int streams)
    {
        const int Heads = 3, HeadDim = 2, Columns = 5;
        DType dtype = format switch
        {
            "F16" => DType.F16,
            "BF16" => DType.BF16,
            "F32" => DType.F32,
            _ => throw new ArgumentOutOfRangeException(nameof(format)),
        };
        using Tensor values = new(new TensorShape(Heads * streams * HeadDim, Columns), DType.F32);
        Span<float> input = values.AsSpan<float>();
        for (int i = 0; i < input.Length; i++) input[i] = (i - 37) / 7f;
        using Tensor source = values.CastTo(dtype);
        byte[] original = source.AsReadOnlySpan<byte>().ToArray();
        using Tensor reference = source.CastTo(DType.F32);

        (Tensor first, Tensor second, Tensor third) = Hunyuan3DVaeOps.SplitInterleavedWeight(source, streams, Heads, HeadDim);
        Tensor[] outputs = [first, second, third];
        try
        {
            Assert.NotSame(first, second);
            Assert.NotSame(first, third);
            if (streams == 2) Assert.Same(second, third);
            else Assert.NotSame(second, third);
            for (int stream = 0; stream < streams; stream++)
            {
                Tensor output = outputs[stream];
                Assert.Equal(DType.F32, output.DType);
                Assert.Equal(new TensorShape(Heads * HeadDim, Columns), output.Shape);
                ReadOnlySpan<float> actual = output.AsReadOnlySpan<float>();
                for (int row = 0; row < Heads * HeadDim; row++)
                {
                    int sourceRow = (row / HeadDim * streams + stream) * HeadDim + row % HeadDim;
                    for (int col = 0; col < Columns; col++)
                        Assert.Equal(reference.AsReadOnlySpan<float>()[sourceRow * Columns + col], actual[row * Columns + col]);
                }
                output.AsSpan<float>().Clear();
            }
        }
        finally
        {
            first.Dispose();
            second.Dispose();
            if (!ReferenceEquals(second, third)) third.Dispose();
        }
        Assert.Equal(original, source.AsReadOnlySpan<byte>().ToArray());
    }

    [Theory]
    [InlineData(1, 2, 2, 4, 5)]
    [InlineData(4, 2, 2, 16, 5)]
    [InlineData(2, 0, 2, 8, 5)]
    [InlineData(2, 2, 0, 8, 5)]
    [InlineData(2, 2, 2, 7, 5)]
    [InlineData(3, 2, 2, 13, 5)]
    [InlineData(3, 2, 2, 12, 0)]
    public void InvalidProjectionRejectedBeforeReadingSource(int streams, int heads, int headDim, int rows, int columns)
    {
        using Tensor source = new(new TensorShape(rows, columns), DType.F16);
        Assert.Throws<InvalidDataException>(() => Hunyuan3DVaeOps.SplitInterleavedWeight(source, streams, heads, headDim));
        Assert.Equal(0L, source.OwnedHostBytes);
    }

    [Fact]
    public void FlatProjectionRejectedEvenWhenElementCountMatches()
    {
        using Tensor source = new(new TensorShape(12 * 5), DType.BF16);
        Assert.Throws<InvalidDataException>(() => Hunyuan3DVaeOps.SplitInterleavedWeight(source, 3, 2, 2));
        Assert.Equal(0L, source.OwnedHostBytes);
    }
}
