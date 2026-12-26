using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using Xunit;

namespace HartsyInference.Core.Tests.Backends;

/// <summary>Shape-only coverage of the CUDA transpose and 0213 word-copy path.</summary>
public sealed class CudaPermutationBoundsTests
{
    [Fact]
    public void FlattenedHeadAndBatchViewsRetainTheirWordCounts()
    {
        foreach (DType dtype in new[] { DType.F32, DType.F16, DType.BF16, DType.I16, DType.I32 })
        {
            using Tensor input = new(new TensorShape(2, 3, 4, 5), dtype);
            using Tensor output = new(new TensorShape(2, 4, 15), dtype);
            Assert.Equal(120, CudaBackend.ValidatePermutation(output, input, 3, 4, 5));
            Assert.Equal(120, CudaBackend.ValidatePermutation(output, input, 12, 5, 1));
        }
    }

    [Theory]
    [InlineData(0, 2, 1)]
    [InlineData(2, -1, 1)]
    [InlineData(1, 1, 0)]
    [InlineData(3, 7, 1)]
    [InlineData(2, 3, 3)]
    [InlineData(int.MaxValue, int.MaxValue, int.MaxValue)]
    public void PartialOrInvalidBatchesFailBeforeLaunch(int rows, int columns, int width)
    {
        using Tensor input = new(new TensorShape(24), DType.F16);
        Assert.Throws<ArgumentException>(() => CudaBackend.ValidatePermutation(input, input, rows, columns, width));
    }

    [Fact]
    public void WordSizesAndDtypesMustMatch()
    {
        using Tensor floats = new(new TensorShape(3), DType.F32);
        using Tensor halves = new(floats.Shape, DType.F16);
        using Tensor bfloats = new(floats.Shape, DType.BF16);
        using Tensor bytes = new(floats.Shape, DType.U8);
        Assert.Throws<NotSupportedException>(() => CudaBackend.ValidatePermutation(halves, floats, 1, 3, 1));
        Assert.Throws<NotSupportedException>(() => CudaBackend.ValidatePermutation(bfloats, halves, 1, 3, 1));
        Assert.Throws<NotSupportedException>(() => CudaBackend.ValidatePermutation(bytes, bytes, 1, 3, 1));
    }

    [Fact]
    public void CountsMustAgreeAndFitTheLaunchArgument()
    {
        using Tensor shorter = new(new TensorShape(6), DType.F32);
        using Tensor longer = new(new TensorShape(12), DType.F32);
        using Tensor largest = new(new TensorShape(int.MaxValue), DType.F32);
        using Tensor oversized = new(new TensorShape(2, 1 << 30), DType.F32);
        Assert.Throws<ArgumentException>(() => CudaBackend.ValidatePermutation(shorter, longer, 2, 3, 1));
        Assert.Throws<ArgumentException>(() => CudaBackend.ValidatePermutation(longer, shorter, 2, 3, 1));
        Assert.Equal(int.MaxValue, CudaBackend.ValidatePermutation(largest, largest, 1, int.MaxValue, 1));
        Assert.Throws<ArgumentException>(() => CudaBackend.ValidatePermutation(oversized, oversized, 2, 2, 1));
    }
}
