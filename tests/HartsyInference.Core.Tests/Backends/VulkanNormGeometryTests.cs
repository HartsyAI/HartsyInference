using HartsyInference.Core.Tensors;
using HartsyInference.Vulkan;
using Xunit;

namespace HartsyInference.Core.Tests.Backends;

public sealed class VulkanNormGeometryTests
{
    [Theory]
    [InlineData(2, 1)]
    [InlineData(3, 2)]
    [InlineData(4, 6)]
    [InlineData(5, 30)]
    [InlineData(6, 210)]
    public void GroupsCoverEveryTrailingDimension(int rank, int spatial)
    {
        long[] dims = [3, 8, 2, 3, 5, 7];
        using Tensor input = new(new TensorShape(dims.AsSpan(0, rank)), DType.F32);
        using Tensor output = new(new TensorShape(input.ElementCount), DType.F16);
        using Tensor affine = new(new TensorShape(8), DType.F16);
        Assert.Equal((8, 12, spatial), VulkanBackend.NormGeometry(output, input, affine, affine, 4, 20, uint.MaxValue));
    }

    [Theory]
    [InlineData(0)]
    [InlineData(-2)]
    [InlineData(3)]
    [InlineData(16)]
    public void GroupsMustDivideTheChannels(int groups)
    {
        using Tensor input = new(new TensorShape(3, 8, 2), DType.F32);
        using Tensor affine = new(new TensorShape(8), DType.F32);
        Assert.Throws<ArgumentException>(() => VulkanBackend.NormGeometry(input, input, affine, affine, groups, 64, 1024));
    }

    [Theory]
    [InlineData(null)]
    [InlineData(2)]
    public void ValidateBoundsBeforeAllocating(int? groups)
    {
        using Tensor input = new(new TensorShape(3, 8, 4), DType.F32);
        using Tensor output = new(input.Shape, DType.F16);
        using Tensor affine = new(new TensorShape(groups.HasValue ? 8 : 4), DType.F32);
        using Tensor tooShort = new(new TensorShape(3), DType.F32);
        using Tensor invalid = new(input.Shape, DType.I32);
        (int, int, int) expected = groups.HasValue ? (8, 6, 4) : (4, 24, 1);
        Assert.Equal(expected, VulkanBackend.NormGeometry(output, input, affine, affine, groups, 24, 384));
        Assert.Throws<ArgumentException>(() => VulkanBackend.NormGeometry(output, input, affine, affine, groups, 24, 383));
        Assert.Throws<ArgumentException>(() => VulkanBackend.NormGeometry(tooShort, input, affine, affine, groups, 24, 384));
        Assert.Throws<ArgumentException>(() => VulkanBackend.NormGeometry(output, input, tooShort, affine, groups, 24, 384));
        Assert.Throws<ArgumentException>(() => VulkanBackend.NormGeometry(output, input, affine, tooShort, groups, 24, 384));
        Assert.Throws<NotSupportedException>(() => VulkanBackend.NormGeometry(output, input, affine, affine, groups, 5, 384));
        Assert.Throws<NotSupportedException>(() => VulkanBackend.NormGeometry(invalid, input, affine, affine, groups, 24, 384));
    }

    [Fact]
    public void MixedPrecisionChecksBothCastAndNormalizationLimits()
    {
        using Tensor input = new(new TensorShape(1, 1, 257), DType.F16);
        using Tensor output = new(input.Shape, DType.BF16);
        using Tensor affine = new(new TensorShape(1), DType.F32);
        Assert.Equal((1, 1, 257), VulkanBackend.NormGeometry(output, input, affine, affine, 1, 2, 1028));
        Assert.Throws<ArgumentException>(() => VulkanBackend.NormGeometry(output, input, affine, affine, 1, 2, 1027));
        Assert.Throws<NotSupportedException>(() => VulkanBackend.NormGeometry(output, input, affine, affine, 1, 1, 1028));
    }

    [Fact]
    public void RejectMissingZeroAndOverflowingDimensions()
    {
        using Tensor affine = new(new TensorShape(1), DType.F32);
        foreach (TensorShape shape in new[] { new TensorShape(1), new TensorShape(1, 1, 0),
            new TensorShape(1, 1, -1, -1), new TensorShape(1, 1, 1L << 32, 1L << 32) })
        {
            using Tensor input = new(shape, DType.F32);
            Assert.Throws<ArgumentException>(() => VulkanBackend.NormGeometry(input, input, affine, affine, 1, uint.MaxValue, uint.MaxValue));
        }
    }
}
