using HartsyInference.Cuda;
using Xunit;

namespace HartsyInference.Core.Tests.Backends;

public sealed class Fp8LaunchSizeTests
{
    [Theory]
    [InlineData(0, 0)]
    [InlineData(1, 1)]
    [InlineData(256, 1)]
    [InlineData(257, 2)]
    [InlineData(1023 * 256, 1023)]
    [InlineData(1023 * 256 + 1, 1024)]
    [InlineData(1024 * 256 + 1, 1024)]
    [InlineData(int.MaxValue - 255, 1024)]
    [InlineData(int.MaxValue - 254, 1024)]
    [InlineData(32776 * 65520, 1024)]
    [InlineData(int.MaxValue, 1024)]
    public void ReductionGridAndScratchStayBounded(int count, int expectedBlocks)
    {
        Assert.Equal(expectedBlocks, CudaKernels.Fp8AbsMaxBlockCount(count));
        Assert.Equal(expectedBlocks + 3, CudaKernels.BlockQuantScratchFloats(count));
    }

    [Fact]
    public void RejectsNegativeElementCounts()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => CudaKernels.Fp8AbsMaxBlockCount(-1));
        Assert.Throws<ArgumentOutOfRangeException>(() => CudaKernels.BlockQuantScratchFloats(int.MinValue));
    }
}
