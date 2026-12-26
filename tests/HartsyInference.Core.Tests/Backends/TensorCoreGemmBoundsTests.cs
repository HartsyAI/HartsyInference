using HartsyInference.Cuda;
using Xunit;

namespace HartsyInference.Core.Tests.Backends;

/// <summary>Allocation-free limits of the handwritten MMA launch and its unsigned 32-bit element offsets.</summary>
public sealed class TensorCoreGemmBoundsTests
{
    [Theory]
    [InlineData(16, 8, 16)]
    [InlineData(65_536, 65_536, 65_536)]
    [InlineData(65_535 * 16, 8, 16)]
    public void CompleteTilesFitAtTheInclusiveBoundary(int m, int n, int k)
        => Assert.True(TensorCoreGemm.IsAligned(m, n, k));

    [Theory]
    [InlineData(65_552, 8, 65_536)]
    [InlineData(16, 65_544, 65_536)]
    [InlineData(65_552, 65_536, 16)]
    [InlineData(65_536 * 16, 8, 16)]
    [InlineData(0, 8, 16)]
    [InlineData(16, -8, 16)]
    [InlineData(16, 8, 0)]
    [InlineData(17, 8, 16)]
    [InlineData(16, 9, 16)]
    [InlineData(16, 8, 17)]
    public void InvalidTilesAreRejectedBeforeModuleLoading(int m, int n, int k)
    {
        Assert.False(TensorCoreGemm.IsAligned(m, n, k));
        using TensorCoreGemm gemm = new(string.Empty, 80);
        Assert.Throws<ArgumentException>(() => gemm.Run(0, 0, 0, m, n, k, 1f, 0));
    }
}
