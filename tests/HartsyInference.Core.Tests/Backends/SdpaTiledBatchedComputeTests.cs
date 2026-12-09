using HartsyInference.Cuda;
using Xunit;

namespace HartsyInference.Core.Tests.Backends;

/// <summary>The tiled core's strided-batched GEMMs keep TF32 only where every leading dimension is a 16-byte multiple, the shapes where
/// the per-head loop they replaced also ran TF32; elsewhere they run plain F32, and a call that asked for plain F32 always gets it.</summary>
public sealed class SdpaTiledBatchedComputeTests
{
    private const int Tf32 = CublasApi.CUBLAS_COMPUTE_32F_FAST_TF32, F32 = CublasApi.CUBLAS_COMPUTE_32F;

    [Theory]
    [InlineData(5120, 128, Tf32)]
    [InlineData(300, 64, Tf32)]
    [InlineData(256, 72, Tf32)]
    [InlineData(5121, 128, F32)]
    [InlineData(257, 72, F32)]
    [InlineData(333, 80, F32)]
    [InlineData(777, 64, F32)]
    [InlineData(101, 64, F32)]
    [InlineData(256, 30, F32)]
    public void Tf32StaysOnlyWhereEveryLeadingDimensionIsAligned(long skv, long d, int expected)
    {
        Assert.Equal(expected, CudaBackend.TiledBatchedCompute(Tf32, skv, d));
        Assert.Equal(F32, CudaBackend.TiledBatchedCompute(F32, skv, d));
    }
}
