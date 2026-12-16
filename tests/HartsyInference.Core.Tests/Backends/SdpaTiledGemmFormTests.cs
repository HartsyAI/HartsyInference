using HartsyInference.Cuda;
using Xunit;

namespace HartsyInference.Core.Tests.Backends;

/// <summary>The tiled core runs its strided-batched GEMMs only on tiles at least <see cref="CudaBackend.BatchedMinTileRows"/> rows tall,
/// where they were measured faster; shorter tiles, including a short last tile, keep the per-head GEMMs.</summary>
public sealed class SdpaTiledGemmFormTests
{
    [Theory]
    [InlineData(1, false)]
    [InlineData(32, false)]
    [InlineData(128, false)]
    [InlineData(255, false)]
    [InlineData(256, true)]
    [InlineData(512, true)]
    public void BatchedFormRunsOnlyFromTheMeasuredTileHeight(long tileRows, bool batched) =>
        Assert.Equal(batched, CudaBackend.UsesBatchedGemms(tileRows));
}
