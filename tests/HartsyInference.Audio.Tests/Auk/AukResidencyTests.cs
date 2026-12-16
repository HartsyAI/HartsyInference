using HartsyInference.Audio.Pipelines;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Tensors;
using Xunit;

namespace HartsyInference.Audio.Tests.Auk;

/// <summary>The residency rules <see cref="AukPipeline"/> publishes, which now live in the shared stage-residency helper and are reached through these same entry points.</summary>
public sealed class AukResidencyTests
{
    [Theory]
    [InlineData(133L, 1L, 100L, true)]
    [InlineData(132L, 1L, 100L, false)]
    [InlineData(1_000_000L, 0L, 100L, false)]
    [InlineData(0L, 1L, 0L, true)]
    public void StagesFitResidentWhenFreeMemoryCoversThemAndAThirdForActivations(long free, long total, long required, bool fits)
        => Assert.Equal(fits, AukPipeline.ResidentWithinBudget(free, total, required));

    [Fact]
    public void ADeviceUsingLessThanThePipelineHoldsWasSweptBehindItsBack()
    {
        Assert.True(AukPipeline.WasSweptExternally(usedBytes: 10, residentBytes: 11));
        Assert.False(AukPipeline.WasSweptExternally(usedBytes: 11, residentBytes: 11));
    }

    [Fact]
    public void OnlyAFailedResidentAttemptThatRanOutOfMemoryDisablesResident()
    {
        Exception oom = new AggregateException(new InvalidOperationException("wrapped", new OutOfVramException(2, 1)));
        Assert.True(AukPipeline.IsOutOfVram(oom));
        Assert.False(AukPipeline.IsOutOfVram(new InvalidOperationException("other")));
        Assert.True(AukPipeline.ShouldDisableResidentAfterFailure(sequential: false, oom));
        Assert.False(AukPipeline.ShouldDisableResidentAfterFailure(sequential: true, oom));
        Assert.False(AukPipeline.ShouldDisableResidentAfterFailure(sequential: false, new InvalidOperationException("other")));
    }

    [Fact]
    public void WeightBytesIsElementCountTimesDtypeSize()
    {
        using Tensor a = new(new TensorShape(3, 4), DType.F32);
        using Tensor b = new(new TensorShape(8), DType.F16);
        Assert.Equal(3 * 4 * 4 + 8 * 2, AukPipeline.WeightBytes([a, b]));
    }
}
