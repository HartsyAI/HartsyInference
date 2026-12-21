using HartsyInference.Core.Numerics;
using Xunit;

namespace HartsyInference.Core.Tests.Numerics;

/// <summary>Quantiles and the rising fit against values worked out by hand.</summary>
public sealed class SampleStatisticsTests
{
    [Theory]
    [InlineData(0, 1)]
    [InlineData(0.02, 1.08)]
    [InlineData(0.5, 3)]
    [InlineData(0.9, 8.8)]
    [InlineData(1, 10)]
    public void OfSorted_InterpolatesBetweenRanks(double fraction, double expected) =>
        Assert.Equal(expected, SampleQuantile.OfSorted([1, 2, 3, 7, 10], fraction), 6);

    [Fact]
    public void OfSorted_OfOneValue_IsThatValue() => Assert.Equal(4, SampleQuantile.OfSorted([4], 0.3));

    [Fact]
    public void OfSorted_RefusesNothing_AndFractionsOutsideTheRange()
    {
        Assert.Throws<ArgumentException>(() => SampleQuantile.OfSorted([], 0.5));
        Assert.Throws<ArgumentOutOfRangeException>(() => SampleQuantile.OfSorted([1, 2], 1.01));
        Assert.Throws<ArgumentOutOfRangeException>(() => SampleQuantile.OfSorted([1, 2], double.NaN));
    }

    [Fact]
    public void FitIncreasing_PoolsFallingNeighbours_ByWeight()
    {
        double[] values = [1, 5, 2, 8, 6, 7];
        IsotonicRegression.FitIncreasing(values, [1, 1, 2, 1, 1, 1]);
        Assert.Equal([1, 3, 3, 7, 7, 7], values);
    }

    [Fact]
    public void FitIncreasing_LeavesARisingCurve_AndStaysFiniteWithoutWeight()
    {
        double[] rising = [0, 0, 2, 3];
        IsotonicRegression.FitIncreasing(rising, [1, 1, 1, 1]);
        Assert.Equal([0, 0, 2, 3], rising);
        double[] falling = [4, 2];
        IsotonicRegression.FitIncreasing(falling, [0, 0]);
        Assert.Equal([3, 3], falling);
    }
}
