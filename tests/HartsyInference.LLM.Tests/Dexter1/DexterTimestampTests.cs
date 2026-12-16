using HartsyInference.LLM.Models.Dexter1;

namespace HartsyInference.LLM.Tests.Dexter1;

/// <summary>The time markers between history rows are written as Python writes <c>"{:.2f}"</c>, and the times come out the way the
/// reference's float32 arithmetic gives them.</summary>
public sealed class DexterTimestampTests
{
    [Theory]
    [InlineData(0.0, "<0.00 seconds>")]
    [InlineData(0.125, "<0.12 seconds>")]
    [InlineData(0.375, "<0.38 seconds>")]
    [InlineData(2.5, "<2.50 seconds>")]
    [InlineData(2.675, "<2.67 seconds>")]
    [InlineData(1.005, "<1.00 seconds>")]
    [InlineData(12.345, "<12.35 seconds>")]
    [InlineData(100.5, "<100.50 seconds>")]
    [InlineData(0.999, "<1.00 seconds>")]
    [InlineData(9.995, "<9.99 seconds>")]
    public void AMarkerRoundsAnExactTieToEvenAndOtherwiseByTheTrueValue(double seconds, string expected) =>
        Assert.Equal(expected, DexterTimestamp.Format(seconds));

    [Theory]
    [InlineData(-0.01)]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void ATimeThatIsNegativeOrNotFiniteIsRefused(double seconds) =>
        Assert.Throws<ArgumentOutOfRangeException>(() => DexterTimestamp.Format(seconds));

    [Fact]
    public void RelativeTimesCountFromTheFirstRowInFloat32()
    {
        float[] relative = DexterTimestamp.Relative([10.0, 10.2, 10.5]);

        Assert.Equal(3, relative.Length);
        Assert.Equal(0f, relative[0]);
        Assert.Equal(0.2f, relative[1], 5);
        Assert.Equal(0.5f, relative[2], 5);
    }

    [Fact]
    public void RelativeTimesOfOneRowAreZeroAndOfNoneAreRefused()
    {
        Assert.Equal([0f], DexterTimestamp.Relative([123.456]));
        Assert.Throws<ArgumentException>(() => DexterTimestamp.Relative([]));
    }

    [Fact]
    public void RelativeTimesTakeEachRowToFloat32FirstSoALargeClockKeepsOnlyItsFloatPrecision()
    {
        // 1e6 s in float32 has a step of 0.0625 s: two rows 0.03 s apart read as the same time, as in the reference.
        float[] relative = DexterTimestamp.Relative([1_000_000.0, 1_000_000.03]);

        Assert.Equal(0f, relative[1]);
    }
}
