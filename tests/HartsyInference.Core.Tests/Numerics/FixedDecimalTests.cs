using HartsyInference.Core.Numerics;
using Xunit;

namespace HartsyInference.Core.Tests.Numerics;

/// <summary>Fixed-point text as Python's <c>"{:.Nf}"</c> writes it: the exact binary value is rounded, a tie to the even digit.</summary>
public sealed class FixedDecimalTests
{
    [Theory]
    [InlineData(0.125, 2, "0.12")]
    [InlineData(0.375, 2, "0.38")]
    [InlineData(2.675, 2, "2.67")]
    [InlineData(1.005, 2, "1.00")]
    [InlineData(0.5, 0, "0")]
    [InlineData(1.5, 0, "2")]
    [InlineData(2.5, 0, "2")]
    [InlineData(100.5, 2, "100.50")]
    [InlineData(9.995, 2, "9.99")]
    [InlineData(0.999, 2, "1.00")]
    [InlineData(0.0625, 3, "0.062")]
    [InlineData(123456789.0, 1, "123456789.0")]
    [InlineData(-2.5, 0, "-2")]
    [InlineData(-0.001, 2, "-0.00")]
    [InlineData(-1.255, 2, "-1.25")]
    public void ATieOfTheExactValueRoundsToEvenAndAnythingElseByTheTrueValue(double value, int decimals, string expected) =>
        Assert.Equal(expected, FixedDecimal.Format(value, decimals));

    [Theory]
    [InlineData(double.NaN, 2)]
    [InlineData(double.PositiveInfinity, 2)]
    [InlineData(1e9, 2)]
    [InlineData(1.0, -1)]
    [InlineData(1.0, 10)]
    public void AValueThatIsNotFiniteOrTooLargeOrASillyPrecisionIsRefused(double value, int decimals) =>
        Assert.Throws<ArgumentOutOfRangeException>(() => FixedDecimal.Format(value, decimals));
}
