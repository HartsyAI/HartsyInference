using HartsyInference.Core.Numerics;
using Xunit;

namespace HartsyInference.Core.Tests.Numerics;

public sealed class LogSumExpTests
{
    [Fact]
    public void EachColumnIsTheLogOfTheSumOfExponentialsOfTheScaledValues()
    {
        float[] values = [1f, -2f, 3f, 0f, 2f, 4f];
        float[] result = new float[3];

        LogSumExp.OverRows(values, 2, 3, 2f, result);

        Assert.Equal(Math.Log(Math.Exp(0.5) + Math.Exp(0.0)), result[0], 5);
        Assert.Equal(Math.Log(Math.Exp(-1.0) + Math.Exp(1.0)), result[1], 5);
        Assert.Equal(Math.Log(Math.Exp(1.5) + Math.Exp(2.0)), result[2], 5);
    }

    [Fact]
    public void ValuesLargeEnoughToOverflowAPlainExponentialStayFinite()
    {
        float[] result = new float[1];

        LogSumExp.OverRows([1000f, 1000f], 2, 1, 1f, result);

        Assert.Equal(1000f + MathF.Log(2f), result[0], 3);
    }

    [Fact]
    public void ABadShapeDivisorOrValueIsRefused()
    {
        float[] one = new float[1];
        Assert.Throws<ArgumentException>(() => LogSumExp.OverRows([1f, 2f, 3f], 2, 2, 1f, new float[2]));
        Assert.Throws<ArgumentException>(() => LogSumExp.OverRows([1f], 1, 1, 1f, new float[2]));
        Assert.Throws<ArgumentOutOfRangeException>(() => LogSumExp.OverRows([1f], 1, 1, 0f, one));
        Assert.Throws<ArgumentException>(() => LogSumExp.OverRows([float.NaN], 1, 1, 1f, one));
        Assert.Throws<ArgumentException>(() => LogSumExp.OverRows([float.NegativeInfinity], 1, 1, 1f, one));
    }
}
