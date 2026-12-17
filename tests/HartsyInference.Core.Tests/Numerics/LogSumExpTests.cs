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

    [Fact]
    public void LogSoftmaxInPlace_ExponentiatesToOne_AndMatchesTheClosedForm()
    {
        float[] row = [1f, -2f, 3f, 0.5f];
        double expected = Math.Log(Math.Exp(1) + Math.Exp(-2) + Math.Exp(3) + Math.Exp(0.5));
        float[] copy = [.. row];

        LogSumExp.LogSoftmaxInPlace(copy);

        Assert.Equal(1.0, copy.Sum(v => Math.Exp(v)), 5);
        for (int i = 0; i < row.Length; i++)
        {
            Assert.Equal(row[i] - expected, copy[i], 5);
        }
    }

    [Fact]
    public void LogSoftmaxInPlace_LargeValuesStayFinite_MaskedEntriesStayNegativeInfinity_AndAnEmptyRowIsLeftAlone()
    {
        float[] large = [1000f, 1000f];
        LogSumExp.LogSoftmaxInPlace(large);
        // The row's maximum is 1000, where a float step is 6e-5: three decimals is what float arithmetic holds.
        Assert.Equal(-Math.Log(2), large[0], 3);

        float[] masked = [float.NegativeInfinity, 0f, 0f];
        LogSumExp.LogSoftmaxInPlace(masked);
        Assert.True(float.IsNegativeInfinity(masked[0]));
        Assert.Equal(-Math.Log(2), masked[1], 5);

        LogSumExp.LogSoftmaxInPlace([]);
    }

    /// <summary>The method as <c>BeamSearch</c> had it before it moved here (private, <c>MathF.Exp</c> summed in double): the moved one must give the same bits.</summary>
    private static void FormerBeamSearchLogSoftmax(Span<float> row)
    {
        float max = float.NegativeInfinity;
        foreach (float v in row) max = MathF.Max(max, v);
        double sum = 0;
        foreach (float v in row) sum += MathF.Exp(v - max);
        float lse = max + (float)Math.Log(sum);
        for (int v = 0; v < row.Length; v++) row[v] -= lse;
    }

    [Fact]
    public void LogSoftmaxInPlace_IsBitIdenticalToTheMethodBeamSearchHadBeforeItMoved()
    {
        Random random = new(5);
        foreach (int width in new[] { 1, 2, 7, 96, 1000, 51865 })
        {
            float[] row = new float[width];
            for (int i = 0; i < width; i++) row[i] = (float)(random.NextDouble() * 40 - 20);
            if (width > 3) row[2] = float.NegativeInfinity;
            float[] expected = [.. row];
            FormerBeamSearchLogSoftmax(expected);
            float[] actual = [.. row];

            LogSumExp.LogSoftmaxInPlace(actual);

            for (int i = 0; i < width; i++) Assert.Equal(BitConverter.SingleToInt32Bits(expected[i]), BitConverter.SingleToInt32Bits(actual[i]));
        }
    }
}
