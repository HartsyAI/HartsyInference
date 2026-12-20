using HartsyInference.Audio.Dsp;
using Xunit;

namespace HartsyInference.Audio.Tests.Dsp;

/// <summary>The running filters against values worked out by hand, with the ends mirrored and the edge value repeated.</summary>
public sealed class RunningWindowTests
{
    private static readonly double[] Values = [3, 0, 6, 9, 0, 3];

    [Fact]
    public void Mean_MirrorsTheEnds()
    {
        double[] mean = new double[6];
        RunningWindow.Mean(Values, mean, 3);
        Assert.Equal([2, 3, 5, 5, 4, 2], mean);
        float[] narrow = new float[6];
        RunningWindow.Mean([.. Values.Select(value => (float)value)], narrow, 3);
        for (int i = 0; i < narrow.Length; i++) Assert.Equal(mean[i], narrow[i], 1e-5);
    }

    [Fact]
    public void AWindowWiderThanTheSequence_StillMirrors()
    {
        // Five places around the first of two values: b a | a b | b.
        double[] mean = new double[2];
        RunningWindow.Mean([5, 10], mean, 5);
        Assert.Equal([8, 7], mean);
        float[] narrow = new float[2];
        RunningWindow.Mean([5f, 10f], narrow, 5);
        Assert.Equal([8f, 7f], narrow);
    }

    [Fact]
    public void MinAndMax_TakeTheWindowsExtremes()
    {
        double[] low = new double[6], high = new double[6];
        RunningWindow.Min(Values, low, 3);
        RunningWindow.Max(Values, high, 3);
        Assert.Equal([0, 0, 0, 0, 0, 0], low);
        Assert.Equal([3, 6, 9, 9, 9, 3], high);
    }

    [Fact]
    public void AnEvenWindow_IsRefused() =>
        Assert.Throws<ArgumentOutOfRangeException>(() => RunningWindow.Mean(Values, new double[6], 4));
}
