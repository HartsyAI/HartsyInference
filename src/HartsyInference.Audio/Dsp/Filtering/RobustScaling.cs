// Transcribed and modified in part from scikit-learn 1.9.1 sklearn/preprocessing/_data.py RobustScaler (BSD-3-Clause); see NOTICE in this folder.
namespace HartsyInference.Audio.Dsp.Filtering;

/// <summary>Per-channel robust scaling: subtract the median, divide by the interquartile range (25th to 75th percentile, linear
/// interpolation). A range of about zero counts as 1, so a flat channel stays flat instead of dividing by zero.</summary>
public static class RobustScaling
{
    private const double Epsilon = 2.220446049250313e-16;

    /// <summary>Median and scale of <paramref name="x"/>; the scale is replaced by 1 where the range is below <c>10·ε</c> of float64.</summary>
    public static (double Center, double Scale) Fit(ReadOnlySpan<double> x)
    {
        if (x.Length == 0)
        {
            throw new ArgumentException("An empty channel has no scale.", nameof(x));
        }
        double[] sorted = x.ToArray();
        Array.Sort(sorted);
        double center = Median(sorted);
        double scale = Percentile(sorted, 75.0) - Percentile(sorted, 25.0);
        if (scale < 10.0 * Epsilon)
        {
            scale = 1.0;
        }
        return (center, scale);
    }

    /// <summary>Scales each row of <paramref name="channels"/> in place by its own median and range; returns the fitted pairs.</summary>
    public static (double Center, double Scale)[] FitAndApply(double[][] channels)
    {
        ArgumentNullException.ThrowIfNull(channels);
        (double Center, double Scale)[] fitted = new (double, double)[channels.Length];
        for (int c = 0; c < channels.Length; c++)
        {
            fitted[c] = Fit(channels[c]);
            double[] row = channels[c];
            for (int i = 0; i < row.Length; i++)
            {
                row[i] = (row[i] - fitted[c].Center) / fitted[c].Scale;
            }
        }
        return fitted;
    }

    private static double Median(double[] sorted)
    {
        int mid = sorted.Length / 2;
        return sorted.Length % 2 == 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2.0;
    }

    private static double Percentile(double[] sorted, double percent)
    {
        double virtualIndex = (sorted.Length - 1) * (percent / 100.0);
        int previous = (int)Math.Floor(virtualIndex);
        int next = Math.Min(previous + 1, sorted.Length - 1);
        double gamma = virtualIndex - previous;
        double a = sorted[previous];
        double b = sorted[next];
        double diff = b - a;
        double lerp = a + diff * gamma;
        if (gamma >= 0.5)
        {
            lerp = b - diff * (1.0 - gamma);
        }
        return lerp;
    }
}
