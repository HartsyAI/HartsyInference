namespace HartsyInference.Core.Numerics;

/// <summary>Quantiles of a sample with linear interpolation between the two nearest ranks, the default of numpy and torch.</summary>
public static class SampleQuantile
{
    /// <summary>The quantile of values that are already in ascending order.</summary>
    /// <param name="fraction">0 for the smallest value, 1 for the largest.</param>
    public static double OfSorted(ReadOnlySpan<float> sorted, double fraction)
    {
        if (sorted.IsEmpty) throw new ArgumentException("A quantile needs at least one value.", nameof(sorted));
        if (!(fraction >= 0 && fraction <= 1))
            throw new ArgumentOutOfRangeException(nameof(fraction), fraction, "The fraction lies between 0 and 1.");
        double position = fraction * (sorted.Length - 1);
        int below = (int)Math.Floor(position);
        int above = Math.Min(below + 1, sorted.Length - 1);
        return sorted[below] + (sorted[above] - (double)sorted[below]) * (position - below);
    }
}
