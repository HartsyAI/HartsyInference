using HartsyInference.Core.Numerics;

namespace HartsyInference.LLM.Models.Dexter1;

/// <summary>The time markers between the history rows: <c>&lt;12.34 seconds&gt;</c>, written as Python's <c>"{:.2f}"</c> writes them.</summary>
public static class DexterTimestamp
{
    /// <summary>Seconds since the first history row, in float32 as the reference computes them: the newest row's time is taken off every
    /// row first and the first row's value off again.</summary>
    public static float[] Relative(IReadOnlyList<double> rowTimes)
    {
        ArgumentNullException.ThrowIfNull(rowTimes);
        if (rowTimes.Count == 0)
        {
            throw new ArgumentException("A history needs at least one row time.", nameof(rowTimes));
        }
        double newest = (float)rowTimes[rowTimes.Count - 1];
        float[] delta = new float[rowTimes.Count];
        for (int i = 0; i < delta.Length; i++)
        {
            delta[i] = (float)((float)rowTimes[i] - newest);
        }
        float[] relative = new float[delta.Length];
        for (int i = 0; i < delta.Length; i++)
        {
            relative[i] = delta[i] - delta[0];
        }
        return relative;
    }

    /// <summary>The marker text for <paramref name="seconds"/>: two decimals, a tie rounded to the even digit.</summary>
    public static string Format(double seconds)
    {
        if (!double.IsFinite(seconds) || seconds < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(seconds), seconds, "A marker time is finite and not negative.");
        }
        return $"<{FixedDecimal.Format(seconds, 2)} seconds>";
    }
}
