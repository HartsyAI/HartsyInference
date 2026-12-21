namespace HartsyInference.Core.Numerics;

/// <summary>Weighted least-squares fit of a curve that never falls, by pooling adjacent violators.</summary>
public static class IsotonicRegression
{
    /// <summary>Replaces <paramref name="values"/> with the closest sequence that never falls.</summary>
    /// <param name="weights">How much each value counts; not negative, as many as there are values.</param>
    public static void FitIncreasing(Span<double> values, ReadOnlySpan<double> weights)
    {
        if (weights.Length != values.Length)
            throw new ArgumentException($"{values.Length} values need as many weights; got {weights.Length}.", nameof(weights));
        double[] level = new double[values.Length], mass = new double[values.Length];
        int[] count = new int[values.Length];
        int pools = 0;
        for (int i = 0; i < values.Length; i++)
        {
            (level[pools], mass[pools], count[pools]) = (values[i], weights[i], 1);
            pools++;
            while (pools > 1 && level[pools - 2] > level[pools - 1])
            {
                double total = mass[pools - 2] + mass[pools - 1];
                // Two pools without weight say nothing about their level; their plain mean keeps the curve finite.
                level[pools - 2] = total > 0
                    ? (level[pools - 2] * mass[pools - 2] + level[pools - 1] * mass[pools - 1]) / total
                    : (level[pools - 2] + level[pools - 1]) / 2;
                mass[pools - 2] = total;
                count[pools - 2] += count[pools - 1];
                pools--;
            }
        }
        int at = 0;
        for (int pool = 0; pool < pools; pool++)
        {
            values.Slice(at, count[pool]).Fill(level[pool]);
            at += count[pool];
        }
    }
}
