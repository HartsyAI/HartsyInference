namespace HartsyInference.Audio.Notation;

/// <summary>The note lengths a strict reader takes as one ABC length token, and the split of any other length into them.</summary>
public static class AbcDurations
{
    /// <summary>Length multipliers the dialect accepts after a note or rest, in ascending order.</summary>
    public static readonly IReadOnlyList<int> Supported = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48];

    private static readonly int[] _descending = [48, 32, 24, 16, 12, 8, 6, 4, 3, 2, 1];

    /// <summary>Whether a length multiplier is one of <see cref="Supported"/>.</summary>
    public static bool IsSupported(long units) => units is 1 or 2 or 3 or 4 or 6 or 8 or 12 or 16 or 24 or 32 or 48;

    /// <summary>Splits a length into supported values, largest first.</summary>
    /// <param name="maxParts">Refuses a length that needs more values than this, before any is added.</param>
    /// <returns>False when the length is not positive or needs more than <paramref name="maxParts"/> values.</returns>
    public static bool TrySplit(long units, List<int> parts, int maxParts = int.MaxValue)
    {
        if (units <= 0 || units / 48 > maxParts) return false;
        long left = units;
        foreach (int part in _descending)
        {
            while (left >= part)
            {
                parts.Add(part);
                left -= part;
            }
        }
        return true;
    }
}
