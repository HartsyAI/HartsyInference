namespace HartsyInference.LLM.Models.Dexter1;

/// <summary>Which recorded rows and frames a step reads: the history rows spaced on the control grid, and the pair of frames the vision
/// tower sees.</summary>
public static class DexterEpisodeTiming
{
    /// <summary>The source-frame index of control step <paramref name="controlIndex"/>, rounded half to even as Python's <c>round</c> does.</summary>
    public static int NativeFrame(int controlIndex, int nativeFps, int controlHz) =>
        (int)Math.Round((double)(controlIndex * nativeFps) / controlHz, MidpointRounding.ToEven);

    /// <summary>The offsets, in source frames before the newest, of the <paramref name="observationHistory"/> history rows taken every
    /// <paramref name="historyStride"/> control steps.</summary>
    public static int[] NativeOffsets(int observationHistory, int historyStride, int nativeFps, int controlHz)
    {
        int[] offsets = new int[observationHistory];
        for (int h = 0; h < observationHistory; h++)
        {
            offsets[h] = NativeFrame(-(observationHistory - 1 - h) * historyStride, nativeFps, controlHz);
        }
        return offsets;
    }

    /// <summary>The rows <paramref name="end"/> plus each offset, held to <c>0..end</c>.</summary>
    public static int[] HistoryRows(int end, IReadOnlyList<int> offsets)
    {
        int[] rows = new int[offsets.Count];
        for (int i = 0; i < rows.Length; i++)
        {
            rows[i] = Math.Min(Math.Max(end + offsets[i], 0), end);
        }
        return rows;
    }

    /// <summary>The two slots of <paramref name="times"/> whose frames the tower reads: the newest, and the last one at least
    /// <paramref name="strideMs"/> before it (the newest again when none is).</summary>
    public static (int Earlier, int Newest) InputFrameSlots(IReadOnlyList<double> times, int strideMs)
    {
        if (times.Count == 0)
        {
            throw new ArgumentException("At least one time is needed.", nameof(times));
        }
        int newest = times.Count - 1;
        double limit = times[newest] - (strideMs / 1000.0) + DexterClickPlacement.TimeEpsilonSeconds;
        int earlier = RightmostAtMost(times, limit) - 1;
        return (earlier >= 0 ? earlier : newest, newest);
    }

    /// <summary>Python's <c>bisect_right</c>: the index after the last value that is at most <paramref name="limit"/> in a sorted list.</summary>
    internal static int RightmostAtMost<T>(IReadOnlyList<T> sorted, T limit) where T : IComparable<T>
    {
        int low = 0, high = sorted.Count;
        while (low < high)
        {
            int mid = (low + high) / 2;
            if (limit.CompareTo(sorted[mid]) < 0)
            {
                high = mid;
            }
            else
            {
                low = mid + 1;
            }
        }
        return low;
    }

    /// <summary>Python's <c>bisect_left</c>: the index of the first value that is at least <paramref name="target"/>.</summary>
    internal static int LeftmostAtLeast<T>(IReadOnlyList<T> sorted, T target) where T : IComparable<T>
    {
        int low = 0, high = sorted.Count;
        while (low < high)
        {
            int mid = (low + high) / 2;
            if (sorted[mid].CompareTo(target) < 0)
            {
                low = mid + 1;
            }
            else
            {
                high = mid;
            }
        }
        return low;
    }
}
