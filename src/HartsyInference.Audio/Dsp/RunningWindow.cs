namespace HartsyInference.Audio.Dsp;

/// <summary>Mean, smallest and largest value in an odd window that moves over a sequence. Past an end the sequence is mirrored with its edge
/// value repeated (<c>c b a | a b c | c b a</c>), as scipy's one-dimensional filters do by default.</summary>
public static class RunningWindow
{
    /// <summary>Writes the mean of the <paramref name="width"/> values centred on each place.</summary>
    public static void Mean(ReadOnlySpan<double> source, Span<double> target, int width)
    {
        int half = Check(source.Length, target.Length, width);
        for (int i = 0; i < source.Length; i++)
        {
            double sum = 0;
            for (int k = i - half; k <= i + half; k++) sum += source[Mirror(k, source.Length)];
            target[i] = sum / width;
        }
    }

    /// <summary>Writes the mean of the <paramref name="width"/> values centred on each place.</summary>
    public static void Mean(ReadOnlySpan<float> source, Span<float> target, int width)
    {
        int half = Check(source.Length, target.Length, width);
        float scale = 1f / width;
        int inner = Math.Max(half, source.Length - half);
        for (int i = 0; i < source.Length; i++)
        {
            float sum = 0;
            if (i >= half && i < inner)
            {
                foreach (float value in source.Slice(i - half, width)) sum += value;
            }
            else
            {
                for (int k = i - half; k <= i + half; k++) sum += source[Mirror(k, source.Length)];
            }
            target[i] = sum * scale;
        }
    }

    /// <summary>Writes the smallest of the <paramref name="width"/> values centred on each place.</summary>
    public static void Min(ReadOnlySpan<double> source, Span<double> target, int width) => Extreme(source, target, width, -1);

    /// <summary>Writes the largest of the <paramref name="width"/> values centred on each place.</summary>
    public static void Max(ReadOnlySpan<double> source, Span<double> target, int width) => Extreme(source, target, width, 1);

    /// <summary>The place inside a sequence of <paramref name="length"/> values that stands for an index past one of its ends.</summary>
    public static int Mirror(int index, int length)
    {
        while (index < 0 || index >= length) index = index < 0 ? -1 - index : 2 * length - 1 - index;
        return index;
    }

    private static void Extreme(ReadOnlySpan<double> source, Span<double> target, int width, int sign)
    {
        int half = Check(source.Length, target.Length, width);
        for (int i = 0; i < source.Length; i++)
        {
            // The mirrored values repeat ones that lie in the window already.
            double best = source[i];
            for (int k = Math.Max(0, i - half); k <= Math.Min(source.Length - 1, i + half); k++)
                if (sign * source[k] > sign * best) best = source[k];
            target[i] = best;
        }
    }

    private static int Check(int source, int target, int width)
    {
        if (width < 1 || (width & 1) == 0) throw new ArgumentOutOfRangeException(nameof(width), width, "The window must be odd and at least 1.");
        if (target < source) throw new ArgumentException($"The target holds {target} of {source} values.", nameof(target));
        return width / 2;
    }
}
