// Transcribed and modified in part from MNE-Python 1.13.2 mne/cuda.py _smart_pad (BSD-3-Clause); see NOTICE in this folder.
namespace HartsyInference.Audio.Dsp.Filtering;

/// <summary>Edge extension of a signal before filtering or resampling.</summary>
public static class EdgePadding
{
    /// <summary>Odd reflection about the end points (<c>2·x[0] − x[k]</c>), limited to what the signal holds: where the pad is longer than the
    /// signal, the remainder is zeros outside the reflection.</summary>
    public static double[] ReflectLimited(ReadOnlySpan<double> x, int left, int right)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(left);
        ArgumentOutOfRangeException.ThrowIfNegative(right);
        int n = x.Length;
        if (left == 0 && right == 0)
        {
            return x.ToArray();
        }
        if (n == 0)
        {
            throw new ArgumentException("An empty signal cannot be padded.", nameof(x));
        }
        int leftZeros = Math.Max(left - n + 1, 0);
        int rightZeros = Math.Max(right - n + 1, 0);
        int leftReflect = Math.Min(left, n - 1);
        int rightReflect = Math.Min(right, n - 1);
        double[] output = new double[leftZeros + leftReflect + n + rightReflect + rightZeros];
        int at = leftZeros;
        for (int k = leftReflect; k >= 1; k--)
        {
            output[at++] = 2.0 * x[0] - x[k];
        }
        x.CopyTo(output.AsSpan(at, n));
        at += n;
        for (int j = 1; j <= rightReflect; j++)
        {
            output[at++] = 2.0 * x[n - 1] - x[n - 1 - j];
        }
        return output;
    }
}
