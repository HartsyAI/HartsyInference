// Transcribed and modified in part from MNE-Python 1.13.2 mne/filter.py and mne/cuda.py (BSD-3-Clause); see NOTICE in this folder.
using HartsyInference.Audio.Preprocessing;

namespace HartsyInference.Audio.Dsp.Filtering;

/// <summary>Zero-phase FIR filtering of a long signal by FFT overlap-add, with the edges extended by <see cref="EdgePadding.ReflectLimited"/>
/// so the filter's ramp-up does not leak into the recording. One pass of a symmetric kernel: the output is the input convolved with the
/// kernel and re-centred, so nothing shifts in time.</summary>
public static class ZeroPhaseFirFilter
{
    /// <summary>Filters <paramref name="signal"/> with the odd-length symmetric <paramref name="kernel"/> and returns a new array.</summary>
    public static double[] Apply(ReadOnlySpan<double> signal, double[] kernel)
    {
        ArgumentNullException.ThrowIfNull(kernel);
        if (kernel.Length % 2 == 0)
        {
            throw new ArgumentException("A zero-phase kernel must have an odd length.", nameof(kernel));
        }
        if (kernel.Length == 1)
        {
            double[] scaled = new double[signal.Length];
            for (int i = 0; i < scaled.Length; i++)
            {
                scaled[i] = signal[i] * kernel[0];
            }
            return scaled;
        }
        int nEdge = Math.Max(Math.Min(kernel.Length, signal.Length) - 1, 0);
        double[] extended = EdgePadding.ReflectLimited(signal, nEdge, nEdge);
        int total = extended.Length;
        int nFft = ChooseFftLength(kernel.Length, total);
        int segment = nFft - kernel.Length + 1;
        int segments = (int)Math.Ceiling(total / (double)segment);
        int shift = (kernel.Length - 1) / 2 + nEdge;

        double[] kernelRe = new double[nFft];
        double[] kernelIm = new double[nFft];
        Array.Copy(kernel, kernelRe, kernel.Length);
        DoubleFft.Forward(kernelRe, kernelIm);

        double[] filtered = new double[total];
        double[] re = new double[nFft];
        double[] im = new double[nFft];
        for (int s = 0; s < segments; s++)
        {
            int start = s * segment;
            int count = Math.Min(segment, total - start);
            Array.Clear(re);
            Array.Clear(im);
            Array.Copy(extended, start, re, 0, count);
            DoubleFft.Forward(re, im);
            for (int k = 0; k < nFft; k++)
            {
                double r = re[k] * kernelRe[k] - im[k] * kernelIm[k];
                im[k] = re[k] * kernelIm[k] + im[k] * kernelRe[k];
                re[k] = r;
            }
            DoubleFft.Inverse(re, im);
            int startFilt = Math.Max(0, start - shift);
            int stopFilt = Math.Min(start - shift + nFft, total);
            int startProd = Math.Max(0, shift - start);
            for (int i = 0; i < stopFilt - startFilt; i++)
            {
                filtered[startFilt + i] += re[startProd + i];
            }
        }
        double[] output = new double[signal.Length];
        Array.Copy(filtered, output, signal.Length);
        return output;
    }

    private static int ChooseFftLength(int kernelLength, int total)
    {
        int minFft = 2 * kernelLength - 1;
        if (total < minFft)
        {
            return NextFastLength(minFft);
        }
        int low = (int)Math.Ceiling(Math.Log2(minFft));
        int high = (int)Math.Ceiling(Math.Log2(total));
        int best = 1 << low;
        double bestCost = double.PositiveInfinity;
        for (int p = low; p <= high; p++)
        {
            double n = 1L << p;
            double cost = Math.Ceiling(total / (n - kernelLength + 1)) * n * (Math.Log2(n) + 1) + 4e-5 * n * total;
            if (cost < bestCost)
            {
                bestCost = cost;
                best = 1 << p;
            }
        }
        return best;
    }

    private static int NextFastLength(int target)
    {
        int n = target;
        while (true)
        {
            int m = n;
            foreach (int factor in new[] { 2, 3, 5 })
            {
                while (m % factor == 0)
                {
                    m /= factor;
                }
            }
            if (m == 1)
            {
                return n;
            }
            n++;
        }
    }
}
