// Transcribed and modified in part from MNE-Python 1.13.2 mne/filter.py resample and mne/cuda.py _fft_resample (BSD-3-Clause); see NOTICE in this folder.
using HartsyInference.Audio.Preprocessing;

namespace HartsyInference.Audio.Dsp.Filtering;

/// <summary>Resampling by truncating or zero-extending the spectrum (a boxcar window in frequency), on a signal padded at both ends with
/// <see cref="EdgePadding.ReflectLimited"/> to a power-of-two length. Exact for band-limited signals; the usual choice for recordings whose
/// rate is not an integer multiple of the target.</summary>
public static class FourierResampler
{
    /// <summary>Output length for <paramref name="inputLength"/> samples at <paramref name="inputRate"/> resampled to <paramref name="outputRate"/>.</summary>
    public static int OutputLength(int inputLength, double inputRate, double outputRate) =>
        Math.Max((int)Math.Round(outputRate / inputRate * inputLength, MidpointRounding.ToEven), 1);

    /// <summary>Resamples <paramref name="x"/> from <paramref name="inputRate"/> to <paramref name="outputRate"/>.</summary>
    public static double[] Resample(ReadOnlySpan<double> x, double inputRate, double outputRate)
    {
        if (inputRate <= 0.0 || outputRate <= 0.0)
        {
            throw new ArgumentOutOfRangeException(nameof(inputRate), "Rates must be positive.");
        }
        if (x.Length == 0)
        {
            throw new ArgumentException("An empty signal cannot be resampled.", nameof(x));
        }
        double ratio = outputRate / inputRate;
        int finalLength = OutputLength(x.Length, inputRate, outputRate);
        int minAdd = Math.Min(x.Length / 8, 100) * 2;
        int padTotal = (1 << (int)Math.Ceiling(Math.Log2(x.Length + minAdd))) - x.Length;
        int padLeft = padTotal / 2;
        int padRight = padLeft + padTotal % 2;
        int paddedLength = x.Length + padLeft + padRight;
        int newLength = Math.Max((int)Math.Round(ratio * paddedLength, MidpointRounding.ToEven), 1);
        int removeLeft = (int)Math.Round(ratio * padLeft, MidpointRounding.ToEven);
        int removeRight = newLength - finalLength - removeLeft;

        double[] padded = EdgePadding.ReflectLimited(x, padLeft, padRight);
        double[] re = padded;
        double[] im = new double[paddedLength];
        DoubleFft.Forward(re, im);

        bool shorter = newLength < paddedLength;
        int useLength = shorter ? newLength : paddedLength;
        if (useLength % 2 == 0)
        {
            int nyquist = useLength / 2;
            double factor = shorter ? 2.0 : 0.5;
            re[nyquist] *= factor;
            im[nyquist] *= factor;
        }
        double gain = (double)newLength / paddedLength;
        double[] outRe = new double[newLength];
        double[] outIm = new double[newLength];
        int halfBins = paddedLength / 2 + 1;
        int outBins = newLength / 2 + 1;
        for (int k = 0; k < outBins; k++)
        {
            if (k >= halfBins)
            {
                break;
            }
            double r = re[k] * gain;
            double i = im[k] * gain;
            if (k == 0 || (newLength % 2 == 0 && k == newLength / 2))
            {
                i = 0.0;
            }
            outRe[k] = r;
            outIm[k] = i;
            if (k != 0 && newLength - k != k)
            {
                outRe[newLength - k] = r;
                outIm[newLength - k] = -i;
            }
        }
        DoubleFft.Inverse(outRe, outIm);
        double[] result = new double[outRe.Length - removeLeft - removeRight];
        Array.Copy(outRe, removeLeft, result, 0, result.Length);
        return result;
    }
}
