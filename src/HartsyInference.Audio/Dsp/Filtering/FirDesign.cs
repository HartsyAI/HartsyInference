// Transcribed and modified in part from MNE-Python 1.13.2 mne/filter.py (BSD-3-Clause); see NOTICE in this folder.
namespace HartsyInference.Audio.Dsp.Filtering;

/// <summary>Linear-phase FIR design by the window method, with automatic transition bands and lengths: high-pass, low-pass, band-pass and
/// multi-band stop (notch) kernels as a Hamming-window <c>firwin</c> design builds them. Frequencies are in Hz. The rules are those of
/// MNE-Python 1.13.2 (<c>create_filter</c>), so a recording filtered here matches one filtered there.</summary>
public static class FirDesign
{
    /// <summary>Window-length factor of a Hamming window (Ifeachor and Jervis): taps = factor / transition width in cycles per sample.</summary>
    private const double HammingLengthFactor = 3.3;

    /// <summary>Kernel of a zero-phase high-pass at <paramref name="cutoff"/> with the automatic transition band.</summary>
    public static double[] HighPass(double sampleRate, double cutoff) => BandKernel(sampleRate, cutoff, null);

    /// <summary>Kernel of a zero-phase low-pass at <paramref name="cutoff"/> with the automatic transition band.</summary>
    public static double[] LowPass(double sampleRate, double cutoff) => BandKernel(sampleRate, null, cutoff);

    /// <summary>Kernel of a zero-phase band-pass from <paramref name="low"/> to <paramref name="high"/> with automatic transition bands.</summary>
    public static double[] BandPass(double sampleRate, double low, double high)
    {
        if (low >= high)
        {
            throw new ArgumentException($"Band-pass needs low < high, got {low} and {high}.");
        }
        return BandKernel(sampleRate, low, high);
    }

    /// <summary>Kernel length in samples of a high-pass, a low-pass or a band-pass (give one or both cutoffs).</summary>
    public static int KernelLength(double sampleRate, double? highPassCutoff, double? lowPassCutoff)
    {
        Edges(sampleRate, highPassCutoff, lowPassCutoff, out double narrowest, out _, out _);
        return AutoLength(sampleRate, narrowest);
    }

    /// <summary>Kernel length in samples of <see cref="NotchBands"/> at <paramref name="sampleRate"/>, without designing it.</summary>
    public static int NotchKernelLength(double sampleRate, double transitionBandwidth = 1.0) =>
        Math.Max(AutoLength(sampleRate, transitionBandwidth / 2.0), 1);

    /// <summary>Kernel that stops a narrow band around each of <paramref name="centers"/>: each stop band is <c>center / 200</c> wide, with
    /// <paramref name="transitionBandwidth"/> of transition, split over both sides.</summary>
    public static double[] NotchBands(double sampleRate, IReadOnlyList<double> centers, double transitionBandwidth = 1.0)
    {
        ArgumentNullException.ThrowIfNull(centers);
        if (centers.Count == 0)
        {
            throw new ArgumentException("At least one notch frequency is needed.", nameof(centers));
        }
        double nyquist = sampleRate / 2.0;
        double half = transitionBandwidth / 2.0;
        int count = centers.Count;
        // Edges as the band-stop path builds them: pass edge = low, stop start = low + half, stop end = high - half, pass edge = high.
        double[] freq = new double[4 * count];
        double[] gain = new double[4 * count];
        for (int i = 0; i < count; i++)
        {
            double width = centers[i] / 200.0;
            double low = centers[i] - width / 2.0 - half;
            double high = centers[i] + width / 2.0 + half;
            if (low <= 0.0)
            {
                throw new ArgumentException($"Notch at {centers[i]} Hz reaches 0 Hz or below.");
            }
            if (high >= nyquist)
            {
                throw new ArgumentException($"Notch at {centers[i]} Hz reaches Nyquist ({nyquist} Hz).");
            }
            freq[i] = low;
            freq[count + i] = low + half;
            freq[2 * count + i] = high - half;
            freq[3 * count + i] = high;
            gain[i] = 1.0;
            gain[3 * count + i] = 1.0;
        }
        Array.Sort(freq, gain);
        List<double> f = [.. freq];
        List<double> g = [.. gain];
        if (f[0] != 0.0)
        {
            f.Insert(0, 0.0);
            g.Insert(0, 1.0);
        }
        if (f[^1] != nyquist)
        {
            f.Add(nyquist);
            g.Add(1.0);
        }
        for (int i = 2; i < g.Count; i++)
        {
            if (Math.Abs(g[i] - 2.0 * g[i - 1] + g[i - 2]) > 1.0)
            {
                throw new ArgumentException("Stop bands are not sufficiently separated.");
            }
        }
        return Construct(sampleRate, f.ToArray(), g.ToArray(), Math.Max(AutoLength(sampleRate, half), 1));
    }

    /// <summary>A Hamming-window low-pass kernel of <paramref name="taps"/> taps, cutoff given as a fraction of Nyquist, unit gain at DC.</summary>
    public static double[] WindowedSincLowPass(int taps, double cutoffOverNyquist)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(taps, 1);
        double alpha = 0.5 * (taps - 1);
        double[] window = HammingWindow(taps);
        double[] h = new double[taps];
        double sum = 0.0;
        for (int i = 0; i < taps; i++)
        {
            double m = i - alpha;
            h[i] = cutoffOverNyquist * Sinc(cutoffOverNyquist * m) * window[i];
            sum += h[i];
        }
        for (int i = 0; i < taps; i++)
        {
            h[i] /= sum;
        }
        return h;
    }

    private static double[] BandKernel(double sampleRate, double? low, double? high)
    {
        if (low is null && high is null)
        {
            throw new ArgumentException("A kernel needs a high-pass or a low-pass cutoff.");
        }
        double nyquist = sampleRate / 2.0;
        Edges(sampleRate, low, high, out double narrowest, out double lowStop, out double highStop);
        int length = AutoLength(sampleRate, narrowest);
        List<double> freq = [];
        List<double> gain = [];
        if (low is double lo && high is double hi)
        {
            freq.AddRange([lowStop, lo, hi, highStop]);
            gain.AddRange([0.0, 1.0, 1.0, 0.0]);
            if (highStop != nyquist)
            {
                freq.Add(nyquist);
                gain.Add(0.0);
            }
            if (lowStop != 0.0)
            {
                freq.Insert(0, 0.0);
                gain.Insert(0, 0.0);
            }
        }
        else if (high is double hiOnly)
        {
            freq.AddRange([0.0, hiOnly, highStop]);
            gain.AddRange([1.0, 1.0, 0.0]);
            if (highStop != nyquist)
            {
                freq.Add(nyquist);
                gain.Add(0.0);
            }
        }
        else
        {
            freq.AddRange([lowStop, low!.Value, nyquist]);
            gain.AddRange([0.0, 1.0, 1.0]);
            if (lowStop != 0.0)
            {
                freq.Insert(0, 0.0);
                gain.Insert(0, 0.0);
            }
        }
        return Construct(sampleRate, freq.ToArray(), gain.ToArray(), length);
    }

    /// <summary>The transition bands of a high-pass, a low-pass or both: the narrowest of them and where each stop band starts.</summary>
    private static void Edges(double sampleRate, double? low, double? high, out double narrowest, out double lowStop, out double highStop)
    {
        if (low is null && high is null)
        {
            throw new ArgumentException("A kernel needs a high-pass or a low-pass cutoff.");
        }
        double nyquist = sampleRate / 2.0;
        double lowTransition = 0.0;
        double highTransition = 0.0;
        lowStop = 0.0;
        highStop = 0.0;
        if (low is double l)
        {
            if (l <= 0.0)
            {
                throw new ArgumentException($"High-pass frequency {l} must be greater than zero.");
            }
            lowTransition = Math.Min(Math.Max(0.25 * l, 2.0), l);
            lowStop = l - lowTransition;
        }
        if (high is double h)
        {
            if (h >= nyquist)
            {
                throw new ArgumentException($"Low-pass frequency {h} must be below Nyquist ({nyquist}).");
            }
            highTransition = Math.Min(Math.Max(0.25 * h, 2.0), nyquist - h);
            highStop = h + highTransition;
        }
        narrowest = Math.Min(low is null ? double.PositiveInfinity : lowTransition,
            high is null ? double.PositiveInfinity : highTransition);
    }

    private static int AutoLength(double sampleRate, double narrowestTransition)
    {
        double seconds = HammingLengthFactor / narrowestTransition;
        // Capped so that a tiny transition or a huge rate gives a length the caller can compare, not an overflowed int.
        int length = (int)Math.Clamp(Math.Ceiling(seconds * 1.0 * sampleRate), 1.0, 1 << 30);
        length += (length - 1) % 2;
        return length;
    }

    private static double[] Construct(double sampleRate, double[] freq, double[] gain, int length)
    {
        double nyquist = sampleRate / 2.0;
        double[] normalized = new double[freq.Length];
        for (int i = 0; i < freq.Length; i++)
        {
            normalized[i] = freq[i] / nyquist;
        }
        if (normalized[0] != 0.0 || normalized[^1] != 1.0)
        {
            throw new ArgumentException($"Frequencies must start at 0 and end at Nyquist ({nyquist} Hz).");
        }
        if (length % 2 == 0)
        {
            throw new ArgumentException($"Zero-phase kernels need an odd length, got {length}.");
        }
        return Firwin(length, normalized, gain);
    }

    private static double[] Firwin(int length, double[] freq, double[] gain)
    {
        double[] h = new double[length];
        double previousFreq = freq[^1];
        double previousGain = gain[^1];
        if (gain[^1] == 1.0)
        {
            h[length / 2] = 1.0;
        }
        for (int i = freq.Length - 2; i >= 0; i--)
        {
            double thisFreq = freq[i];
            double thisGain = gain[i];
            if (thisGain != previousGain)
            {
                double transition = (previousFreq - thisFreq) / 2.0;
                int thisLength = (int)Math.Round(HammingLengthFactor / transition, MidpointRounding.ToEven);
                thisLength += 1 - thisLength % 2;
                if (thisLength > length)
                {
                    throw new ArgumentException($"The kernel length {length} is too short for a transition that needs {thisLength} samples.");
                }
                double[] lowPass = WindowedSincLowPass(thisLength, (previousFreq + thisFreq) / 2.0);
                int offset = (length - thisLength) / 2;
                double sign = thisGain == 0.0 ? -1.0 : 1.0;
                for (int k = 0; k < thisLength; k++)
                {
                    h[offset + k] += sign * lowPass[k];
                }
            }
            previousGain = thisGain;
            previousFreq = thisFreq;
        }
        return h;
    }

    private static double[] HammingWindow(int taps)
    {
        double[] w = new double[taps];
        if (taps == 1)
        {
            w[0] = 1.0;
            return w;
        }
        double step = 2.0 * Math.PI / (taps - 1);
        for (int n = 0; n < taps; n++)
        {
            double factor = n == taps - 1 ? Math.PI : n * step - Math.PI;
            w[n] = 0.0 + 0.54 * Math.Cos(0.0 * factor) + 0.46 * Math.Cos(factor);
        }
        return w;
    }

    private static double Sinc(double x)
    {
        double y = Math.PI * (x == 0.0 ? 1.0e-20 : x);
        return Math.Sin(y) / y;
    }
}
