// Follows MNE-Python 1.13.2 mne/filter.py notch_filter and filter (BSD-3-Clause); see NOTICE in this folder.
namespace HartsyInference.Audio.Dsp.Filtering;

/// <summary>Cleans a whole multichannel recording the way brain-signal pipelines do before windowing: notch at the mains frequencies and
/// their harmonics, band-pass, resample, robust per-channel scaling. The scale is fitted on the full recording, not on a window, so
/// callers filter once and cut windows afterwards with <see cref="Window"/>.</summary>
public static class RecordingFilter
{
    private const double MaxHarmonicHz = 301.0;

    /// <summary>The lowest mains frequency accepted as a notch base; a smaller one would list hundreds of harmonics (and 0 never ends).</summary>
    private const double MinNotchBaseHz = 1.0;
    private const double NoOpRelativeTolerance = 1e-6;

    /// <summary>Most channels filtered at once; each holds a few copies of its signal, so the bound is memory more than it is cores.</summary>
    private const int MaxParallelChannels = 8;

    /// <summary>The highest sample rate accepted, input or target: its kernels, which grow with the rate, stay far below <see cref="MaxKernelTaps"/> for the
    /// transition bands brain-signal pipelines use (0.1 Hz at 100 kHz is 3.3 million taps; MEG and iEEG amplifiers stop at 30 kHz).</summary>
    public const double MaxSampleRateHz = 100_000;

    /// <summary>The longest filter kernel designed; a longer one is refused before anything is filtered.</summary>
    public const int MaxKernelTaps = 1 << 22;

    /// <summary>The most samples (channels times the longer of input and output) one call handles: 2^30 doubles, 8 GiB.</summary>
    public const long MaxValues = 1L << 30;

    /// <summary>Checks the sizes of a call, with arithmetic only, before any signal is touched: rates, kernel lengths and value count. Returns the number of
    /// samples per channel the result will hold.</summary>
    /// <exception cref="ArgumentException">A rate is not finite, positive and at most <see cref="MaxSampleRateHz"/>, a kernel is longer than
    /// <see cref="MaxKernelTaps"/>, or the call would handle more than <see cref="MaxValues"/> values.</exception>
    public static int PlanOutputSamples(int channelCount, int samples, double sampleRate, RecordingFilterConfig config)
    {
        ArgumentNullException.ThrowIfNull(config);
        if (!double.IsFinite(sampleRate) || sampleRate <= 0 || !double.IsFinite(config.TargetRate) || config.TargetRate <= 0)
        {
            throw new ArgumentException($"The sample rate ({sampleRate}) and the target rate ({config.TargetRate}) must be finite and positive.", nameof(config));
        }
        if (sampleRate > MaxSampleRateHz || config.TargetRate > MaxSampleRateHz)
        {
            throw new ArgumentException($"The sample rate ({sampleRate} Hz) and the target rate ({config.TargetRate} Hz) may be at most {MaxSampleRateHz:N0} Hz.", nameof(config));
        }
        double nyquist = sampleRate / 2.0;
        List<double> notches = NotchFrequencies(config.NotchBase, nyquist);
        if (notches.Count > 0 && FirDesign.NotchKernelLength(sampleRate) > MaxKernelTaps)
        {
            throw new ArgumentException($"The notch kernel at {sampleRate} Hz is longer than {MaxKernelTaps:N0} taps.", nameof(config));
        }
        if (config.HighPassHz is double highPass && highPass > 0 && highPass < nyquist && FirDesign.KernelLength(sampleRate, highPass, null) > MaxKernelTaps)
        {
            throw new ArgumentException($"The high-pass at {highPass} Hz and {sampleRate} Hz needs a kernel longer than {MaxKernelTaps:N0} taps.", nameof(config));
        }
        if (config.LowPassHz is double lowPass && lowPass > 0 && lowPass < nyquist && FirDesign.KernelLength(sampleRate, null, lowPass) > MaxKernelTaps)
        {
            throw new ArgumentException($"The low-pass at {lowPass} Hz and {sampleRate} Hz needs a kernel longer than {MaxKernelTaps:N0} taps.", nameof(config));
        }
        bool resamples = Math.Abs(config.TargetRate - sampleRate) >= NoOpRelativeTolerance * Math.Max(config.TargetRate, sampleRate);
        double outputExact = resamples ? Math.Round(config.TargetRate / sampleRate * samples, MidpointRounding.ToEven) : samples;
        double handled = (double)channelCount * Math.Max(samples, outputExact);
        if (handled > MaxValues)
        {
            throw new ArgumentException($"{channelCount} channels of {samples} samples at {sampleRate} Hz ({handled:N0} values handled) are more than the limit of {MaxValues:N0}.", nameof(config));
        }
        return resamples ? FourierResampler.OutputLength(samples, sampleRate, config.TargetRate) : samples;
    }

    /// <summary>Runs the configured steps over <paramref name="channels"/> (one array per channel, equal lengths, at <paramref name="sampleRate"/>).</summary>
    /// <returns>The processed channels at <see cref="RecordingFilterConfig.TargetRate"/>, new arrays.</returns>
    public static double[][] Process(double[][] channels, double sampleRate, RecordingFilterConfig config, CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(channels);
        ArgumentNullException.ThrowIfNull(config);
        if (channels.Length == 0 || channels[0].Length == 0)
        {
            throw new ArgumentException("A recording needs at least one channel with samples.", nameof(channels));
        }
        int samples = channels[0].Length;
        foreach (double[] channel in channels)
        {
            if (channel.Length != samples)
            {
                throw new ArgumentException("Every channel must have the same number of samples.", nameof(channels));
            }
        }
        PlanOutputSamples(channels.Length, samples, sampleRate, config);
        for (int c = 0; c < channels.Length; c++)
        {
            cancel.ThrowIfCancellationRequested();
            for (int i = 0; i < samples; i++)
            {
                if (!double.IsFinite(channels[c][i]))
                {
                    throw new ArgumentException($"Channel {c} holds {channels[c][i]} at sample {i}; a recording must be finite (one such sample would spoil the whole channel).", nameof(channels));
                }
            }
        }
        double nyquist = sampleRate / 2.0;
        double[][] current = new double[channels.Length][];
        for (int c = 0; c < channels.Length; c++)
        {
            current[c] = (double[])channels[c].Clone();
        }

        List<double> notches = NotchFrequencies(config.NotchBase, nyquist);
        if (notches.Count > 0)
        {
            double[] kernel = FirDesign.NotchBands(sampleRate, notches);
            ApplyToAll(current, kernel, cancel);
        }

        double? low = config.HighPassHz;
        double? high = config.LowPassHz;
        if (high is double h && h >= nyquist)
        {
            high = null;
        }
        if (low is double l && l >= nyquist)
        {
            low = null;
        }
        if (low is not null && FirDesign.KernelLength(sampleRate, low, null) > samples)
        {
            low = DropOrThrow(config, "high-pass", low.Value, sampleRate, samples);
        }
        if (high is not null && FirDesign.KernelLength(sampleRate, null, high) > samples)
        {
            high = DropOrThrow(config, "low-pass", high.Value, sampleRate, samples);
        }
        if (low is not null || high is not null)
        {
            double[] kernel = low is null ? FirDesign.LowPass(sampleRate, high!.Value)
                : high is null ? FirDesign.HighPass(sampleRate, low.Value)
                : FirDesign.BandPass(sampleRate, low.Value, high.Value);
            ApplyToAll(current, kernel, cancel);
        }

        if (Math.Abs(config.TargetRate - sampleRate) >= NoOpRelativeTolerance * Math.Max(config.TargetRate, sampleRate))
        {
            ForEachChannel(current.Length, cancel, c => current[c] = FourierResampler.Resample(current[c], sampleRate, config.TargetRate));
        }

        if (config.RobustScale)
        {
            RobustScaling.FitAndApply(current);
        }
        return current;
    }

    /// <summary>Cuts <paramref name="count"/> samples starting at <paramref name="startSample"/> from every channel, shifting the start back at the end of the recording, and clamps to ±<paramref name="clamp"/> when given.</summary>
    public static float[][] Window(double[][] channels, int startSample, int count, double? clamp)
    {
        ArgumentNullException.ThrowIfNull(channels);
        int samples = channels[0].Length;
        if (count < 1 || count > samples)
        {
            throw new ArgumentOutOfRangeException(nameof(count), count, $"The recording has {samples} samples.");
        }
        int start = Math.Clamp(startSample, 0, samples - count);
        float[][] window = new float[channels.Length][];
        for (int c = 0; c < channels.Length; c++)
        {
            float[] row = new float[count];
            for (int i = 0; i < count; i++)
            {
                double v = channels[c][start + i];
                row[i] = (float)(clamp is double limit ? Math.Clamp(v, -limit, limit) : v);
            }
            window[c] = row;
        }
        return window;
    }

    /// <summary>The mains harmonics to notch: multiples of each base below 301 Hz and below Nyquist, kept when the stop band still ends below Nyquist.</summary>
    public static List<double> NotchFrequencies(IReadOnlyList<double> bases, double nyquist)
    {
        ArgumentNullException.ThrowIfNull(bases);
        List<double> result = [];
        double stop = Math.Min(nyquist, MaxHarmonicHz);
        foreach (double b in bases)
        {
            if (!double.IsFinite(b) || b < MinNotchBaseHz)
            {
                throw new ArgumentException($"A mains frequency to notch must be finite and at least {MinNotchBaseHz} Hz, not {b}.", nameof(bases));
            }
            for (int k = 1; b * k < stop; k++)
            {
                double f = b * k;
                if (f * 1.0025 + 0.5 < nyquist)
                {
                    result.Add(f);
                }
            }
        }
        return result;
    }

    private static void ApplyToAll(double[][] channels, double[] kernel, CancellationToken cancel) =>
        ForEachChannel(channels.Length, cancel, c => channels[c] = ZeroPhaseFirFilter.Apply(channels[c], kernel));

    // Channels are independent, so they run side by side up to the bound; a single channel stays on the calling thread.
    private static void ForEachChannel(int count, CancellationToken cancel, Action<int> body)
    {
        cancel.ThrowIfCancellationRequested();
        if (count == 1)
        {
            body(0);
            return;
        }
        Parallel.For(0, count, new ParallelOptions { MaxDegreeOfParallelism = Math.Min(MaxParallelChannels, Environment.ProcessorCount), CancellationToken = cancel }, body);
    }

    private static double? DropOrThrow(RecordingFilterConfig config, string side, double cutoff, double sampleRate, int samples)
    {
        if (config.RejectKernelLongerThanRecording)
        {
            throw new ArgumentException(
                $"The {side} at {cutoff} Hz needs a longer recording: its kernel is longer than the {samples / sampleRate:0.0} s given.");
        }
        return null;
    }
}
