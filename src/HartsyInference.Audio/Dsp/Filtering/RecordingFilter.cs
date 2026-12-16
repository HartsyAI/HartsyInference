// Follows MNE-Python 1.13.2 mne/filter.py notch_filter and filter (BSD-3-Clause); see NOTICE in this folder.
namespace HartsyInference.Audio.Dsp.Filtering;

/// <summary>Cleans a whole multichannel recording the way brain-signal pipelines do before windowing: notch at the mains frequencies and
/// their harmonics, band-pass, resample, robust per-channel scaling. The scale is fitted on the full recording, not on a window, so
/// callers filter once and cut windows afterwards with <see cref="Window"/>.</summary>
public static class RecordingFilter
{
    private const double MaxHarmonicHz = 301.0;
    private const double NoOpRelativeTolerance = 1e-6;

    /// <summary>Most channels filtered at once; each holds a few copies of its signal, so the bound is memory more than it is cores.</summary>
    private const int MaxParallelChannels = 8;

    /// <summary>Runs the configured steps over <paramref name="channels"/> (one array per channel, equal lengths, at <paramref name="sampleRate"/>).</summary>
    /// <returns>The processed channels at <see cref="RecordingFilterConfig.TargetRate"/>, new arrays.</returns>
    public static double[][] Process(double[][] channels, double sampleRate, RecordingFilterConfig config)
    {
        ArgumentNullException.ThrowIfNull(channels);
        ArgumentNullException.ThrowIfNull(config);
        if (!double.IsFinite(sampleRate) || sampleRate <= 0 || !double.IsFinite(config.TargetRate) || config.TargetRate <= 0)
        {
            throw new ArgumentException($"The sample rate ({sampleRate}) and the target rate ({config.TargetRate}) must be finite and positive.", nameof(config));
        }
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
        for (int c = 0; c < channels.Length; c++)
        {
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
            ApplyToAll(current, kernel);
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
            ApplyToAll(current, kernel);
        }

        if (Math.Abs(config.TargetRate - sampleRate) >= NoOpRelativeTolerance * Math.Max(config.TargetRate, sampleRate))
        {
            ForEachChannel(current.Length, c => current[c] = FourierResampler.Resample(current[c], sampleRate, config.TargetRate));
        }

        if (config.RobustScale)
        {
            RobustScaling.FitAndApply(current);
        }
        return current;
    }

    /// <summary>Where windows of <paramref name="window"/> samples start in a recording of <paramref name="total"/> samples: every <paramref name="hop"/>
    /// samples while a whole window fits, then one last window that ends with the recording when a tail is left over. A recording shorter than a window gets one window of
    /// its whole length.</summary>
    public static int[] WindowStarts(int total, int window, int hop)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(total, 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(window, 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(hop, 1);
        int size = Math.Min(window, total);
        List<int> starts = [];
        for (int s = 0; s + size <= total; s += hop)
        {
            starts.Add(s);
        }
        if (starts[^1] + size < total)
        {
            starts.Add(total - size);
        }
        return [.. starts];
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
        List<double> result = [];
        double stop = Math.Min(nyquist, MaxHarmonicHz);
        foreach (double b in bases)
        {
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

    private static void ApplyToAll(double[][] channels, double[] kernel) =>
        ForEachChannel(channels.Length, c => channels[c] = ZeroPhaseFirFilter.Apply(channels[c], kernel));

    // Channels are independent, so they run side by side up to the bound; a single channel stays on the calling thread.
    private static void ForEachChannel(int count, Action<int> body)
    {
        if (count == 1)
        {
            body(0);
            return;
        }
        Parallel.For(0, count, new ParallelOptions { MaxDegreeOfParallelism = Math.Min(MaxParallelChannels, Environment.ProcessorCount) }, body);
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
