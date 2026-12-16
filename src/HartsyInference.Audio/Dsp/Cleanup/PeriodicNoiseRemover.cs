using HartsyInference.Audio.Dsp.Alignment;
using HartsyInference.Audio.Io;
using HartsyInference.Core.Numerics;

namespace HartsyInference.Audio.Dsp.Cleanup;

/// <summary>Takes out of finished audio the waveform that a frame-based decoder repeats with every latent frame, which sounds like a buzz under
/// the music. It only needs the length of a frame; shape and loudness of the pattern are measured in the audio itself.</summary>
/// <remarks>Audio without such a pattern comes back as it was: each band must show the pattern in frames its estimate never saw, and nothing is
/// taken out unless enough bands do. Cuts and changes of speed after the decoder break the period, and then nothing is found. A held note on a
/// multiple of the frame rate looks like the pattern; a limit on single lines protects most of it.</remarks>
public static class PeriodicNoiseRemover
{
    /// <summary>Shortest audio with enough frames for the test; shorter audio is returned as it is.</summary>
    public const double MinSeconds = 4;

    private const double LowestHz = 500, HighestHz = 20000, BandHz = 500, HighestPart = 0.46;
    // Sounds last longer at low frequencies, so a frame's neighbours are left out further there.
    private const double LowBandsUntilHz = 4000, LowExcludedSeconds = 1, HighExcludedSeconds = 0.24;
    private const double ReachSeconds = 2.4, BlockSeconds = 0.48, CapSeconds = 0.12;
    private const double BandScore = 4, BandsNeeded = 0.4, AllowedRise = 0.01, LineLimitDb = 15, QuietFraction = 0.02, PowerFloor = 1e-14;
    private const int LineNeighbours = 41;

    /// <summary>Removes the pattern with a period of <paramref name="period"/> samples. The input arrays are not written to.</summary>
    /// <param name="period">Samples in one frame of the decoder. When it is not whole, the pattern is measured on a copy with a slightly higher
    /// rate, at which it is, and the estimate is brought back; the audio itself is never resampled.</param>
    public static AudioCleanupResult Remove(float[][] channels, int sampleRate, double period, CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(channels);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(sampleRate);
        if (!(period >= 16 && period <= sampleRate * HighExcludedSeconds))
            throw new ArgumentOutOfRangeException(nameof(period), period, $"The period lies between 16 samples and {HighExcludedSeconds} s.");
        AudioCleanupResult unchanged = new(channels, 0, false);
        if (channels.Length == 0 || channels[0].Length < MinSeconds * sampleRate) return unchanged;

        int samples = channels[0].Length, whole = (int)Math.Round(period);
        // A period counts as whole when the rounding moves the last frame by less than a hundredth of a sample.
        bool fits = Math.Abs(period - whole) * samples / period < 0.01;
        if (!fits) whole = 2 * (int)Math.Ceiling(period / 2);
        double step = fits ? 1 : period / whole;
        float[][] measured = fits ? channels : [.. channels.Select(channel => FractionalResampler.Read(channel, step, (int)(samples / step) + 1))];
        float[][]? pattern = Measure(measured, sampleRate / step, whole, out double share, cancel);
        if (pattern is null) return unchanged with { PatternShare = share };
        if (!fits) pattern = [.. pattern.Select(channel => FractionalResampler.Read(channel, 1 / step, samples))];
        return new AudioCleanupResult(BandEnergyLimit.Subtract(channels, pattern, sampleRate, AllowedRise, cancel), share, true);
    }

    /// <summary>The pattern in the audio, or null when too few bands have one.</summary>
    private static float[][]? Measure(float[][] channels, double rate, int period, out double share, CancellationToken cancel)
    {
        double frameRate = rate / period;
        int samples = channels[0].Length, frames = PeriodFolding.FrameCount(samples, period), bins = PeriodFolding.BinCount(period);
        Band[] bands = [.. Bands(rate, frameRate, frames, channels.Length)];
        share = 0;
        if (bands.Length == 0) return null;
        int first = bands[0].First, end = bands[^1].End;
        float[] power = new float[frames * (end - first)];
        PeriodFolding.Analyse(channels, period, (frame, re, im) =>
        {
            float[] line = new float[bins], smooth = new float[bins];
            for (int at = 0; at < re.Length; at++) line[at % bins] += (re[at] * re[at] + im[at] * im[at]) / channels.Length;
            RunningWindow.Mean(line, smooth, 5);
            smooth.AsSpan(first, end - first).CopyTo(power.AsSpan(frame * (end - first)));
            foreach (Band band in bands) band.Take(frame, line, re, im, bins);
        }, cancel);

        CpuParallel.For(bands.Length, long.MaxValue, i =>
        {
            cancel.ThrowIfCancellationRequested();
            Fit(bands[i], power, first, end - first, frameRate);
        });
        share = bands.Count(band => band.Found) / (double)bands.Length;
        if (share < BandsNeeded) return null;
        LimitLines(bands, first, end);
        return PeriodFolding.Synthesise(channels.Length, samples, period, (frame, re, im) =>
        {
            foreach (Band band in bands) band.Give(frame, re, im, bins);
        }, cancel);
    }

    private static IEnumerable<Band> Bands(double rate, double spacing, int frames, int channels)
    {
        double highest = Math.Min(HighestHz, HighestPart * rate);
        for (double from = LowestHz; from + BandHz <= highest; from += BandHz)
        {
            // The small number keeps a band edge that lies on a line from moving up by rounding.
            int first = (int)Math.Ceiling(from / spacing - 1e-9), end = (int)Math.Ceiling((from + BandHz) / spacing - 1e-9);
            if (end > first) yield return new Band(from, first, end, frames, channels);
        }
    }

    /// <summary>Replaces a band's spectra with its pattern, or with nothing when the band has none.</summary>
    private static void Fit(Band band, float[] power, int firstBin, int powerBins, double frameRate)
    {
        int frames = band.Frames, values = band.Values;
        float[] weight = new float[frames * values], column = new float[frames], sorted = new float[frames];
        for (int bin = band.First; bin < band.End; bin++)
        {
            int at = bin - firstBin;
            for (int k = 0; k < frames; k++) sorted[k] = power[k * powerBins + at];
            RunningWindow.Mean(sorted, column, 3);
            column.CopyTo(sorted, 0);
            Array.Sort(sorted);
            double quiet = SampleQuantile.OfSorted(sorted, QuietFraction) + PowerFloor;
            for (int k = 0; k < frames; k++)
                weight.AsSpan(k * values + (bin - band.First) * band.Channels, band.Channels).Fill((float)(1 / (column[k] + quiet)));
        }
        for (int k = 0; k < frames; k++) sorted[k] = (float)band.Energy[k];
        Array.Sort(sorted);
        double floor = SampleQuantile.OfSorted(sorted, QuietFraction) + PowerFloor;
        double[] energy = [.. band.Energy.Select(value => value + floor)];

        float[] re = new float[band.Re.Length], im = new float[band.Im.Length];
        double excluded = band.From < LowBandsUntilHz ? LowExcludedSeconds : HighExcludedSeconds;
        bool any = new PatternFit(band.Re, band.Im, weight, energy, values).Estimate(re, im, InFrames(excluded), InFrames(ReachSeconds));
        band.Found = any && Score(band, weight, re, im, InFrames(BlockSeconds)) >= BandScore;
        if (band.Found)
        {
            Cap(band, re, im, InFrames(CapSeconds));
            re.CopyTo(band.Re, 0);
            im.CopyTo(band.Im, 0);
        }
        else
        {
            Array.Clear(band.Re);
            Array.Clear(band.Im);
        }

        int InFrames(double seconds) => Math.Max(1, (int)Math.Round(seconds * frameRate));
    }

    /// <summary>How surely the estimate explains frames it never saw: the mean gain over short blocks, divided by its standard error.</summary>
    private static double Score(Band band, float[] weight, float[] re, float[] im, int blockFrames)
    {
        int blocks = band.Frames / blockFrames, perBlock = blockFrames * band.Values;
        if (blocks < 2) return 0;
        double[] gains = new double[blocks];
        for (int at = 0; at < blocks * perBlock; at++)
        {
            double product = (double)band.Re[at] * re[at] + (double)band.Im[at] * im[at];
            double size = (double)re[at] * re[at] + (double)im[at] * im[at];
            gains[at / perBlock] += weight[at] * (2 * product - size) / perBlock;
        }
        double mean = gains.Average(), spread = gains.Sum(gain => (gain - mean) * (gain - mean)) / blocks;
        return mean / (Math.Sqrt(spread / blocks) + 1e-12);
    }

    /// <summary>Scales the estimate down where the audio holds less of it, so that subtracting it adds no energy.</summary>
    private static void Cap(Band band, float[] re, float[] im, int halfWidth)
    {
        int frames = band.Frames;
        double[] match = new double[frames], size = new double[frames], power = new double[frames];
        double[] matchMean = new double[frames], sizeMean = new double[frames], own = new double[frames], lowest = new double[frames];
        for (int at = 0; at < re.Length; at++)
        {
            int k = at / band.Values;
            match[k] += (double)band.Re[at] * re[at] + (double)band.Im[at] * im[at];
            size[k] += (double)re[at] * re[at] + (double)im[at] * im[at];
            power[k] += (double)band.Re[at] * band.Re[at] + (double)band.Im[at] * band.Im[at];
        }
        RunningWindow.Mean(match, matchMean, 2 * halfWidth + 1);
        RunningWindow.Mean(size, sizeMean, 2 * halfWidth + 1);
        for (int k = 0; k < frames; k++)
        {
            double scale = matchMean[k] = Math.Clamp(matchMean[k] / (sizeMean[k] + 1e-30), 0, 1);
            bool rises = scale * scale * size[k] - 2 * scale * match[k] > AllowedRise * power[k];
            own[k] = rises ? Math.Clamp(match[k] / (size[k] + 1e-30), 0, 1) : 1;
        }
        // A frame overlaps the ones beside it, so they follow its limit.
        RunningWindow.Min(own, lowest, 3);
        for (int at = 0; at < re.Length; at++)
        {
            float scale = (float)Math.Min(matchMean[at / band.Values], lowest[at / band.Values]);
            re[at] *= scale;
            im[at] *= scale;
        }
    }

    /// <summary>Keeps every single line of the pattern near the level of the lines around it: a held note on a multiple of the frame rate stands
    /// out far more than the pattern does.</summary>
    private static void LimitLines(Band[] bands, int first, int end)
    {
        const int edge = LineNeighbours / 2;
        int lines = end - first;
        double[] level = new double[lines];
        foreach (Band band in bands)
            for (int at = 0; at < band.Re.Length; at++)
                level[band.First - first + at % band.Values / band.Channels]
                    += ((double)band.Re[at] * band.Re[at] + (double)band.Im[at] * band.Im[at]) / (band.Frames * band.Channels);
        // The filter mirrors at its ends; here the first and the last line are repeated instead.
        float[] median = new float[lines + 2 * edge];
        for (int i = 0; i < median.Length; i++) median[i] = (float)level[Math.Clamp(i - edge, 0, lines - 1)];
        MedianFilter.Rows(median, 1, median.Length, LineNeighbours);
        double limit = Math.Pow(10, LineLimitDb / 10);
        foreach (Band band in bands)
        {
            float[] scale = new float[band.Values];
            for (int v = 0; v < scale.Length; v++)
            {
                int line = band.First - first + v / band.Channels;
                scale[v] = (float)Math.Sqrt(Math.Min(1, limit * median[line + edge] / (level[line] + 1e-30)));
            }
            for (int at = 0; at < band.Re.Length; at++)
            {
                band.Re[at] *= scale[at % band.Values];
                band.Im[at] *= scale[at % band.Values];
            }
        }
    }

    /// <summary>The spectra of one frequency band, a row for each frame with the channels of a bin side by side.</summary>
    private sealed class Band(double from, int first, int end, int frames, int channels)
    {
        public double From => from;
        public int First => first;
        public int End => end;
        public int Frames => frames;
        public int Channels => channels;
        public int Values { get; } = (end - first) * channels;
        public float[] Re { get; } = new float[frames * (end - first) * channels];
        public float[] Im { get; } = new float[frames * (end - first) * channels];
        public double[] Energy { get; } = new double[frames];
        public bool Found { get; set; }

        public void Take(int frame, float[] power, float[] re, float[] im, int bins)
        {
            for (int bin = first; bin < end; bin++) Energy[frame] += (double)power[bin] / (end - first);
            for (int value = 0; value < Values; value++)
            {
                int at = value % channels * bins + first + value / channels;
                (Re[frame * Values + value], Im[frame * Values + value]) = (re[at], im[at]);
            }
        }

        public void Give(int frame, float[] re, float[] im, int bins)
        {
            for (int value = 0; value < Values; value++)
            {
                int at = value % channels * bins + first + value / channels;
                (re[at], im[at]) = (Re[frame * Values + value], Im[frame * Values + value]);
            }
        }
    }
}
