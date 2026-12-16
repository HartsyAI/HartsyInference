using HartsyInference.Core.Numerics;

namespace HartsyInference.Audio.Dsp.Loudness;

/// <summary>A soft clipper that works at four times the sample rate, so the peaks between samples bend too. Below the knee nothing
/// changes; above it the level approaches the ceiling exponentially.</summary>
/// <remarks>Its resampling filter is a sinc under a squared cosine, 271 taps around a centre one, as the reference master uses.
/// <see cref="HartsyInference.Audio.Io.Resampler"/> has a Kaiser window and an even number of taps for each phase, which gives other
/// samples. The work goes in blocks, so a long song needs no oversampled copy of itself.</remarks>
public static class OversampledSoftClip
{
    private const int Oversampling = 4, HalfTaps = 135, RangeSamples = 1 << 16;

    /// <summary>Input samples that reach an output sample through both filters, on each side.</summary>
    private const int Context = 70;

    private static readonly float[] Taps = DesignTaps();

    /// <summary>Input samples in one block.</summary>
    internal const int BlockSamples = 1 << 18;

    /// <summary>Scales one channel in place by <paramref name="gain"/> and bends what rises above the knee.</summary>
    /// <param name="kneeDb">Where the bend starts, in dB under full scale (negative).</param>
    /// <param name="ceilingDb">The level it never reaches, above the knee.</param>
    public static void Apply(float[] samples, float gain, double kneeDb, double ceilingDb)
    {
        ArgumentNullException.ThrowIfNull(samples);
        if (!(kneeDb < ceilingDb))
            throw new ArgumentOutOfRangeException(nameof(kneeDb), kneeDb, $"The knee lies under the ceiling of {ceilingDb} dB.");
        if (samples.Length == 0) return;
        double ceiling = Math.Pow(10, ceilingDb / 20), knee = Math.Pow(10, kneeDb / 20);
        float[] input = new float[Math.Min(samples.Length, BlockSamples + 2 * Context)], wide = new float[input.Length * Oversampling];
        float[] before = new float[Context];
        for (int start = 0; start < samples.Length; start += BlockSamples)
        {
            int end = Math.Min(samples.Length, start + BlockSamples), from = Math.Max(0, start - Context);
            int to = Math.Min(samples.Length, end + Context), length = to - from;
            // The samples just before the block have already been replaced, so their scaled originals are kept.
            before.AsSpan(0, start - from).CopyTo(input);
            for (int i = start; i < to; i++) input[i - from] = samples[i] * gain;
            if (end < samples.Length) input.AsSpan(end - Context - from, Context).CopyTo(before);
            Bend(input, length, wide, knee, ceiling);
            Reduce(wide, length * Oversampling, samples, start, end - start, start - from);
        }
    }

    /// <summary>Raises the rate by four and bends what is above the knee.</summary>
    private static void Bend(float[] input, int length, float[] wide, double knee, double ceiling)
    {
        double room = ceiling - knee;
        CpuParallel.ForRanges((long)length * Oversampling, RangeSamples, 2 * HalfTaps / Oversampling, (from, count) =>
        {
            for (long at = from; at < from + count; at++)
            {
                // Sample i of the input sits at 4i, and the filter reaches 135 places to either side.
                long first = Math.Max(0, (at - HalfTaps + Oversampling - 1) / Oversampling);
                long last = Math.Min(length - 1, (at + HalfTaps) / Oversampling);
                double sum = 0;
                for (long i = first; i <= last; i++) sum += input[i] * Taps[at - Oversampling * i + HalfTaps];
                sum *= Oversampling;
                double size = Math.Abs(sum);
                wide[at] = (float)(size > knee ? Math.Sign(sum) * (ceiling - room * Math.Exp(-(size - knee) / room)) : sum);
            }
        });
    }

    /// <summary>Lowers the rate by four again, for the <paramref name="count"/> samples from <paramref name="skip"/> of the block.</summary>
    private static void Reduce(float[] wide, int wideLength, float[] samples, int start, int count, int skip) =>
        CpuParallel.ForRanges(count, RangeSamples, 2 * HalfTaps, (from, size) =>
        {
            for (long at = from; at < from + size; at++)
            {
                long centre = Oversampling * (at + skip);
                long first = Math.Max(0, centre - HalfTaps), last = Math.Min(wideLength - 1, centre + HalfTaps);
                double sum = 0;
                for (long j = first; j <= last; j++) sum += wide[j] * Taps[centre - j + HalfTaps];
                samples[start + at] = (float)Math.Clamp(sum, -1, 1);
            }
        });

    /// <summary>A sinc with roll-off 0.95 under a squared cosine 32 samples wide, for a resampling by four.</summary>
    private static float[] DesignTaps()
    {
        float[] taps = new float[2 * HalfTaps + 1];
        for (int i = 0; i < taps.Length; i++)
        {
            double phase = (i - HalfTaps) * (0.95 / Oversampling), angle = Math.PI * phase;
            double sinc = phase == 0 ? 1 : Math.Sin(angle) / angle, window = Math.Cos(Math.Clamp(phase, -32, 32) * Math.PI / 64);
            taps[i] = (float)(sinc * window * window * (0.95 / Oversampling));
        }
        return taps;
    }
}
