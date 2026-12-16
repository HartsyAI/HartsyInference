using HartsyInference.Core.Numerics;

namespace HartsyInference.Audio.Dsp.Loudness;

/// <summary>A soft clipper that works at four times the sample rate, so the peaks between samples bend too: below the knee nothing changes, above it the level approaches the ceiling
/// exponentially.</summary>
public static class OversampledSoftClip
{
    private const int Oversampling = 4, HalfTaps = 135, RangeSamples = 1 << 16;

    private static readonly float[] Taps = DesignTaps();

    /// <summary>Scales one channel in place by <paramref name="gain"/> and bends what rises above the knee.</summary>
    /// <param name="kneeDb">Where the bend starts, in dB under full scale (negative).</param>
    /// <param name="ceilingDb">The level it never reaches, above the knee.</param>
    public static void Apply(float[] samples, float gain, double kneeDb, double ceilingDb)
    {
        ArgumentNullException.ThrowIfNull(samples);
        if (!(kneeDb < ceilingDb)) throw new ArgumentOutOfRangeException(nameof(kneeDb), kneeDb, $"The knee lies under the ceiling of {ceilingDb} dB.");
        foreach (ref float sample in samples.AsSpan()) sample *= gain;
        int length = samples.Length;
        float[] wide = new float[(long)length * Oversampling];
        double ceiling = Math.Pow(10, ceilingDb / 20), knee = Math.Pow(10, kneeDb / 20), room = ceiling - knee;
        CpuParallel.ForRanges(wide.Length, RangeSamples, 2 * HalfTaps / Oversampling, (from, count) =>
        {
            for (long at = from; at < from + count; at++)
            {
                // Sample i of the input sits at 4i, and the filter reaches 135 places to either side.
                long first = Math.Max(0, (at - HalfTaps + Oversampling - 1) / Oversampling), last = Math.Min(length - 1, (at + HalfTaps) / Oversampling);
                double sum = 0;
                for (long i = first; i <= last; i++)
                    sum += samples[i] * Taps[at - Oversampling * i + HalfTaps];
                sum *= Oversampling;
                double size = Math.Abs(sum);
                wide[at] = (float)(size > knee ? Math.Sign(sum) * (ceiling - room * Math.Exp(-(size - knee) / room)) : sum);
            }
        });
        CpuParallel.ForRanges(length, RangeSamples, 2 * HalfTaps, (from, count) =>
        {
            for (long at = from; at < from + count; at++)
            {
                long first = Math.Max(0, Oversampling * at - HalfTaps), last = Math.Min(wide.Length - 1, Oversampling * at + HalfTaps);
                double sum = 0;
                for (long j = first; j <= last; j++)
                    sum += wide[j] * Taps[Oversampling * at - j + HalfTaps];
                samples[at] = (float)Math.Clamp(sum, -1, 1);
            }
        });
    }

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
