using HartsyInference.Core.Numerics;

namespace HartsyInference.Audio.Models.Music;

/// <summary>The listening level of ACE Music V1 Flash: one gain for the whole song to -16 LUFS, then a soft knee at -2 dB, applied at four times the sample rate so the peaks
/// between samples bend too.</summary>
public static class AceFlashMaster
{
    private const double TargetLufs = -16.0, AbsoluteGate = -70.0, Offset = -0.691;
    private const int HopSamples = AceFlashDecoder.SampleRate / 10, BlockHops = 4, Oversampling = 4, HalfTaps = 135, RangeSamples = 1 << 16;

    private static readonly double[][] KWeighting =
    [
        [1.53512485958697, -2.69169618940638, 1.19839281085285, -1.69065929318241, 0.73248077421585],
        [1, -2, 1, -1.99004745483398, 0.99007225036621],
    ];

    private static readonly float[] Taps = DesignTaps();

    /// <summary>Brings both channels to the listening level in place and returns the gain.</summary>
    public static float Apply(float[] left, float[] right)
    {
        ArgumentNullException.ThrowIfNull(left);
        ArgumentNullException.ThrowIfNull(right);
        if (left.Length != right.Length) throw new ArgumentException("Both channels must have the same length.", nameof(right));
        float gain = (float)Gain(left, right);
        SoftClip(left, gain);
        SoftClip(right, gain);
        return gain;
    }

    /// <summary>The gain from the gated loudness of ITU-R BS.1770 to the target; 1 for silence.</summary>
    internal static double Gain(ReadOnlySpan<float> left, ReadOnlySpan<float> right)
    {
        int length = left.Length, hops = Math.Max(length, length == 0 ? 0 : BlockHops * HopSamples) / HopSamples;
        if (hops < BlockHops) return 1;
        double[] energy = new double[hops];
        Accumulate(left, energy);
        Accumulate(right, energy);
        List<double> audible = [];
        for (int i = 0; i + BlockHops <= hops; i++)
        {
            double block = (energy[i] + energy[i + 1] + energy[i + 2] + energy[i + 3]) / BlockHops;
            if (block > Math.Pow(10, (AbsoluteGate - Offset) / 10)) audible.Add(block);
        }
        if (audible.Count == 0) return 1;
        double gate = audible.Average() * 0.1;
        double loudness = Offset + 10 * Math.Log10(audible.Where(b => b >= gate).Average());
        return Math.Pow(10, (TargetLufs - loudness) / 20);
    }

    /// <summary>Adds one channel's K-weighted mean square to each 100 ms.</summary>
    private static void Accumulate(ReadOnlySpan<float> samples, double[] energy)
    {
        double a1 = 0, a2 = 0, b1 = 0, b2 = 0;
        double[] shelf = KWeighting[0], pass = KWeighting[1];
        for (int i = 0; i < samples.Length; i++)
        {
            double x = samples[i];
            if (!double.IsFinite(x)) throw new InvalidOperationException($"The decoded audio holds a value that is not finite, at sample {i}.");
            double y = shelf[0] * x + a1;
            a1 = shelf[1] * x - shelf[3] * y + a2;
            a2 = shelf[2] * x - shelf[4] * y;
            double z = pass[0] * y + b1;
            b1 = pass[1] * y - pass[3] * z + b2;
            b2 = pass[2] * y - pass[4] * z;
            int hop = i / HopSamples;
            if (hop < energy.Length) energy[hop] += z * z / HopSamples;
        }
    }

    /// <summary>Scales one channel in place and bends what rises above the knee.</summary>
    internal static void SoftClip(float[] samples, float gain)
    {
        foreach (ref float sample in samples.AsSpan()) sample *= gain;
        int length = samples.Length;
        float[] wide = new float[(long)length * Oversampling];
        double threshold = Math.Pow(10, -0.01 / 20), knee = Math.Pow(10, -2.0 / 20), room = threshold - knee;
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
                wide[at] = (float)(size > knee ? Math.Sign(sum) * (threshold - room * Math.Exp(-(size - knee) / room)) : sum);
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
