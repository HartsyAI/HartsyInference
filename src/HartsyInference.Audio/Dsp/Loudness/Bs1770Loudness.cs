namespace HartsyInference.Audio.Dsp.Loudness;

/// <summary>Integrated loudness of mono audio (the K-weighting and gating of ITU-R BS.1770) computed as pyloudnorm 0.1.1's
/// <c>Meter.integrated_loudness</c> computes it, and the gain that moves audio to a target loudness (its <c>normalize.loudness</c>).</summary>
public static class Bs1770Loudness
{
    private const double BlockSeconds = 0.4, StepFraction = 0.25, AbsoluteGateLufs = -70.0, RelativeGateLu = -10.0, OffsetDb = -0.691;

    /// <summary>The integrated loudness in LUFS; negative infinity when every block is gated out (silence).</summary>
    /// <param name="zeroPaddedTailBlock">Block the signal the way descript's audiotools meter does (the one the DAC-family codecs' training and inference code
    /// normalises with): the audio is first zero-padded to 0.5 s, and the blocks are the 400 ms windows of a stride of 100 ms that cover it, so a last
    /// block that runs past the end is kept with its missing samples as zeros, where pyloudnorm (the default) counts whole blocks only. The two agree
    /// whenever the length falls on a block start, and otherwise differ by a fraction of a LU (0.22 LU on a 3.93 s clip, see the DACVAE parity test).</param>
    /// <exception cref="ArgumentException">The audio is shorter than one 400 ms gating block (and the padded layout is not asked for).</exception>
    public static double Integrated(ReadOnlySpan<float> samples, int sampleRate, bool zeroPaddedTailBlock = false)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(sampleRate);
        if (!zeroPaddedTailBlock && samples.Length < BlockSeconds * sampleRate)
            throw new ArgumentException($"Loudness needs at least {BlockSeconds} s of audio; got {samples.Length} samples at {sampleRate} Hz.",
                nameof(samples));
        // audiotools pads a signal under half a second with zeros up to it, by int((0.5 - duration) * rate) samples.
        int length = samples.Length;
        if (zeroPaddedTailBlock && samples.Length / (double)sampleRate < 0.5)
            length += (int)((0.5 - samples.Length / (double)sampleRate) * sampleRate);
        double[] weighted = new double[length];
        for (int i = 0; i < samples.Length; i++)
            weighted[i] = samples[i];
        // The two K-weighting stages: a +4 dB high shelf at 1.5 kHz, then a 38 Hz high pass.
        Filter(weighted, HighShelf(gainDb: 4.0, q: 1.0 / Math.Sqrt(2.0), frequency: 1500.0, sampleRate));
        Filter(weighted, HighPass(q: 0.5, frequency: 38.0, sampleRate));

        double duration = length / (double)sampleRate;
        // audiotools unfolds with an integer kernel and stride and zero-pads the tail so that the last window is whole (julius.core.unfold).
        int kernel = (int)(BlockSeconds * sampleRate), stride = (int)(BlockSeconds * sampleRate * StepFraction);
        // Math.Round rounds half to even, as numpy's round does.
        int blocks = zeroPaddedTailBlock
            ? 1 + (int)Math.Ceiling((length - kernel) / (double)stride)
            : (int)Math.Round((duration - BlockSeconds) / (BlockSeconds * StepFraction)) + 1;
        double[] energy = new double[blocks];
        for (int j = 0; j < blocks; j++)
        {
            // The same order of operations as the reference, so the truncated block edges agree.
            int from = zeroPaddedTailBlock ? j * stride : (int)(BlockSeconds * (j * StepFraction) * sampleRate);
            int to = Math.Min(zeroPaddedTailBlock ? from + kernel : (int)(BlockSeconds * (j * StepFraction + 1) * sampleRate), weighted.Length);
            double sum = 0;
            for (int i = from; i < to; i++)
                sum += weighted[i] * weighted[i];
            energy[j] = 1.0 / (BlockSeconds * sampleRate) * sum;
        }

        // The absolute gate, then a gate 10 LU under the loudness of what passed it.
        double relativeGate = Loudness(MeanAbove(energy, AbsoluteGateLufs, inclusive: true)) + RelativeGateLu;
        double gated = MeanAbove(energy, Math.Max(relativeGate, AbsoluteGateLufs), inclusive: false);
        return Loudness(double.IsNaN(gated) ? 0.0 : gated);
    }

    /// <summary>The integrated loudness of a stereo signal at 48 kHz in LUFS, with the filter table the standard prints for that rate and
    /// blocks on exact 100 ms steps. Audio shorter than a block counts as one block padded with silence; negative infinity when every
    /// block is gated out.</summary>
    /// <remarks>It filters as it goes, so a song of ten minutes needs no copy of itself.</remarks>
    /// <exception cref="InvalidOperationException">A sample is not finite.</exception>
    public static double IntegratedStereo48k(ReadOnlySpan<float> left, ReadOnlySpan<float> right)
    {
        const int hop = 4_800, blockHops = 4;
        if (left.Length != right.Length) throw new ArgumentException("Both channels must have the same length.", nameof(right));
        if (left.Length == 0) return double.NegativeInfinity;
        double[] energy = new double[Math.Max(left.Length / hop, blockHops)];
        Accumulate(left, energy, hop);
        Accumulate(right, energy, hop);
        List<double> audible = [];
        for (int i = 0; i + blockHops <= energy.Length; i++)
        {
            double block = (energy[i] + energy[i + 1] + energy[i + 2] + energy[i + 3]) / blockHops;
            if (block > Math.Pow(10, (AbsoluteGateLufs - OffsetDb) / 10)) audible.Add(block);
        }
        if (audible.Count == 0) return double.NegativeInfinity;
        double gate = audible.Average() * Math.Pow(10, RelativeGateLu / 10);
        return Loudness(audible.Where(b => b >= gate).Average());
    }

    /// <summary>Adds one channel's K-weighted mean square to each hop.</summary>
    private static void Accumulate(ReadOnlySpan<float> samples, double[] energy, int hop)
    {
        double a1 = 0, a2 = 0, b1 = 0, b2 = 0;
        Section shelf = Shelf48k, pass = Pass48k;
        for (int i = 0; i < samples.Length; i++)
        {
            double x = samples[i];
            if (!double.IsFinite(x)) throw new InvalidOperationException($"The audio holds a value that is not finite, at sample {i}.");
            double y = shelf.B0 * x + a1;
            a1 = shelf.B1 * x - shelf.A1 * y + a2;
            a2 = shelf.B2 * x - shelf.A2 * y;
            double z = pass.B0 * y + b1;
            b1 = pass.B1 * y - pass.A1 * z + b2;
            b2 = pass.B2 * y - pass.A2 * z;
            int at = i / hop;
            if (at < energy.Length) energy[at] += z * z / hop;
        }
    }

    /// <summary>Scales <paramref name="samples"/> in place from <paramref name="measuredLufs"/> to <paramref name="targetLufs"/>. The result is
    /// not clipped, as the reference does not clip it.</summary>
    public static void ApplyGain(Span<float> samples, double measuredLufs, double targetLufs)
    {
        double gain = Math.Pow(10.0, (targetLufs - measuredLufs) / 20.0);
        for (int i = 0; i < samples.Length; i++)
            samples[i] = (float)(gain * samples[i]);
    }

    private static double Loudness(double meanSquare) => OffsetDb + 10.0 * Math.Log10(meanSquare);

    /// <summary>The mean block energy over the blocks whose loudness passes the gate; NaN when none does, or when the gate is NaN.</summary>
    private static double MeanAbove(double[] energy, double gateLufs, bool inclusive)
    {
        if (double.IsNaN(gateLufs))
            return double.NaN;
        double sum = 0;
        int count = 0;
        foreach (double block in energy)
        {
            double loudness = Loudness(block);
            if (inclusive ? loudness >= gateLufs : loudness > gateLufs)
            {
                sum += block;
                count++;
            }
        }
        return count == 0 ? double.NaN : sum / count;
    }

    /// <summary>A second-order section normalised to a0 = 1.</summary>
    private readonly record struct Section(double B0, double B1, double B2, double A1, double A2);

    private static readonly Section Shelf48k = new(1.53512485958697, -2.69169618940638, 1.19839281085285, -1.69065929318241, 0.73248077421585),
        Pass48k = new(1, -2, 1, -1.99004745483398, 0.99007225036621);

    private static Section HighShelf(double gainDb, double q, double frequency, int sampleRate)
    {
        double a = Math.Pow(10.0, gainDb / 40.0);
        double w0 = 2.0 * Math.PI * (frequency / sampleRate), cos = Math.Cos(w0), alpha = Math.Sin(w0) / (2.0 * q), root = 2.0 * Math.Sqrt(a) * alpha;
        double a0 = (a + 1) - (a - 1) * cos + root;
        return new Section(a * ((a + 1) + (a - 1) * cos + root) / a0, -2 * a * ((a - 1) + (a + 1) * cos) / a0,
            a * ((a + 1) + (a - 1) * cos - root) / a0, 2 * ((a - 1) - (a + 1) * cos) / a0, ((a + 1) - (a - 1) * cos - root) / a0);
    }

    private static Section HighPass(double q, double frequency, int sampleRate)
    {
        double w0 = 2.0 * Math.PI * (frequency / sampleRate), cos = Math.Cos(w0), alpha = Math.Sin(w0) / (2.0 * q);
        double a0 = 1 + alpha;
        return new Section((1 + cos) / 2 / a0, -(1 + cos) / a0, (1 + cos) / 2 / a0, -2 * cos / a0, (1 - alpha) / a0);
    }

    /// <summary>Direct form II transposed, from rest, in place.</summary>
    private static void Filter(double[] signal, Section section)
    {
        double z1 = 0, z2 = 0;
        for (int i = 0; i < signal.Length; i++)
        {
            double x = signal[i];
            double y = section.B0 * x + z1;
            z1 = section.B1 * x - section.A1 * y + z2;
            z2 = section.B2 * x - section.A2 * y;
            signal[i] = y;
        }
    }
}
