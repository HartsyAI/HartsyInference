namespace HartsyInference.Audio.Tests.Dsp;

/// <summary>Finds what a frame-based audio decoder adds at its own frame rate: a waveform that repeats every frame, which is heard as a buzz or static under the music. The level is the RMS
/// of the median frame, in dB against the RMS of the whole signal; the same measure at a period that is not the decoder's says what the music alone gives.</summary>
internal static class FramePattern
{
    /// <param name="samples">One channel.</param>
    /// <param name="period">Samples in one frame of the decoder.</param>
    /// <param name="highPass">How many times the signal is differenced first, so that bass, which does not average out, leaves the measure.</param>
    public static double Level(ReadOnlySpan<float> samples, int period, int highPass = 2)
    {
        double[] signal = new double[samples.Length];
        for (int i = 0; i < signal.Length; i++) signal[i] = samples[i];
        for (int pass = 0; pass < highPass; pass++)
        {
            for (int i = signal.Length - 1; i > 0; i--) signal[i] -= signal[i - 1];
            signal[0] = 0;
        }
        int frames = signal.Length / period;
        if (frames < 8) throw new ArgumentException($"A pattern needs at least 8 frames of {period} samples; got {samples.Length} samples.", nameof(samples));
        double[] column = new double[frames];
        double pattern = 0, energy = 0;
        for (int at = 0; at < period; at++)
        {
            for (int frame = 0; frame < frames; frame++)
            {
                column[frame] = signal[frame * period + at];
                energy += column[frame] * column[frame] / frames;
            }
            Array.Sort(column);
            double median = frames % 2 == 1 ? column[frames / 2] : (column[frames / 2 - 1] + column[frames / 2]) / 2;
            pattern += median * median;
        }
        return 10 * Math.Log10(pattern / energy + 1e-30);
    }
}
