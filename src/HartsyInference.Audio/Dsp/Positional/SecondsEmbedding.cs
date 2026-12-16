namespace HartsyInference.Audio.Dsp.Positional;

/// <summary>Sinusoidal embedding of a real-valued time in seconds: <c>sin</c> then <c>cos</c> of <c>seconds · omega</c> over a
/// fixed angular-frequency set, so tokens at the same second share one embedding whatever rate they were sampled at.</summary>
public static class SecondsEmbedding
{
    /// <summary>The angular frequencies <c>2π · maxFrequency / base^(i / count)</c>, <c>i</c> in <c>[0, count)</c>, in float32 as a
    /// model builds them (the stored table of a checkpoint is the one to use when there is one).</summary>
    public static float[] Omegas(int count, double basis, double maxFrequencyHz)
    {
        float[] omega = new float[count];
        float scale = (float)(2.0 * Math.PI * maxFrequencyHz);
        for (int i = 0; i < count; i++)
        {
            float exponent = i / (float)count;
            omega[i] = 1f / MathF.Pow((float)basis, exponent) * scale;
        }
        return omega;
    }

    /// <summary>The time of token <paramref name="index"/>: <c>index / tokenRate + start + offset</c> in float32, in the order a
    /// model adds them, where <paramref name="offset"/> moves a token from its first sample to the centre of its samples
    /// (<c>(1/tokenRate − 1/sourceRate) / 2</c>).</summary>
    public static float TokenSeconds(int index, double tokenRateHz, double startSeconds, double offsetSeconds) =>
        (float)index / (float)tokenRateHz + (float)startSeconds + (float)offsetSeconds;

    /// <summary>Writes <c>[sin(seconds·omega) | cos(seconds·omega)]</c> into <paramref name="destination"/> (twice the length of
    /// <paramref name="omega"/>).</summary>
    public static void Embed(float seconds, ReadOnlySpan<float> omega, Span<float> destination)
    {
        int count = omega.Length;
        if (destination.Length < 2 * count)
        {
            throw new ArgumentException($"The destination needs {2 * count} values, got {destination.Length}.", nameof(destination));
        }
        for (int i = 0; i < count; i++)
        {
            float angle = seconds * omega[i];
            destination[i] = MathF.Sin(angle);
            destination[count + i] = MathF.Cos(angle);
        }
    }
}
