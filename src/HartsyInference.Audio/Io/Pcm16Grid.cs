namespace HartsyInference.Audio.Io;

/// <summary>Snaps float samples onto the 16-bit PCM grid the way TensorFlow and JAX audio exports do before writing
/// int16: <c>s = clip(gain · x, -1, 1)</c>, <c>q = round_half_even(32767.5 · s - 0.5)</c>, read back as
/// <c>q / 32768</c>. Float32 arithmetic throughout, as the exports run it.</summary>
public static class Pcm16Grid
{
    /// <summary>Applies the gain and the int16 rounding in place.</summary>
    public static void Apply(Span<float> samples, float gain)
    {
        if (!float.IsFinite(gain))
            throw new ArgumentOutOfRangeException(nameof(gain), gain, "The gain must be finite.");
        for (int i = 0; i < samples.Length; i++)
        {
            float s = Math.Clamp(gain * samples[i], -1f, 1f);
            // Through short, as the export stores it: a rounded -0 reads back as +0.
            short q = (short)MathF.Round(32767.5f * s - 0.5f, MidpointRounding.ToEven);
            samples[i] = q / 32768f;
        }
    }
}
