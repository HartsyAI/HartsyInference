namespace HartsyInference.Audio.Dsp.Cleanup;

/// <summary>How much an optional cleanup takes out of generated audio.</summary>
public enum AudioCleanupLevel
{
    /// <summary>The audio stays as it is, bit for bit.</summary>
    Off,

    /// <summary>Only the pattern that repeats with the decoder's frames.</summary>
    Buzz,

    /// <summary>The pattern, then up to 6 dB of hiss in quiet moments. The hiss step is unproven: it can make soft treble darker.</summary>
    Light,

    /// <summary>The pattern, then up to 10 dB of hiss in quiet moments. The hiss step is unproven: it can make soft treble darker.</summary>
    Strong,
}
