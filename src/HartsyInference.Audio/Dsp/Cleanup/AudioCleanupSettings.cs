namespace HartsyInference.Audio.Dsp.Cleanup;

/// <summary>What an optional cleanup does, and the one fact it needs from the model that made the audio.</summary>
public sealed record AudioCleanupSettings
{
    /// <summary>The words <see cref="Parse"/> takes, for help texts and messages.</summary>
    public const string Words = "off, buzz, light or strong";

    /// <summary>How much is taken out.</summary>
    public AudioCleanupLevel Level { get; init; } = AudioCleanupLevel.Off;

    /// <summary>Samples after which the model's decoder repeats itself: the samples of one latent frame at the rate of the audio. It need not be
    /// whole. Null when the model has no such period; then only the hiss step can run.</summary>
    public double? PeriodSamples { get; init; }

    /// <summary>The level a request names. Nothing, or only spaces, is <see cref="AudioCleanupLevel.Off"/>.</summary>
    /// <exception cref="ArgumentException">The word is none of <see cref="Words"/>.</exception>
    public static AudioCleanupLevel Parse(string? word) => word?.Trim().ToLowerInvariant() switch
    {
        null or "" or "off" => AudioCleanupLevel.Off,
        "buzz" => AudioCleanupLevel.Buzz,
        "light" => AudioCleanupLevel.Light,
        "strong" => AudioCleanupLevel.Strong,
        _ => throw new ArgumentException($"Cleanup is {Words}; got '{word}'.", nameof(word)),
    };
}
