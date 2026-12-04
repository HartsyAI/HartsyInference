namespace HartsyInference.Engine.Services;

/// <summary>Tuning for <see cref="IDuoUserSpeechTranscriber"/>; the defaults suit the 0.708 s chunk clock.</summary>
public sealed record DuoUserSpeechOptions
{
    /// <summary>Spoken language for the Whisper stand-in, always passed: an empty one makes a multilingual Whisper loop on
    /// silence. Qwen3-ASR detects the language, as Duo does, and ignores this.</summary>
    public string Language { get; init; } = "en";

    /// <summary>Chunks of audio, the current one included, that every decode sees. Whisper decodes at most 30 s, so more
    /// than 40 is refused.</summary>
    public int ContextChunks { get; init; } = 8;

    /// <summary>A word ends this close to the newest audio is not committed yet, because audio cut mid-word gives a wrong
    /// last word and end time.</summary>
    public double HoldBackSeconds { get; init; } = 0.4;

    /// <summary>A chunk, or a word's span, with an RMS below this (full scale is 1) counts as silence. Silence is never
    /// decoded and never yields words, because Whisper invents text for it.</summary>
    public float SilenceRms { get; init; } = 0.002f;

    /// <summary>Throws when a value cannot work.</summary>
    internal void Validate()
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(Language, nameof(Language));
        ArgumentOutOfRangeException.ThrowIfLessThan(ContextChunks, 2, nameof(ContextChunks));
        ArgumentOutOfRangeException.ThrowIfGreaterThan(ContextChunks, 40, nameof(ContextChunks));
        ArgumentOutOfRangeException.ThrowIfNegative(HoldBackSeconds, nameof(HoldBackSeconds));
        ArgumentOutOfRangeException.ThrowIfNegative(SilenceRms, nameof(SilenceRms));
    }
}
