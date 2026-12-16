using HartsyInference.Engine.Requests;

namespace HartsyInference.API.Endpoints;

/// <summary>The music result as <c>/v1/native/music</c> returns it and as the terminal <c>complete</c> event of <c>/v1/native/music/stream</c> carries it: the native <see cref="AudioResult"/> fields plus where the file landed.</summary>
public sealed class NativeMusicCompleteEvent
{
    /// <summary>The encoded audio.</summary>
    public required byte[] Data { get; init; }

    /// <summary>Container format, e.g. <c>wav</c>.</summary>
    public required string Format { get; init; }

    /// <summary>Length in seconds.</summary>
    public double DurationSeconds { get; init; }

    /// <summary>Sample rate in Hz.</summary>
    public int SampleRate { get; init; }

    /// <summary>Speech turns of a conversational result; null for music.</summary>
    public IReadOnlyList<SpeechTurn>? Turns { get; init; }

    /// <summary>Notes about the run: model, seed, channels, truncation and ignored inputs.</summary>
    public IReadOnlyDictionary<string, string>? Meta { get; init; }

    /// <summary>Persisted file path, or null when saving was disabled or failed.</summary>
    public string? SavedPath { get; init; }
}
