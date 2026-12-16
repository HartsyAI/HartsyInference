namespace HartsyInference.Engine.Requests;

/// <summary>A recording to encode into tokens: already-loaded channels with their sampling rate, not a file.</summary>
public sealed record SignalEmbedRequest
{
    /// <summary>The recording device or sensor type the model reads (for example <c>eeg</c>); one the model does not run is refused by name.</summary>
    public string Device { get; init; } = "eeg";

    /// <summary>Samples per second of <see cref="Channels"/>.</summary>
    public required double SampleRateHz { get; init; }

    /// <summary>One array of samples per channel, all of the same length, in the unit the model expects (volts for EEG).</summary>
    public required IReadOnlyList<double[]> Channels { get; init; }

    /// <summary>One position per channel, <c>[x, y, z]</c> in the frame and unit the model names (metres in MNI305 for EEG); null when none is known, and the model then handles the channels as of unknown position.</summary>
    public IReadOnlyList<float[]>? Positions { get; init; }

    /// <summary>Seconds per window; null takes the model's own.</summary>
    public double? WindowSeconds { get; init; }

    /// <summary>Seconds between window starts; null makes windows follow each other.</summary>
    public double? HopSeconds { get; init; }

    /// <summary>The most values (float32) the result may hold, tokens and registers together; a request that would give more is refused before any work. Null takes
    /// the model's own limit. A caller that must serialise the result (the HTTP route) sets what its format can carry.</summary>
    public long? MaxOutputValues { get; init; }

    /// <summary>False takes the channels as already prepared the way the model expects (for EEG: filtered, resampled to the model's rate, scaled); true (default) prepares them.</summary>
    public bool Preprocess { get; init; } = true;
}
