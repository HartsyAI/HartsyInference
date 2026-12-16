namespace HartsyInference.Engine.Requests;

/// <summary>A recording of brain signals to encode into tokens: already-loaded channels with their sampling rate, not a file.</summary>
public sealed record SignalEmbedRequest
{
    /// <summary>The recording device: <c>eeg</c>. MEG, iEEG, fMRI and fNIRS are refused by name.</summary>
    public string Device { get; init; } = "eeg";

    /// <summary>Samples per second of <see cref="Channels"/>.</summary>
    public required double SampleRateHz { get; init; }

    /// <summary>One array of samples per channel, all of the same length, in volts for EEG.</summary>
    public required IReadOnlyList<double[]> Channels { get; init; }

    /// <summary>One position per channel, <c>[x, y, z]</c> in MNI305 metres; null when none is known (the model's learned unknown-position embedding is used).</summary>
    public IReadOnlyList<float[]>? Positions { get; init; }

    /// <summary>Seconds per window; null takes the release's 8 s.</summary>
    public double? WindowSeconds { get; init; }

    /// <summary>Seconds between window starts; null makes windows follow each other.</summary>
    public double? HopSeconds { get; init; }

    /// <summary>False takes the channels as already filtered, resampled to 200 Hz and scaled like the release does; true (default) prepares them.</summary>
    public bool Preprocess { get; init; } = true;
}
