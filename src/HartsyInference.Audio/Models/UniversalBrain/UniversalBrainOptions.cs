namespace HartsyInference.Audio.Models.UniversalBrain;

/// <summary>How a recording is prepared and cut into windows for <see cref="UniversalBrainPipeline"/>; the defaults are the release's EEG settings.</summary>
public sealed record UniversalBrainOptions
{
    /// <summary>Seconds in one window; pretraining used 8 s (1600 samples). Must not exceed what the time embedding reaches.</summary>
    public double WindowSeconds { get; init; } = 8.0;

    /// <summary>Seconds between window starts; null makes windows follow each other without overlap.</summary>
    public double? HopSeconds { get; init; }

    /// <summary>Filter, resample and scale the recording as the release does (notch, 0.1–75 Hz band-pass, resample to 200 Hz, robust scaling, clamp).
    /// False takes the channels as already prepared: they must be at the encoder's rate.</summary>
    public bool Preprocess { get; init; } = true;

    /// <summary>Mains frequencies notched with their harmonics; the release removes both grids.</summary>
    public IReadOnlyList<double> NotchBase { get; init; } = [50.0, 60.0];

    /// <summary>High-pass cutoff in Hz.</summary>
    public double HighPassHz { get; init; } = 0.1;

    /// <summary>Low-pass cutoff in Hz.</summary>
    public double LowPassHz { get; init; } = 75.0;

    /// <summary>The most values (float32) the tokens and registers may hold; a request that would give more is refused before any work. The pipeline's own limit
    /// applies when this is larger.</summary>
    public long MaxOutputValues { get; init; } = long.MaxValue;

    /// <summary>Absolute limit applied to every window after scaling.</summary>
    public double Clamp { get; init; } = 20.0;
}
