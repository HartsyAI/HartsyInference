namespace HartsyInference.Audio.Dsp.Filtering;

/// <summary>Settings of <see cref="RecordingFilter"/>: which notch, band-pass, resampling and scaling a recording gets, in that order.</summary>
public sealed record RecordingFilterConfig
{
    /// <summary>Rate every channel is resampled to; at the recording's own rate nothing is resampled.</summary>
    public required double TargetRate { get; init; }

    /// <summary>Mains frequencies to notch with all their harmonics below 301 Hz and Nyquist (50 and 60 for both grids).</summary>
    public IReadOnlyList<double> NotchBase { get; init; } = [];

    /// <summary>High-pass cutoff in Hz, or null.</summary>
    public double? HighPassHz { get; init; }

    /// <summary>Low-pass cutoff in Hz, or null.</summary>
    public double? LowPassHz { get; init; }

    /// <summary>True: a band-pass kernel longer than the recording is an error; false: that side is dropped.</summary>
    public bool RejectKernelLongerThanRecording { get; init; } = true;

    /// <summary>Divide each channel by its inter-quartile range after subtracting its median.</summary>
    public bool RobustScale { get; init; } = true;

    /// <summary>Absolute limit applied to windows cut from the result; null leaves them alone.</summary>
    public double? Clamp { get; init; }
}
