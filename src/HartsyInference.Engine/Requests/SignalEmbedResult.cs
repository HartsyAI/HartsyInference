namespace HartsyInference.Engine.Requests;

/// <summary>The tokens of a recording: one token per channel and 0.5 s patch of each window, and the register tokens of each window.</summary>
public sealed record SignalEmbedResult
{
    /// <summary>What every result carries: the encoder is for research, and its weights are licensed for non-commercial use.</summary>
    public const string Notice = "Research encoder, not a medical device and not for diagnosis. The weights are CC-BY-NC-4.0 (non-commercial).";

    /// <summary>The device that was encoded.</summary>
    public required string Device { get; init; }

    /// <summary>Windows cut from the recording.</summary>
    public required int Windows { get; init; }

    /// <summary>Channels of the recording.</summary>
    public required int Channels { get; init; }

    /// <summary>Time patches per channel and window.</summary>
    public required int Patches { get; init; }

    /// <summary>Token width.</summary>
    public required int Width { get; init; }

    /// <summary>Register tokens per window.</summary>
    public required int Registers { get; init; }

    /// <summary>The rate the encoder read, in Hz.</summary>
    public required double SampleRateHz { get; init; }

    /// <summary><c>[Windows, Channels, Patches, Width]</c>, row-major.</summary>
    public required float[] Tokens { get; init; }

    /// <summary><c>[Windows, Registers, Width]</c>, row-major.</summary>
    public required float[] RegisterTokens { get; init; }

    /// <summary>Window start times in the recording, in seconds.</summary>
    public required double[] WindowStartSeconds { get; init; }
}
