namespace HartsyInference.Engine.Requests;

/// <summary>The tokens of a recording: one token per channel and time patch of each window, and the register tokens of each window.</summary>
public sealed record SignalEmbedResult
{
    /// <summary>What the model's maker and licence require every result to carry (for Universal Brain: a research encoder, not a medical device, non-commercial weights).</summary>
    public required string Notice { get; init; }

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
