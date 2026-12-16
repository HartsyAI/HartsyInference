using HartsyInference.Engine.Requests;

namespace HartsyInference.API.Endpoints;

/// <summary>Envelope for <c>/v1/native/signal/embed</c>.</summary>
public sealed class NativeSignalRequest
{
    /// <summary>Catalog id (<c>universal-brain-base</c>) or local path.</summary>
    public required string Model { get; set; }

    /// <summary>Explicit checkpoint path override: a folder holding model.safetensors, or the file. Absolute, or relative to the server's working directory.</summary>
    public string? ModelPath { get; set; }

    /// <summary>The recording and its settings.</summary>
    public required SignalEmbedRequest Request { get; set; }
}

/// <summary>Reply of <c>/v1/native/signal/embed</c>: the tokens as base64 little-endian float32, so a recording does not become megabytes of JSON numbers.</summary>
public sealed class NativeSignalResponse
{
    /// <summary>The device that was encoded.</summary>
    public required string Device { get; init; }

    /// <summary>Always set: research encoder, not a medical device; non-commercial weights.</summary>
    public required string Notice { get; init; }

    /// <summary>The rate the encoder read, in Hz.</summary>
    public required double SampleRateHz { get; init; }

    /// <summary>Window start times in the recording, in seconds.</summary>
    public required double[] WindowStartSeconds { get; init; }

    /// <summary><c>[windows, channels, patches, width]</c>.</summary>
    public required int[] TokensShape { get; init; }

    /// <summary>The tokens, row-major float32 little-endian, base64.</summary>
    public required string Tokens { get; init; }

    /// <summary><c>[windows, registers, width]</c>.</summary>
    public required int[] RegistersShape { get; init; }

    /// <summary>The register tokens, row-major float32 little-endian, base64.</summary>
    public required string Registers { get; init; }
}
