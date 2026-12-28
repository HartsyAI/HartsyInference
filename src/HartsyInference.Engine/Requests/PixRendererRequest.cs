namespace HartsyInference.Engine.Requests;

/// <summary>One PixRenderer clip. All images are borrowed 1280 × 704 RGB24 buffers. Keep their bytes unchanged until rendering returns.</summary>
public sealed record PixRendererRequest
{
    /// <summary>Driving frames, between 1 and 161. A short last block is padded internally then trimmed.</summary>
    public required IReadOnlyList<byte[]> Structure { get; init; }

    /// <summary>Text describing the desired appearance.</summary>
    public required string Prompt { get; init; }

    /// <summary>Optional pinned first frame. Mutually exclusive with an appearance image.</summary>
    public byte[]? FirstFrame { get; init; }

    /// <summary>Optional style image that does not pin an output frame.</summary>
    public byte[]? Appearance { get; init; }

    /// <summary>Structure strength in [0.25,1], or zero to ignore the structure entirely.</summary>
    public float Strength { get; init; } = 1;

    /// <summary>Use three steps after the first block and four recent latents.</summary>
    public bool Fast { get; init; }

    /// <summary>Seed for the CUDA noise generator. Its sequence depends on device geometry.</summary>
    public int Seed { get; init; }
}
