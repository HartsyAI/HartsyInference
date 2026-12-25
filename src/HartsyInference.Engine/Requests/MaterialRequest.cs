namespace HartsyInference.Engine.Requests;

/// <summary>One RGB texture with dimensions divisible by 16 and a nonempty selection of Tatami maps.</summary>
public sealed record MaterialRequest
{
    /// <summary>The flat, opaque source material in sRGB.</summary>
    public required ImageData Texture { get; init; }

    /// <summary>Unique map names in output order. Only the selected maps require their companion files.</summary>
    public IReadOnlyList<string> Maps { get; init; } = ["basecolor", "roughness", "ao", "height", "normal"];
}

/// <summary>Original PNG bytes, channel precision and interpretation. Normal vectors retain the checkpoint's native XYZ orientation.</summary>
public sealed record MaterialMap(string Name, byte[] Png, int Channels, int BitsPerChannel, string ColorSpace, string? NormalConvention);
