namespace HartsyInference.ThreeD.Pipelines.Requests;

/// <summary>One photo of a Grog3D scene: RGB24 pixels, row-major. Every photo of a scene has the same size, and the first is the reference view (its camera is the scene's frame).</summary>
public sealed record Grog3DPhoto
{
    /// <summary>Interleaved RGB24, length <c>Width · Height · 3</c>.</summary>
    public required byte[] Rgb { get; init; }

    /// <summary>Pixels per row.</summary>
    public required int Width { get; init; }

    /// <summary>Rows.</summary>
    public required int Height { get; init; }
}
