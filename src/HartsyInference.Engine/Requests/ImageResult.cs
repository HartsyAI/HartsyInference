using System.Text.Json.Serialization;

namespace HartsyInference.Engine.Requests;

/// <summary>The result of an image generation: the decoded RGB pixels plus the seed actually used and free-form metadata. One per generated image (a batch yields a list of these).</summary>
public sealed record ImageResult
{
    /// <summary>Row-major, top-to-bottom RGB24 bytes; length is <see cref="Width"/> * <see cref="Height"/> * 3.</summary>
    public required byte[] Rgb { get; init; }

    /// <summary>Pixel width.</summary>
    public required int Width { get; init; }

    /// <summary>Pixel height.</summary>
    public required int Height { get; init; }

    /// <summary>Optional straight (non-premultiplied) 8-bit alpha plane, row-major like <see cref="Rgb"/>, length
    /// <see cref="Width"/> * <see cref="Height"/>; 255 is fully opaque. Null means the image is opaque. Set in two ways: by a
    /// background-removal request (<see cref="ImageRequest.RemoveBackground"/>), and by a family whose decoder emits RGBA as its own
    /// output (Qwen-Image 2.1 and Ming-Image: channel 3 of the decoded image). Consumers that only read <see cref="Rgb"/> ignore it.</summary>
    public byte[]? Alpha { get; init; }

    /// <summary>True when an alpha plane is present and sized for this image.</summary>
    [JsonIgnore]
    public bool HasAlpha => Alpha is not null && Alpha.Length == (long)Width * Height;

    /// <summary>The image's layers, back to front, from a family that declares
    /// <see cref="Recipes.ImageFeatures.LayeredOutput"/>; null otherwise. <see cref="Rgb"/> and <see cref="Alpha"/> then
    /// hold their composite (straight-alpha "over", bottom first), recomputed by the service from these layers.</summary>
    public IReadOnlyList<ImageLayer>? Layers { get; init; }

    /// <summary>Optional relative log depth per pixel, row-major like <see cref="Rgb"/>, length <see cref="Width"/> *
    /// <see cref="Height"/>: nominally <c>[-1, 1]</c> (averaged estimates can overshoot slightly), near is low and sky is +1. Null unless the family estimates depth
    /// (Iris-Z); render it with <c>IrisZDepth.Colourize</c> or <c>IrisZDepth.ToGray</c>.</summary>
    public float[]? Depth { get; init; }

    /// <summary>The seed actually used (resolved from a random seed when the request asked for -1).</summary>
    public long Seed { get; init; }

    /// <summary>The recipe, revision and variant the generation resolved against; null from a pipeline driven without
    /// the image service.</summary>
    public Planning.RecipeIdentity? Recipe { get; init; }

    /// <summary>Where each effective setting came from: the recipe's default, the caller, or a normalization.</summary>
    public IReadOnlyDictionary<string, Planning.ResolvedParameter> Provenance { get; init; } =
        new Dictionary<string, Planning.ResolvedParameter>(StringComparer.Ordinal);

    /// <summary>Free-form metadata surfaced to the caller (steps, sampler, timing, arch).</summary>
    public IReadOnlyDictionary<string, string> Meta { get; init; } = new Dictionary<string, string>();
}
