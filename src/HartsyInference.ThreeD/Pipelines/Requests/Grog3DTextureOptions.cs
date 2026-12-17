using HartsyInference.ThreeD.Models.Grog3D;
using HartsyInference.ThreeD.Sampling;

namespace HartsyInference.ThreeD.Pipelines.Requests;

/// <summary>The knobs of Grog3D texturing; the defaults are the release's (<c>TEX_SAMPLER</c>, <c>BAKE_FACES</c>, <c>TEXTURE_SIZE</c>).</summary>
public sealed record Grog3DTextureOptions
{
    /// <summary>Largest atlas edge a request may name; a 8192² atlas of four channels is 1 GiB before the material is written.</summary>
    public const int MaxTextureSize = 8192;

    /// <summary>Seeds the texture flow's noise; the same mesh, photos and seed give the same latent.</summary>
    public long Seed { get; init; }

    /// <summary>Overrides the texture flow's step count (12 in the release); null keeps the release's.</summary>
    public int? Steps { get; init; }

    /// <summary>The atlas edge in texels (the release bakes 2048).</summary>
    public int TextureSize { get; init; } = Grog3DRelease.TextureSize;

    /// <summary>The face count the mesh is simplified to before it is unwrapped and baked (the release's 400,000).</summary>
    public int BakeFaces { get; init; } = Grog3DRelease.BakeFaces;

    /// <summary>Receives a line for each decision worth reading in a log.</summary>
    public Action<string>? Log { get; init; }

    /// <summary>Refuses a setting the run would only trip over after its stages.</summary>
    /// <exception cref="ArgumentOutOfRangeException">A step count, the atlas size or the face count is out of range.</exception>
    public void Validate()
    {
        _ = Sampler();
        if (TextureSize < 16 || TextureSize > MaxTextureSize)
        {
            throw new ArgumentOutOfRangeException(nameof(TextureSize), TextureSize, $"The atlas edge must be within [16, {MaxTextureSize}].");
        }

        if (BakeFaces < 1000)
        {
            throw new ArgumentOutOfRangeException(nameof(BakeFaces), BakeFaces, "The bake needs at least 1000 faces.");
        }
    }

    /// <summary>The texture flow's sampler, with <see cref="Steps"/> applied.</summary>
    public FlowSamplerParams Sampler()
    {
        if (Steps is < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(Steps), Steps, "A sampler takes at least one step.");
        }

        return Steps is null ? Grog3DRelease.TextureSampler : Grog3DRelease.TextureSampler with { Steps = Steps.Value };
    }
}
