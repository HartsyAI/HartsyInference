using HartsyInference.Core.Tensors;

namespace HartsyInference.Diffusion.Models.Denoisers;

/// <summary>One in-context stream for <see cref="WanVideoTransformer.ForwardInContext"/>: a source video or a reference image.</summary>
/// <param name="Latent">The normalized VAE latent <c>[1, z, T, H, W]</c>, at its own size; the caller keeps ownership.</param>
/// <param name="SourceId">The stream's rotary source id. The target is 0 and streams count from 1; it may be fractional.</param>
public readonly record struct WanContextLatent(Tensor Latent, float SourceId)
{
    /// <summary>The tokens this stream adds to the sequence under <paramref name="patch"/>.</summary>
    public long TokenCount((int T, int H, int W) patch) =>
        Latent.Shape[2] / patch.T * (Latent.Shape[3] / patch.H) * (Latent.Shape[4] / patch.W);
}
