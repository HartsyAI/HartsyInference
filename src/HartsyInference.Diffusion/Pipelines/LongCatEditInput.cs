using HartsyInference.Core.Tensors;

namespace HartsyInference.Diffusion.Pipelines;

/// <summary>The reference image of a LongCat-Image edit, in the two forms the pipeline reads (diffusers'
/// <c>LongCatImageEditPipeline</c>: the image resized to the working size feeds the VAE, and a half-size copy of it feeds the Qwen2.5-VL
/// vision tower). The caller owns both tensors.</summary>
/// <param name="ReferencePixels"><c>[1, 3, H, W]</c> in <c>[-1, 1]</c>, H and W multiples of 16; also the output size.</param>
/// <param name="VisionImage"><c>[1, 3, H/2, W/2]</c> in <c>[0, 1]</c>.</param>
public sealed record LongCatEditInput(Tensor ReferencePixels, Tensor VisionImage)
{
    /// <summary>Output width in pixels.</summary>
    public int Width => (int)ReferencePixels.Shape[3];

    /// <summary>Output height in pixels.</summary>
    public int Height => (int)ReferencePixels.Shape[2];
}
