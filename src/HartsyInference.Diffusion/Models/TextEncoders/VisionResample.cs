namespace HartsyInference.Diffusion.Models.TextEncoders;

/// <summary>How <see cref="Qwen3VlImageProcessor"/> resamples a picture to the size its tower reads.</summary>
public enum VisionResample
{
    /// <summary>Plain half-pixel bilinear on the float picture: each output pixel reads its four nearest source pixels, so a large picture made
    /// smaller skips the pixels between them. What the processor has always done.</summary>
    Bilinear = 0,

    /// <summary><c>F.interpolate(mode="bilinear", align_corners=False, antialias=True)</c> on the float picture: the triangle filter is widened by
    /// the shrink factor, so every source pixel counts (<see cref="HartsyInference.Core.Imaging.Resample.BilinearPlaneAntialias"/>).</summary>
    BilinearAntialias = 1,
}
