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

    /// <summary>PIL's <c>Image.resize(..., BICUBIC)</c> on the 8-bit picture
    /// (<see cref="HartsyInference.Core.Imaging.Resample.BicubicPil8"/>), what the
    /// Hugging Face <c>Qwen2VLImageProcessor</c> does with <c>resample: 3</c>. The float picture is rounded to 8 bits first, as the Hugging Face
    /// processor's picture already is, so a picture that came from 8-bit pixels loses nothing.</summary>
    BicubicPil8 = 2,
}
