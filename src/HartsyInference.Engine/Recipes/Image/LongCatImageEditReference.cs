using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Recipes.Image;

/// <summary>Prepares a LongCat-Image edit's reference exactly as diffusers' <c>LongCatImageEditPipeline.__call__</c> does: the working
/// size is the image's aspect at 1024x1024 pixels with each side rounded <em>up</em> to a multiple of 16 (<c>calculate_dimensions</c>), the
/// image is resized to it for the VAE, and a copy resized to half that size feeds the vision tower.</summary>
public static class LongCatImageEditReference
{
    /// <summary>Pixel budget of the working size.</summary>
    public const int TargetArea = 1024 * 1024;

    /// <summary>diffusers <c>calculate_dimensions</c>: width <c>sqrt(area · ratio)</c>, height <c>width / ratio</c>, each rounded up to a multiple of 16.</summary>
    public static (int Width, int Height) Dimensions(int sourceWidth, int sourceHeight)
    {
        if (sourceWidth <= 0 || sourceHeight <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(sourceWidth), $"The reference image is {sourceWidth}x{sourceHeight}.");
        }
        double ratio = sourceWidth * 1.0 / sourceHeight;
        double width = Math.Sqrt(TargetArea * ratio);
        double height = width / ratio;
        return (RoundUp16(width), RoundUp16(height));

        static int RoundUp16(double side) => (int)(side % 16 == 0 ? side : Math.Floor(side / 16) * 16 + 16);
    }

    /// <summary>The VAE copy (<c>[-1, 1]</c>) and the half-size vision copy (<c>[0, 1]</c>), both Lanczos like diffusers' image processor. The
    /// caller disposes the result's tensors.</summary>
    public static LongCatEditInput Resolve(ImageData source)
    {
        ArgumentNullException.ThrowIfNull(source);
        (int width, int height) = Dimensions(source.Width, source.Height);
        byte[] working = FeatureImaging.ResizeRgb24Lanczos(source, width, height);
        ImageData resized = new() { Rgb = working, Width = width, Height = height };
        byte[] half = FeatureImaging.ResizeRgb24Lanczos(resized, width / 2, height / 2);
        return new LongCatEditInput(
            FeatureImaging.RgbToTensorMinusOneOne(working, width, height),
            FeatureImaging.RgbToTensorZeroOne(half, width / 2, height / 2));
    }
}
