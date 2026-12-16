using HartsyInference.Core.Imaging;
using HartsyInference.Core.Tensors;

namespace HartsyInference.LLM.Models.Dexter1;

/// <summary>Turns a screen frame or a zoomed crop into the pixel patches Dexter's vision tower reads: the frame is resized to the
/// tower's native size (the Qwen2-VL rule inside the pixel budget the checkpoint was trained with), the crop to a fixed square, both
/// with the antialiased bilinear filter, then normalized and cut into patches.</summary>
public static class DexterImagePreparation
{
    /// <summary>The size the frame is resized to: both sides a multiple of <paramref name="factor"/>, the area inside
    /// <c>[minPixels, min(maxPixels, maxImagePixels)]</c>.</summary>
    /// <param name="factor">Patch size times merge size.</param>
    /// <param name="maxImagePixels">The checkpoint's own limit on the frame's pixels (<c>max_image_pixels</c> in its config).</param>
    public static (int Height, int Width) NativeSize(int height, int width, int factor, long minPixels, long maxPixels, long maxImagePixels) =>
        SmartResize.Qwen2Vl(height, width, factor, minPixels, Math.Min(maxPixels, maxImagePixels));

    /// <summary>Resizes <paramref name="rgb"/> (<c>[3, srcHeight, srcWidth]</c>, F32 in [0, 1], planar) to <paramref name="height"/> x
    /// <paramref name="width"/> when that differs, normalizes each channel with <paramref name="mean"/> and <paramref name="std"/>, and cuts the
    /// result into the tower's patches: <c>[patches, channels * temporal * patch * patch]</c>, the one still image repeated across the
    /// temporal patch.</summary>
    /// <param name="alwaysResize">Resize even when the sizes are equal (the crop is rendered at a fixed size this way).</param>
    public static Tensor Prepare(ReadOnlySpan<float> rgb, int srcHeight, int srcWidth, int height, int width, ReadOnlySpan<float> mean,
        ReadOnlySpan<float> std, VisionPatchSpec spec, bool alwaysResize)
    {
        if (srcHeight < 1 || srcWidth < 1 || height < 1 || width < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(height), "Image sizes must be positive.");
        }
        if (rgb.Length != 3 * srcHeight * srcWidth)
        {
            throw new ArgumentException(
                $"A [3, {srcHeight}, {srcWidth}] image holds {3 * srcHeight * srcWidth} values, got {rgb.Length}.", nameof(rgb));
        }
        if (mean.Length != 3 || std.Length != 3)
        {
            throw new ArgumentException("Normalization takes three channel values.", nameof(mean));
        }
        int block = spec.PatchSize * spec.MergeSize;
        if (height % block != 0 || width % block != 0)
        {
            throw new ArgumentException($"{height}x{width} is not a whole number of {block}-pixel merged patches.", nameof(height));
        }
        float[] image = new float[3 * height * width];
        bool resize = alwaysResize || srcHeight != height || srcWidth != width;
        for (int c = 0; c < 3; c++)
        {
            Span<float> plane = image.AsSpan(c * height * width, height * width);
            ReadOnlySpan<float> source = rgb.Slice(c * srcHeight * srcWidth, srcHeight * srcWidth);
            if (resize)
            {
                Resample.BilinearPlaneAntialias(source, srcWidth, srcHeight, plane, width, height);
            }
            else
            {
                source.CopyTo(plane);
            }
            for (int i = 0; i < plane.Length; i++)
            {
                plane[i] = (plane[i] - mean[c]) / std[c];
            }
        }
        float[][] temporal = new float[spec.TemporalPatchSize][];
        Array.Fill(temporal, image);
        return VisionPatchPreprocessor.Patchify(temporal, height, width, spec);
    }
}
