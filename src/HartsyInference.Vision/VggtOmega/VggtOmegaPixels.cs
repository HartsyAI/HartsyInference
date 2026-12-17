using HartsyInference.Core.Imaging;

namespace HartsyInference.Vision.VggtOmega;

/// <summary>VGGT-Omega's input: a photo resized to 512 pixels tall on the 16-pixel patch grid (bilinear, antialiased, as upstream's <c>vggt_pixels</c>), as <c>[3, height, width]</c>
/// floats in <c>[0, 1]</c>.
/// <para>Non-commercial: VGGT-Omega is released under a research-only licence; this code is for research use, not for a hosted service.</para></summary>
public static class VggtOmegaPixels
{
    /// <summary>The height every view is resized to.</summary>
    public const int Height = 512;

    /// <summary>The patch size the width is rounded to.</summary>
    public const int Patch = 16;

    /// <summary>The resized width of a <paramref name="width"/> by <paramref name="height"/> photo: its aspect at <see cref="Height"/>, rounded to a patch multiple (half to even, as Python's <c>round</c>).</summary>
    public static int ResizedWidth(int width, int height)
    {
        if (width <= 0 || height <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(width), "A photo needs a positive size.");
        }

        return Math.Max(Patch, (int)Math.Round((double)Height * width / height / Patch) * Patch);
    }

    /// <summary>The photo's RGB24 bytes <paramref name="rgb"/> as <c>[3, 512, ResizedWidth]</c> floats in <c>[0, 1]</c>.</summary>
    public static float[] Prepare(ReadOnlySpan<byte> rgb, int width, int height)
    {
        if (rgb.Length != width * height * 3)
        {
            throw new ArgumentException($"RGB buffer of {rgb.Length} bytes does not fit {width}x{height}.", nameof(rgb));
        }

        int outWidth = ResizedWidth(width, height);
        float[] plane = new float[width * height];
        float[] resized = new float[Height * outWidth];
        float[] result = new float[3 * Height * outWidth];
        for (int c = 0; c < 3; c++)
        {
            for (int i = 0; i < plane.Length; i++)
            {
                plane[i] = rgb[i * 3 + c] / 255f;
            }

            Resample.BilinearPlaneAntialias(plane, width, height, resized, outWidth, Height);
            resized.CopyTo(result.AsSpan(c * Height * outWidth, Height * outWidth));
        }

        return result;
    }
}
