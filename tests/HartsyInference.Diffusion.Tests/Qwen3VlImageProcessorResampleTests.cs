using HartsyInference.Core.Imaging;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.TextEncoders;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The opt-in resample choice of <see cref="Qwen3VlImageProcessor"/> (Dexter-1's processor shrinks with
/// <c>F.interpolate(mode="bilinear", antialias=True)</c>): it equals the shared antialiased plane resize followed by the normalization, differs from
/// the plain bilinear default on a shrink, and leaves the default as it was.</summary>
public sealed class Qwen3VlImageProcessorResampleTests
{
    private static readonly float[] Half = [0.5f, 0.5f, 0.5f];

    private static Tensor Stripes(int height, int width)
    {
        Tensor image = new(new TensorShape(3, height, width), DType.F32);
        Span<float> values = image.AsSpan<float>();
        for (int c = 0; c < 3; c++)
        {
            for (int y = 0; y < height; y++)
            {
                for (int x = 0; x < width; x++)
                {
                    values[(((c * height) + y) * width) + x] = ((x + y + c) % 2 == 0 ? 1f : 0f) * (0.5f + (0.1f * c));
                }
            }
        }
        return image;
    }

    private static float[] Patches(VisionResample resample, Tensor image, int height, int width)
    {
        Qwen3VlImageProcessor processor = new(Qwen3VlVisionConfig.Qwen3Vl8B, imageMean: Half, imageStd: Half, resample: resample);
        (Tensor pixels, _, _, _) = processor.Preprocess([image, image], height, width);
        using (pixels)
        {
            return pixels.AsReadOnlySpan<float>().ToArray();
        }
    }

    [Fact]
    public void Antialias_EqualsTheSharedPlaneResizeThenTheNormalization()
    {
        const int srcH = 96, srcW = 160, dstH = 32, dstW = 64;
        using Tensor image = Stripes(srcH, srcW);
        float[] patches = Patches(VisionResample.BilinearAntialias, image, dstH, dstW);

        // The expected patches: each plane resized by the shared resize and normalized, repeated across the temporal patch,
        // then cut by the shared patchifier.
        VisionPatchSpec spec = new(16, 2, 2, 3);
        float[] plain = new float[3 * dstH * dstW];
        for (int c = 0; c < 3; c++)
        {
            float[] plane = new float[dstH * dstW];
            Resample.BilinearPlaneAntialias(image.AsReadOnlySpan<float>().Slice(c * srcH * srcW, srcH * srcW), srcW, srcH, plane, dstW, dstH);
            for (int i = 0; i < plane.Length; i++)
            {
                plain[(c * dstH * dstW) + i] = (plane[i] - 0.5f) / 0.5f;
            }
        }
        using Tensor expected = VisionPatchPreprocessor.Patchify([plain, plain], dstH, dstW, spec);
        Assert.Equal(expected.AsReadOnlySpan<float>().ToArray(), patches);
    }

    [Fact]
    public void TheDefaultIsStillThePlainHalfPixelBilinearItAlwaysWas_BitForBit()
    {
        const int srcH = 70, srcW = 90, dstH = 32, dstW = 64;
        using Tensor image = Stripes(srcH, srcW);
        float[] src = image.AsReadOnlySpan<float>().ToArray();
        float[] plain = new float[3 * dstH * dstW];
        for (int c = 0; c < 3; c++)
        {
            for (int y = 0; y < dstH; y++)
            {
                double sy = ((y + 0.5) * srcH / dstH) - 0.5;
                int y0 = (int)Math.Floor(sy);
                double fy = sy - y0;
                for (int x = 0; x < dstW; x++)
                {
                    double sx = ((x + 0.5) * srcW / dstW) - 0.5;
                    int x0 = (int)Math.Floor(sx);
                    double fx = sx - x0;
                    float At(int yy, int xx) => src[(c * srcH * srcW) + (Math.Clamp(yy, 0, srcH - 1) * srcW) + Math.Clamp(xx, 0, srcW - 1)];
                    double top = At(y0, x0) + ((At(y0, x0 + 1) - At(y0, x0)) * fx);
                    double bottom = At(y0 + 1, x0) + ((At(y0 + 1, x0 + 1) - At(y0 + 1, x0)) * fx);
                    plain[(c * dstH * dstW) + (y * dstW) + x] = ((float)(top + ((bottom - top) * fy)) - 0.5f) / 0.5f;
                }
            }
        }
        using Tensor expected = VisionPatchPreprocessor.Patchify([plain, plain], dstH, dstW, new VisionPatchSpec(16, 2, 2, 3));

        Assert.Equal(expected.AsReadOnlySpan<float>().ToArray(), Patches(VisionResample.Bilinear, image, dstH, dstW));
    }

    [Fact]
    public void Antialias_DiffersFromPlainBilinearOnAShrink_AndTheDefaultIsPlain()
    {
        using Tensor image = Stripes(96, 160);

        float[] smooth = Patches(VisionResample.BilinearAntialias, image, 32, 64);
        float[] plain = Patches(VisionResample.Bilinear, image, 32, 64);

        Assert.NotEqual(smooth, plain);
        // A checkerboard shrunk by three averages out: the antialiased values sit near the middle, plain bilinear keeps the extremes.
        Assert.True(smooth.Max() - smooth.Min() < plain.Max() - plain.Min());
        Assert.Equal(plain, Patches(VisionResample.Bilinear, image, 32, 64));
    }

    [Fact]
    public void BicubicPil8_EqualsPilBicubicOnTheEightBitPictureThenTheNormalization()
    {
        const int srcH = 96, srcW = 160, dstH = 32, dstW = 64;
        byte[] bytes = new byte[srcH * srcW * 3];
        uint state = 12345;
        for (int i = 0; i < bytes.Length; i++)
        {
            state = (state * 1664525u) + 1013904223u;
            bytes[i] = (byte)(state >> 24);
        }
        using Tensor image = new(new TensorShape(3, srcH, srcW), DType.F32);
        Span<float> values = image.AsSpan<float>();
        for (int i = 0; i < srcH * srcW; i++)
        {
            for (int c = 0; c < 3; c++)
            {
                values[(c * srcH * srcW) + i] = bytes[(i * 3) + c] / 255f;
            }
        }
        byte[] resized = new byte[dstH * dstW * 3];
        Resample.BicubicPil8(bytes, srcW, srcH, 3, resized, dstW, dstH);
        float[] plane = new float[3 * dstH * dstW];
        for (int i = 0; i < dstH * dstW; i++)
        {
            for (int c = 0; c < 3; c++)
            {
                plane[(c * dstH * dstW) + i] = ((resized[(i * 3) + c] / 255f) - 0.5f) / 0.5f;
            }
        }
        using Tensor expected = VisionPatchPreprocessor.Patchify([plane, plane], dstH, dstW, new VisionPatchSpec(16, 2, 2, 3));

        float[] patches = Patches(VisionResample.BicubicPil8, image, dstH, dstW);

        Assert.Equal(expected.AsReadOnlySpan<float>().ToArray(), patches);
        Assert.NotEqual(patches, Patches(VisionResample.Bilinear, image, dstH, dstW));
    }
}
