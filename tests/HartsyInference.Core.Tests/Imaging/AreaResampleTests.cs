using HartsyInference.Core.Imaging;
using Xunit;

namespace HartsyInference.Core.Tests.Imaging;

/// <summary>Pixel-area averaging (<c>Resample.AreaHwc8</c>), the shrink mode of OpenCV's resize.</summary>
public sealed class AreaResampleTests
{
    [Theory]
    [InlineData(2, 1, new float[] { 45.666668f, 175.000015f })]
    [InlineData(2, 3, new float[] { 17f, 145.000015f, 45.666664f, 175f, 74.333328f, 205f })]
    [InlineData(5, 3, new float[] { 11f, 17f, 29f, 145.000015f, 203f, 27f, 45.666664f, 83f, 175f, 221f,
        43f, 74.333328f, 137f, 205f, 239f })]
    public void F32AreaMatchesOpenCvForDecimationEnlargementAndMixedAxes(int width, int height, float[] expected)
    {
        byte[] source = [11, 29, 203, 43, 137, 239];
        float[] pixels = new float[width * height];
        Resample.AreaHwc8OpenCv(source, 3, 2, 1, pixels, width, height);
        for (int i = 0; i < pixels.Length; i++)
            Assert.InRange(pixels[i], expected[i] - 3e-5f, expected[i] + 3e-5f);
    }

    [Fact]
    public void AWholeNumberShrink_IsTheMeanOfEachBlock()
    {
        // 4x2 RGB to 2x1: each output pixel is the mean of a 2x2 block.
        byte[] src =
        [
            10, 20, 30, 20, 40, 60, 100, 0, 255, 110, 10, 5,
            30, 60, 90, 40, 80, 120, 140, 20, 1, 150, 30, 9,
        ];
        byte[] dst = new byte[2 * 1 * 3];

        Resample.AreaHwc8(src, 4, 2, 3, dst, 2, 1);

        Assert.Equal([25, 50, 75, 125, 15, 68], dst);   // (100 + 110 + 140 + 150) / 4 = 125, (0 + 10 + 20 + 30) / 4 = 15, (255 + 5 + 1 + 9) / 4 = 67.5 → 68 (ties to even)
    }

    [Fact]
    public void AFractionalShrink_WeightsPartialPixelsByTheirOverlap()
    {
        // 3 pixels to 2: each output pixel covers 1.5 source pixels, so the middle pixel counts half in each.
        byte[] src = [0, 90, 180];
        byte[] dst = new byte[2];

        Resample.AreaHwc8(src, 3, 1, 1, dst, 2, 1);

        Assert.Equal([30, 150], dst);   // (0 + 0.5 * 90) / 1.5 and (0.5 * 90 + 180) / 1.5
    }

    [Fact]
    public void ASameSizeResize_ChangesNothing()
    {
        byte[] src = [1, 2, 3, 4, 5, 6];
        byte[] dst = new byte[6];

        Resample.AreaHwc8(src, 2, 1, 3, dst, 2, 1);

        Assert.Equal(src, dst);
    }

    [Fact]
    public void WrongBufferSizes_AreRefused() =>
        Assert.Throws<ArgumentException>(() => Resample.AreaHwc8(new byte[5], 2, 1, 3, new byte[3], 1, 1));
}
