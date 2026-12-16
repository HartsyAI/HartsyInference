using HartsyInference.Vision.VggtOmega;

namespace HartsyInference.Vision.Tests.VggtOmega;

/// <summary>VGGT-Omega's photo preparation: 512 tall, the width on the 16-pixel grid with Python's half-to-even rounding, colours in <c>[0, 1]</c> in channel-first order.</summary>
[Trait("Category", "Unit")]
public sealed class VggtOmegaPixelsTests
{
    [Theory]
    [InlineData(1000, 1000, 512)]
    [InlineData(4000, 3000, 688)]   // 682.67 -> 43 patches
    [InlineData(3000, 4000, 384)]   // 384 exactly
    [InlineData(1920, 1080, 912)]   // 910.2 -> 57 patches
    [InlineData(100, 4000, 16)]     // never below one patch
    public void TheWidth_IsTheAspectAtFiveHundredTwelve_OnTheSixteenPixelGrid(int width, int height, int expected)
    {
        Assert.Equal(expected, VggtOmegaPixels.ResizedWidth(width, height));
    }

    [Fact]
    public void AHalfPatchWidth_RoundsToEven_AsPythonDoes()
    {
        // 512 * w / h / 16 = 32 * w / h: 2.5 patches (5:64) rounds to 2, 3.5 patches (7:64) to 4.
        Assert.Equal(2 * 16, VggtOmegaPixels.ResizedWidth(5, 64));
        Assert.Equal(4 * 16, VggtOmegaPixels.ResizedWidth(7, 64));
    }

    [Fact]
    public void APlainColour_StaysThatColour_InChannelFirstOrder()
    {
        byte[] rgb = new byte[40 * 30 * 3];
        for (int i = 0; i < 40 * 30; i++)
        {
            rgb[i * 3] = 255;
            rgb[i * 3 + 1] = 51;
            rgb[i * 3 + 2] = 0;
        }

        float[] pixels = VggtOmegaPixels.Prepare(rgb, 40, 30);
        int width = VggtOmegaPixels.ResizedWidth(40, 30);
        Assert.Equal(3 * 512 * width, pixels.Length);
        int plane = 512 * width;
        for (int i = 0; i < plane; i += 97)
        {
            Assert.Equal(1f, pixels[i], 1e-5f);
            Assert.Equal(0.2f, pixels[plane + i], 1e-5f);
            Assert.Equal(0f, pixels[2 * plane + i], 1e-5f);
        }
    }

    [Fact]
    public void ABufferThatDoesNotFit_IsRefused()
    {
        Assert.Throws<ArgumentException>(() => VggtOmegaPixels.Prepare(new byte[10], 4, 4));
    }
}
