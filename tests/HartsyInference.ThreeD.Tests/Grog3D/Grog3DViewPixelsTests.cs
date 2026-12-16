using HartsyInference.Core.Tensors;
using HartsyInference.ThreeD.Models;
using Xunit;

namespace HartsyInference.ThreeD.Tests.Grog3D;

/// <summary>The DINOv3 input of a scene photo at its own aspect: the square conditioning path generalised to a width and a height.</summary>
[Trait("Category", "Unit")]
public sealed class Grog3DViewPixelsTests
{
    [Fact]
    public void ANonSquareInput_HasTheRequestedHeightAndWidth_AndImageNetColours()
    {
        byte[] rgb = new byte[8 * 6 * 3];
        for (int i = 0; i < 8 * 6; i++)
        {
            rgb[i * 3] = 255;
        }

        using Tensor pixels = Dinov3ImageConditioner.Pixels(rgb, 8, 6, 48, 32);
        Assert.Equal(new TensorShape(1, 3, 32, 48), pixels.Shape);
        ReadOnlySpan<float> data = pixels.AsReadOnlySpan<float>();
        int plane = 32 * 48;
        Assert.Equal((1f - 0.485f) / 0.229f, data[7], 1e-4f);
        Assert.Equal((0f - 0.456f) / 0.224f, data[plane + 7], 1e-4f);
        Assert.Equal((0f - 0.406f) / 0.225f, data[2 * plane + 7], 1e-4f);
    }

    [Fact]
    public void TheSquareCase_IsTheSameAsTheGeneralOne()
    {
        byte[] rgb = new byte[10 * 10 * 3];
        for (int i = 0; i < rgb.Length; i++)
        {
            rgb[i] = (byte)(i * 7);
        }

        using Tensor square = Dinov3ImageConditioner.Pixels(rgb, 10, 10, 16);
        using Tensor general = Dinov3ImageConditioner.Pixels(rgb, 10, 10, 16, 16);
        Assert.True(square.AsReadOnlySpan<float>().SequenceEqual(general.AsReadOnlySpan<float>()));
    }
}
