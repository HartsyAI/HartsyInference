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
    public void TheSquareOverload_GivesASquareInput_WithTheColoursInPlace()
    {
        // left half pure red, right half pure blue: a resize keeps each side's colour at its far edge, and the planes are R, G, B in that order
        byte[] rgb = new byte[10 * 10 * 3];
        for (int y = 0; y < 10; y++)
        {
            for (int x = 0; x < 10; x++)
            {
                int i = (y * 10 + x) * 3;
                if (x < 5)
                {
                    rgb[i] = 255;
                }
                else
                {
                    rgb[i + 2] = 255;
                }
            }
        }

        using Tensor square = Dinov3ImageConditioner.Pixels(rgb, 10, 10, 16);

        Assert.Equal(new TensorShape(1, 3, 16, 16), square.Shape);
        ReadOnlySpan<float> data = square.AsReadOnlySpan<float>();
        int plane = 16 * 16, left = 8 * 16, right = 8 * 16 + 15;
        Assert.Equal((1f - 0.485f) / 0.229f, data[left], 1e-3f);
        Assert.Equal((0f - 0.456f) / 0.224f, data[plane + left], 1e-3f);
        Assert.Equal((0f - 0.406f) / 0.225f, data[2 * plane + left], 1e-3f);
        Assert.Equal((0f - 0.485f) / 0.229f, data[right], 1e-3f);
        Assert.Equal((1f - 0.406f) / 0.225f, data[2 * plane + right], 1e-3f);
    }
}
