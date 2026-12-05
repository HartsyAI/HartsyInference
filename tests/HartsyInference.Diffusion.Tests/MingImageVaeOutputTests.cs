using HartsyInference.Diffusion.Models.Vae;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The Ming-Image decoded-channel mapping (inclusionAI/Ming-Image@041945f5, see <see cref="MingImageVaeOutput"/>). The
/// <c>ToUnit</c> cases check the mapping values; the constant cases only pin the cited numbers.</summary>
public sealed class MingImageVaeOutputTests
{
    [Fact]
    public void Constants_DeclareTheFourthChannelAsAlpha()
    {
        Assert.Equal(4, MingImageVaeOutput.Channels);
        Assert.Equal(3, MingImageVaeOutput.AlphaChannel);
    }

    [Theory]
    [InlineData(-1f, 0f)]
    [InlineData(0f, 0.5f)]
    [InlineData(1f, 1f)]
    [InlineData(-3f, 0f)]
    [InlineData(3f, 1f)]
    public void ToUnit_MapsTheDecoderRangeOntoPixels_AndClamps(float decoded, float expected)
    {
        Assert.Equal(expected, MingImageVaeOutput.ToUnit(decoded), precision: 6);
    }

    [Fact]
    public void VaeConfig_MingImage_HasTheCitedScaleAndZeroShift()
    {
        Assert.Equal(8.0064f, VaeConfig.MingImage.ScalingFactor);
        Assert.Equal(0f, VaeConfig.MingImage.ShiftFactor);
    }
}
