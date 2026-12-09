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

    [Fact]
    public void ToUnit_MatchesTheImagePostProcessorMapping_ForEveryChannelValue()
    {
        // The production path (ImagePostProcessor, RGB and alpha bytes) and ToUnit must agree, value for value.
        using HartsyInference.Core.Tensors.Tensor image = new(new HartsyInference.Core.Tensors.TensorShape(1, 4, 1, 1), HartsyInference.Core.Tensors.DType.F32);
        float[] samples = [-3f, -1f, -0.25f, 0f, 0.001f, 0.5f, 1f, 3f];
        for (int i = 0; i < samples.Length; i++)
        {
            image.AsSpan<float>().Clear();
            image.AsSpan<float>()[3] = samples[i];
            byte[]? alpha = HartsyInference.Diffusion.Utilities.ImagePostProcessor.TensorToChannelBytes(image, MingImageVaeOutput.AlphaChannel);
            Assert.NotNull(alpha);
            Assert.Equal((byte)(MingImageVaeOutput.ToUnit(samples[i]) * 255f + 0.5f), alpha![0]);
        }
    }
}
