using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Planning;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.Video.Encoding;
using Xunit;

namespace HartsyInference.Engine.Tests;

public sealed class WearActPlanTests
{
    private static readonly FfmpegProcessDecoder.StreamInfo Source = new(256, 448, 24000d / 1001, 96);
    private static readonly ImageData Garment = new() { Width = 1, Height = 1, Rgb = [65, 86, 110] };
    private static readonly VideoRequest Request = new()
    {
        Prompt = "Apply the garment.", ReferenceImages = [Garment], DrivingVideo = new VideoClip { Data = [42] },
    };

    [Theory]
    [InlineData(1, 1, 1)]
    [InlineData(3, 1, 5)]
    [InlineData(5, 1, 5)]
    [InlineData(6, 2, 13)]
    [InlineData(13, 2, 13)]
    [InlineData(14, 3, 21)]
    public void PadsOnlyTheLastBlockWhilePreservingRequestedCountAndRate(int frames, int blocks, int padded)
    {
        WearActPlan plan = WearActPlan.Resolve(Request with { Frames = frames }, Source);
        Assert.Equal((256, 448, frames, blocks, padded, Source.Fps),
            (plan.Width, plan.Height, plan.Frames, plan.Blocks, plan.PaddedFrames, plan.Fps));
    }

    [Fact]
    public void RejectsUnsupportedControlsInvalidMediaAndOversizedEncoderPassBeforeLoading()
    {
        Assert.Throws<ArgumentException>(() => WearActPlan.Resolve(Request with { Frames = 97 }, Source));
        Assert.Throws<ArgumentException>(() => WearActPlan.Resolve(Request with { Width = 260, Frames = 5 }, Source));
        Assert.Throws<ArgumentException>(() => WearActPlan.Resolve(Request with { Frames = 96 }, Source));
        Assert.Throws<ArgumentException>(() => WearActPlan.Resolve(Request with { Fps = 24, Frames = 5 }, Source));
        Assert.Throws<ArgumentException>(() => WearActPlan.Resolve(Request with { Steps = 4, Frames = 5 }, Source));
        Assert.Throws<ArgumentException>(() => WearActPlan.Resolve(Request with { ReferenceImages = [], Frames = 5 }, Source));
        Assert.Throws<ArgumentException>(() => WearActPlan.Resolve(
            Request with { ReferenceImages = [Garment with { Rgb = [42] }], Frames = 5 }, Source));
        Assert.Throws<InvalidDataException>(() => WearActPlan.Resolve(Request, Source with { Fps = double.NaN }));
    }

    [Fact]
    public void GarmentUsesBlackPaddingAndDriverUsesFractionalCoverCrop()
    {
        byte[] rgb = new byte[45];
        for (int i = 0; i < 15; i++)
        {
            rgb[3 * i] = (byte)(17 * i % 256);
            rgb[3 * i + 1] = (byte)(31 * i % 256);
            rgb[3 * i + 2] = (byte)(43 * i % 256);
        }
        ImageData image = new() { Rgb = rgb, Width = 5, Height = 3 };
        Assert.Equal(new byte[]
        {
            0, 0, 0, 0, 0, 0, 0, 0, 0,
            39, 71, 58, 66, 120, 71, 93, 114, 139,
            145, 105, 167, 172, 154, 55, 199, 148, 87,
            0, 0, 0, 0, 0, 0, 0, 0, 0,
        }, WearActImagePreprocessing.PadGarment(image, 3, 4));
        Assert.Equal(new byte[]
        {
            21, 39, 54, 34, 62, 86, 47, 85, 118,
            74, 136, 28, 87, 159, 60, 100, 182, 92,
            138, 156, 70, 151, 179, 30, 164, 202, 62,
            191, 93, 164, 204, 116, 4, 217, 139, 36,
        }, WearActImagePreprocessing.FitDriver(image, 3, 4));
    }

    [Fact]
    public void NoiseDrawFollowsTorchFrameOrderAndBfloatRounding()
    {
        using Tensor output = new(new TensorShape([1L, 2, 3, 1, 1]), DType.F32);
        WearActModels.DrawNoise(output, shape =>
        {
            Assert.Equal(new TensorShape([1L, 3, 2, 1, 1]), shape);
            Tensor noise = new(shape, DType.F32);
            new float[] { 1.001f, 2.002f, 3.003f, -4.004f, 5.005f, 6.006f }.CopyTo(noise.AsSpan<float>());
            return noise;
        }, CancellationToken.None);
        Assert.Equal(new float[] { 1, 3, 5, 2, -4, 6 }, output.AsReadOnlySpan<float>().ToArray());
    }
}
