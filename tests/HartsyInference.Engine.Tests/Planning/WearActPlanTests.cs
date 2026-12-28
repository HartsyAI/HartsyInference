using HartsyInference.Engine.Planning;
using HartsyInference.Engine.Requests;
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
}
