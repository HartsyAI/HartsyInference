using HartsyInference.Core.Exceptions;
using HartsyInference.Video.Pipelines;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

public sealed class SeedVr2AreaTests
{
    private const long Headroom = (1536L + 384) << 20;

    [Fact]
    public void ExplicitDefaultSizeIsPreservedOrRefused()
    {
        SeedVr2RestoreOptions automatic = new();
        SeedVr2RestoreOptions requested = automatic with { TargetArea = automatic.TargetArea };
        long required = Headroom + 1280L * 720 * 4500;
        Assert.True(automatic.AutomaticTarget);
        Assert.False(requested.AutomaticTarget);
        Assert.Equal(requested.TargetArea, SeedVr2RestorePipeline.SelectArea(requested, 1, 16, 9, true, required, "cuda:1"));
        OutOfVramException error = Assert.Throws<OutOfVramException>(() =>
            SeedVr2RestorePipeline.SelectArea(requested, 1, 16, 9, true, required - 1, "cuda:1"));
        Assert.Contains("1280 by 720", error.Message);
        Assert.Contains("cuda:1", error.Message);
        Assert.Contains("Free 1 MiB", error.Message);
    }

    [Theory]
    [InlineData(2, 25, 5, true)]
    [InlineData(13, 6, 9, false)]
    [InlineData(1, 25, 1, true)]
    public void AutomaticAreaUsesActualCroppedPixelsAndPaddedFrameCount(int frames, int clip, int chunk, bool bf16)
    {
        SeedVr2RestoreOptions options = new() { ClipFrames = clip };
        long perPixel = chunk * (bf16 ? 4500L : 9000L);
        long free = Headroom + perPixel * 512 * 512;
        long area = SeedVr2RestorePipeline.SelectArea(options, frames, 19, 11, bf16, free, "cuda:0");
        Assert.Equal(chunk, options.ChunkLength(frames));
        Assert.InRange(area, 256L * 256, options.TargetArea - 1);
        SeedVr2Preprocess.FrameSize crop = SeedVr2Preprocess.Geometry(19, 11, area);
        SeedVr2Preprocess.FrameSize larger = SeedVr2Preprocess.Geometry(19, 11, area + 1);
        Assert.True(Headroom + perPixel * crop.CropW * crop.CropH <= free);
        Assert.True(Headroom + perPixel * larger.CropW * larger.CropH > free);
    }

    [Fact]
    public void PressureDoesNotForceAnUnaffordableMinimum()
    {
        Assert.Throws<OutOfVramException>(() =>
            SeedVr2RestorePipeline.SelectArea(new(), 1, 16, 16, false, 0, "cuda:0"));
        Assert.Throws<OutOfVramException>(() =>
            SeedVr2RestorePipeline.SelectArea(new(), 1, 16, 16, false, Headroom + 256L * 256 * 9000 - 1, "cuda:0"));
    }

    [Fact]
    public void SmallExplicitTargetUsesTheSameCropAsPreprocessing()
    {
        SeedVr2RestoreOptions options = new() { TargetArea = 130 * 130 };
        long free = Headroom + 128L * 128 * 9000;
        long area = SeedVr2RestorePipeline.SelectArea(options, 1, 16, 16, false, free, "cuda:0");
        Assert.Equal(options.TargetArea, area);
        SeedVr2Preprocess.Result output = SeedVr2Preprocess.Run([new byte[16 * 16 * 3]], 16, 16, area);
        Assert.Equal((128, 128), (output.Width, output.Height));
        Assert.Throws<ArgumentException>(() => SeedVr2RestorePipeline.SelectArea(
            options with { TargetArea = 128 }, 1, 16, 16, false, free, "cuda:0"));
    }
}
