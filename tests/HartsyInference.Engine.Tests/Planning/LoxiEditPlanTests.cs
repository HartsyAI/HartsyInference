using HartsyInference.Engine.Planning;
using HartsyInference.Engine.Requests;
using HartsyInference.Video.Encoding;
using Xunit;

namespace HartsyInference.Engine.Tests;

public sealed class LoxiEditPlanTests
{
    private static readonly FfmpegProcessDecoder.StreamInfo Source = new(832, 480, 24000d / 1001, 28);
    private static readonly ImageData Reference = new() { Width = 1, Height = 1, Rgb = [1, 2, 3] };
    private static readonly VideoRequest Request = new()
    {
        Prompt = "", ReferenceImages = [Reference], DrivingVideo = new VideoClip { Data = [42] },
    };

    [Theory]
    [InlineData(5, 5, 5_750_784_000L)]
    [InlineData(8, 5, 5_750_784_000L)]
    [InlineData(9, 9, 6_900_940_800L)]
    [InlineData(13, 13, 8_051_097_600L)]
    [InlineData(17, 17, 9_201_254_400L)]
    [InlineData(28, 25, 9_201_254_400L)]
    public void CompletePrefixBoundsHistoryAcrossBothExperts(int requested, int used, long bytes)
    {
        VideoRequest request = Request with { Frames = requested, Steps = 4, Seed = 43 };
        (LoxiEditPlan? plan, VideoPlanIssue? issue) = LoxiEditPlan.Resolve(request, Source, LoxiEditPlan.Pinned);
        Assert.Null(issue);
        Assert.NotNull(plan);
        Assert.Equal(used, plan.Frames);
        Assert.Equal(requested - used, plan.TrailingFrames);
        Assert.Equal((used - 1) / 4, plan.Chunks);
        Assert.Equal(4, plan.Steps);
        Assert.Equal(Source.Fps, plan.Fps);
        Assert.Equal(1560, plan.TokensPerFrame);
        Assert.Equal(bytes, plan.HistoryBytes);
    }

    [Fact]
    public void ExplicitGridUsesItsOwnTokenCountAndRetainsSourceTiming()
    {
        LoxiEditHashes hashes = LoxiEditPlan.Pinned;
        VideoRequest request = Request with { Width = 48, Height = 32, Fps = 24 };
        (LoxiEditPlan? plan, VideoPlanIssue? issue) = LoxiEditPlan.Resolve(request,
            Source with { Fps = 24 }, hashes with { High = hashes.High.ToUpperInvariant() });
        Assert.Null(issue);
        Assert.NotNull(plan);
        Assert.Equal(hashes, plan.Artifacts);
        Assert.Equal((48, 32, 6), (plan.Width, plan.Height, plan.TokensPerFrame));
        Assert.Equal((25, 3), (plan.Frames, plan.TrailingFrames));
        Assert.Equal(35_389_440L, plan.HistoryBytes);
    }

    [Fact]
    public void DigestsAreSpecificToEachRole()
    {
        LoxiEditHashes pinned = LoxiEditPlan.Pinned;
        Reject("expert_high", Request, hashes: pinned with { High = pinned.Low, Low = pinned.High });
        Reject("expert_high", Request, hashes: pinned with { High = "high_noise_model/diffusion_pytorch_model.safetensors" });
        Reject("expert_low", Request, hashes: pinned with { Low = pinned.High });
        Reject("vae", Request, hashes: pinned with { Vae = pinned.Vae[..32] });
        Reject("context", Request, hashes: pinned with { Context = new string('0', 64) });
    }

    [Fact]
    public void RejectsMissingOrAmbiguousMediaAndMalformedPayloads()
    {
        Reject("reference", Request with { ReferenceImages = null });
        Reject("reference", Request with { ReferenceImages = [Reference, Reference] });
        Reject("reference", Request with { ReferenceImages = [Reference with { Alpha = [255] }] });
        Reject("reference", Request with { ReferenceImages = [Reference with { Rgb = [0] }] });
        Reject("reference", Request with { ReferenceImages = [Reference with { Width = int.MaxValue, Height = int.MaxValue }] });
        Reject("driving", Request with { DrivingVideo = null });
        Reject("driving", Request with { DrivingVideo = new VideoClip { Data = [] } });
        Reject("driving", Request, Source with { Fps = double.NaN });
        Reject("driving", Request, Source with { Width = 0 });
    }

    [Fact]
    public void RefusesChangesToScheduleDurationOrGridOutsideTheContract()
    {
        Reject("frames", Request, Source with { FrameCount = 4 });
        Reject("frames", Request with { Frames = 4 });
        Reject("frames", Request with { Frames = 29 });
        Reject("steps", Request with { Steps = 3 });
        Reject("fps", Request with { Fps = 24 });
        Reject("grid", Request with { Width = 481 });
        Reject("grid", Request with { Height = -16 });
        Reject("grid", Request with { Height = int.MaxValue - 15, Width = int.MaxValue - 15 });
        Reject("prompt", Request with { Prompt = "change background" });
        Reject("prompt", Request with { NegativePrompt = "noise" });
    }

    [Fact]
    public void RejectsUnconsumedVideoAndSamplingControls()
    {
        Reject("controls", Request with { CfgScale = 1 });
        Reject("controls", Request with { VideoSwapPercent = 0.5 });
        Reject("controls", Request with { VideoBoomerang = true });
        Reject("controls", Request with { InitImage = Reference });
        Reject("controls", Request with { DrivingMaskVideo = Request.DrivingVideo });
        Reject("controls", Request with { Controls = [new VideoControl { Model = "pose", Video = Request.DrivingVideo! }] });
        Reject("controls", Request with { Extra = new Dictionary<string, object> { ["upscale"] = 2 } });
    }

    private static void Reject(string code, VideoRequest request,
        FfmpegProcessDecoder.StreamInfo? source = null, LoxiEditHashes? hashes = null)
    {
        (LoxiEditPlan? plan, VideoPlanIssue? issue) = LoxiEditPlan.Resolve(request, source ?? Source, hashes ?? LoxiEditPlan.Pinned);
        Assert.Null(plan);
        Assert.NotNull(issue);
        Assert.Equal(VideoPlanIssueSeverity.Error, issue.Severity);
        Assert.Equal("video.loxi." + code, issue.Code);
    }
}
