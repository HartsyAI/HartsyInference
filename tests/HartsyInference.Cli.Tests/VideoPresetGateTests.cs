using HartsyInference.Cli.Commands;
using Spectre.Console.Cli;
using Xunit;

namespace HartsyInference.Cli.Tests;

/// <summary>What <c>hartsy video --preset</c> refuses before anything loads or downloads.</summary>
public sealed class VideoPresetGateTests
{
    private const string H3 = "minimax-h3";

    [Fact]
    public void NoPresetAndNoPresetOptionsPasses() => Assert.Null(VideoPresetGate.Refusal(new VideoCommand.Settings()));

    [Fact]
    public void TheOrbitPresetOnMiniMaxH3WithAStillPasses()
    {
        Assert.Null(VideoPresetGate.Refusal(Orbit()));
        Assert.Null(VideoPresetGate.Refusal(Orbit(preset: "H3-Splat-Orbit", noVoidPrep: true)));
        Assert.Null(VideoPresetGate.Refusal(Orbit(width: 512, height: 768)));
    }

    [Fact]
    public void AModelPathWithoutAModelIdIsLeftToTheEnginesProfileCheck() =>
        Assert.Null(VideoPresetGate.Refusal(Orbit(model: null, modelPath: "fl2va.safetensors")));

    [Theory]
    [InlineData("wan2.2-i2v-a14b")]
    [InlineData("ltx-video")]
    [InlineData("duo-v1-causal")]
    public void AModelThatIsNotMiniMaxH3IsRefusedByName(string model)
    {
        string? refusal = VideoPresetGate.Refusal(Orbit(model));
        Assert.NotNull(refusal);
        Assert.Contains(model, refusal);
    }

    [Fact]
    public void AnUnknownPresetIsRefusedByName()
    {
        string? refusal = VideoPresetGate.Refusal(Orbit(preset: "turntable"));
        Assert.NotNull(refusal);
        Assert.Contains("turntable", refusal);
        Assert.Contains("h3-splat-orbit", refusal);
    }

    [Fact]
    public void TheOrbitNeedsAStill() => Assert.Contains("--init-image", VideoPresetGate.Refusal(Orbit(initImage: null)));

    [Fact]
    public void TheOrbitTakesNoEndFrame() => Assert.Contains("--end-frame", VideoPresetGate.Refusal(Orbit(endFrame: "end.png")));

    [Fact]
    public void OneSideOfTheCanvasAloneIsRefused()
    {
        Assert.Contains("--width", VideoPresetGate.Refusal(Orbit(width: 512)));
        Assert.Contains("--height", VideoPresetGate.Refusal(Orbit(height: 512)));
    }

    [Fact]
    public void ChainingIsRefused()
    {
        Assert.Contains("--chain-frames", VideoPresetGate.Refusal(Orbit(chainFrames: 248)));
        Assert.Contains("--chain-seconds", VideoPresetGate.Refusal(Orbit(chainSeconds: 10)));
    }

    [Fact]
    public void RestoreIsRefused() => Assert.Contains("--restore", VideoPresetGate.Refusal(Orbit(restore: true)));

    [Fact]
    public void NoVoidPrepWithoutThePresetIsRefused() =>
        Assert.Contains("--no-void-prep", VideoPresetGate.Refusal(new VideoCommand.Settings { NoVoidPrep = true }));

    private static VideoCommand.Settings Orbit(string? model = H3, string? preset = "h3-splat-orbit", string? initImage = "subject.png",
        string? endFrame = null, int? width = null, int? height = null, int? chainFrames = null, double? chainSeconds = null,
        bool restore = false, bool noVoidPrep = false, string? modelPath = null) =>
        new()
        {
            Model = model ?? "",
            ModelPath = modelPath,
            Preset = preset,
            InitImage = initImage,
            EndFrame = endFrame,
            Width = width,
            Height = height,
            ChainFrames = chainFrames,
            ChainSeconds = chainSeconds,
            Restore = new FlagValue<string> { IsSet = restore },
            NoVoidPrep = noVoidPrep,
        };
}
