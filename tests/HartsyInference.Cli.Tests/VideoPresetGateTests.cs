using HartsyInference.Cli.Commands;
using Xunit;

namespace HartsyInference.Cli.Tests;

/// <summary>What <c>hartsy video --preset</c> refuses before anything loads.</summary>
public sealed class VideoPresetGateTests
{
    [Fact]
    public void NoPresetAndNoPresetOptionsPasses() => Assert.Null(VideoPresetGate.Refusal(null, null, null, noVoidPrep: false));

    [Fact]
    public void TheOrbitPresetWithAStillPasses()
    {
        Assert.Null(VideoPresetGate.Refusal("h3-splat-orbit", "subject.png", null, noVoidPrep: false));
        Assert.Null(VideoPresetGate.Refusal("H3-Splat-Orbit", "subject.png", null, noVoidPrep: true));
    }

    [Fact]
    public void AnUnknownPresetIsRefusedByName()
    {
        string? refusal = VideoPresetGate.Refusal("turntable", "subject.png", null, noVoidPrep: false);
        Assert.NotNull(refusal);
        Assert.Contains("turntable", refusal);
        Assert.Contains("h3-splat-orbit", refusal);
    }

    [Fact]
    public void TheOrbitNeedsAStill() =>
        Assert.Contains("--init-image", VideoPresetGate.Refusal("h3-splat-orbit", null, null, noVoidPrep: false));

    [Fact]
    public void TheOrbitTakesNoEndFrame() =>
        Assert.Contains("--end-frame", VideoPresetGate.Refusal("h3-splat-orbit", "subject.png", "end.png", noVoidPrep: false));

    [Fact]
    public void NoVoidPrepWithoutThePresetIsRefused() =>
        Assert.Contains("--no-void-prep", VideoPresetGate.Refusal(null, null, null, noVoidPrep: true));
}
