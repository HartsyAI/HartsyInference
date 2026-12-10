using System.Globalization;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Configuration;
using HartsyInference.Tests.Shared;
using HartsyInference.Video.Pipelines;
using Xunit;
using StepSplit = HartsyInference.Video.Pipelines.FastFramesStageTimer.StepSplit;
using FrameTiming = HartsyInference.Video.Pipelines.FastFramesStageTimer.FrameTiming;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The FastFrames stage timer: off unless <c>diagnostics.stageProfile</c> is on, and its lines read the same in every culture.
/// The rollout with the timer on and off is compared in <c>FastFramesUpstreamParityTests</c>, which owns the tiny model.</summary>
[Collection(GlobalKnobStore.Name)]
public sealed class FastFramesStageTimerTests
{
    private const string Path = "cache F32 resident, branches F32, streamed blocks 0 of 30";

    private static readonly FrameTiming Later = new(10,
        [new StepSplit(400, 120, 40, 10, 50, 0.5, 60, 4, KvUploadMs: 25, BlockStreamMs: 100), new StepSplit(410, 125, 41, 11, 52, 0, 62, 5)],
        DecodeMs: 30, CacheMs: 80, WallMs: 1000);

    private static readonly FrameTiming First = new(0, [new StepSplit(100, 30, 5, 3, 20, 2, 15, 1)], DecodeMs: 10, CacheMs: 50, WallMs: 200);

    [Fact]
    public void TheTimerIsOffByDefaultAndHoldsNothing()
    {
        Assert.False(EngineKnobs.StageProfile.Value);
        Assert.False(StageProfiler.Enabled);
        using CpuBackend backend = new();
        Assert.Null(FastFramesStageTimer.StartIfEnabled(backend));
    }

    [Fact]
    public void TheTimerStartsWhenTheStageProfilerIsOn()
    {
        using CpuBackend backend = new();
        using (KnobProfile.Create("fastframes-stage-timer").With(EngineKnobs.StageProfile, true).Push())
            Assert.NotNull(FastFramesStageTimer.StartIfEnabled(backend));
    }

    [Fact]
    public void AFrameLineSplitsEachStepAndCallsTheUnaccountedTimeOther()
    {
        Assert.Equal(
            "[FastFrames] stages frame 10: step0 400.0 ms (self-attn 120.0 [kv-append 40.0, cache upload 25.0], cross-attn 10.0, ffn 50.0,"
            + " text 0.5, block stream 100.0, rest 119.5;"
            + " sdpa token-major 60.0, head-major 4.0) |"
            + " step1 410.0 ms (self-attn 125.0 [kv-append 41.0, cache upload 0.0], cross-attn 11.0, ffn 52.0, text 0.0, block stream 0.0,"
            + " rest 222.0;"
            + " sdpa token-major 62.0, head-major 5.0) |"
            + " decode 30.0 ms | refine 80.0 ms | other 80.0 ms | frame 1000.0 ms",
            InCommaCulture(() => FastFramesStageTimer.FormatFrame(Later)));
        Assert.Contains("| clean pass 50.0 ms |", FastFramesStageTimer.FormatFrame(First), StringComparison.Ordinal);
    }

    [Fact]
    public void TheTotalsLineKeepsFrameZeroApartFromTheLaterFrames()
    {
        Assert.Equal(
            "[FastFrames] stage totals, 2 frames (" + Path + "): frame 0 steps 100.0 ms (self-attn 30.0 [kv-append 5.0, cache upload 0.0],"
            + " cross-attn 3.0,"
            + " ffn 20.0, text 2.0, block stream 0.0, rest 45.0; sdpa token-major 15.0, head-major 1.0) | frames 1+ steps (2) 810.0 ms"
            + " (self-attn 245.0 [kv-append 81.0, cache upload 25.0], cross-attn 21.0, ffn 102.0, text 0.5, block stream 100.0, rest 341.5;"
            + " sdpa token-major 122.0, head-major 9.0)"
            + " | decode 40.0 ms | clean pass 50.0 ms | refine 80.0 ms | frames 1200.0 ms",
            InCommaCulture(() => FastFramesStageTimer.FormatTotals([First, Later], Path)));
    }

    private static string InCommaCulture(Func<string> format)
    {
        CultureInfo saved = CultureInfo.CurrentCulture;
        try
        {
            CultureInfo.CurrentCulture = CultureInfo.GetCultureInfo("de-DE");
            return format();
        }
        finally
        {
            CultureInfo.CurrentCulture = saved;
        }
    }
}
