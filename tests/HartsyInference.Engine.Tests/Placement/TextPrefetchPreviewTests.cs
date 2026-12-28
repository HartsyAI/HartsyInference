using HartsyInference.Core.Memory.Vram;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;

namespace HartsyInference.Engine.Tests.Placement;

public sealed class TextPrefetchPreviewTests
{
    private static readonly MemoryPolicy Required = new() { Prefetch = "on" };
    private static readonly TextRequest Request = new() { Messages = [], Memory = Required, Placement = "auto" };
    private static readonly TextPlacement SmallCache = new(TextPlacementMode.Offload, true, ["cuda:1"], 1L << 20,
        2L << 30, 3L << 30, "Fits without prefetch.")
    {
        CpuExperts = true, CanPrefetchExperts = false, ContextTokens = 4096, AssumedContext = true,
        HostRequiredBytes = 35, HostAvailableBytes = 60, CommitBytes = 40, CommitAvailableBytes = 75,
        DeviceBudgets = [new("cuda:1", 2L << 30, 3L << 30, 1L << 28)],
    };

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void InsufficientCachePreservesCurrentProbesAndRefusesExecution(bool warm)
    {
        TextPlacementCandidate previous = TextPlacementCandidate.Capture("cuda:0",
            SmallCache with { Devices = ["cuda:0"], Feasible = false, Reason = "No room." });
        TextRequest input = Request with { AutoCandidates = [previous, TextPlacementCandidate.Capture("cuda:1", SmallCache)] };
        TextPlacement plan = warm
            ? SmallCache with { AutoCandidates = [TextPlacementCandidate.Capture("cuda:2", SmallCache)] }
            : ExpertOffloadSetup.CheckPrefetch(SmallCache, Required, autoCandidate: true);

        MemoryFit fit = Assert.IsType<MemoryFit>(MemoryEstimationService.PreviewPrefetchRefusal(plan, input, VramTier.Balanced));
        Assert.Equal(MemoryFitVerdict.Unknown, fit.Verdict);
        Assert.Equal(VramTier.Balanced, fit.EffectiveTier);
        Assert.Contains("complete expert", fit.Reason);
        TextPlacement rejected = Assert.IsType<TextPlacement>(fit.Placement);
        Assert.False(rejected.Feasible);
        Assert.False(rejected.TelemetryMissing);
        Assert.Equal(2, rejected.AutoCandidates.Count);
        Assert.Same(previous, rejected.AutoCandidates[0]);
        TextPlacementCandidate current = rejected.AutoCandidates[1];
        Assert.Equal("cuda:1", current.Primary);
        Assert.False(current.Feasible);
        Assert.Equal(fit.Reason, current.Reason);
        Assert.True(current.AssumedContext);
        Assert.Equal(SmallCache.ContextTokens, current.ContextTokens);
        Assert.Equal(SmallCache.HostRequiredBytes, current.HostRequiredBytes);
        Assert.Equal(SmallCache.CommitBytes, current.CommitBytes);
        Assert.Equal(SmallCache.RequiredBytes, Assert.Single(current.DeviceBudgets!).RequiredBytes);
        Assert.True(input.AutoCandidates[1].Feasible);
        Assert.Equal(warm, plan.Feasible);
        Assert.Throws<NotSupportedException>(() => TextService.ValidateReuse(SmallCache, Required, input));
        Assert.Throws<NotSupportedException>(() => ExpertOffloadSetup.CheckPrefetch(SmallCache, Required));
    }

    [Fact]
    public void ForcedSplitRetainsTheSelectedRanksAndLayerCuts()
    {
        TextRequest input = Request with { Placement = "split", Device = "cuda:1+cuda:0" };
        TextPlacement split = SmallCache with
        {
            Mode = TextPlacementMode.Split, Devices = ["cuda:1", "cuda:0"],
            Stages = [new("cuda:1", 0, 3), new("cuda:0", 3, 4)],
            DeviceBudgets = [new("cuda:1", 150, 170, 5), new("cuda:0", 10, 25, 5)],
            RequiredBytes = 160, AvailableBytes = 195,
        };
        TextPlacement cold = ExpertOffloadSetup.CheckPrefetch(split, Required, autoCandidate: true);
        MemoryFit fit = Assert.IsType<MemoryFit>(MemoryEstimationService.PreviewPrefetchRefusal(cold, input, VramTier.Auto));
        TextPlacementCandidate candidate = Assert.Single(fit.Placement!.AutoCandidates);
        Assert.Equal(input.Device, candidate.DeviceKey);
        Assert.Equal("cuda:1", candidate.Primary);
        Assert.Equal(TextPlacementMode.Split, candidate.Mode);
        Assert.Equal(split.Stages, candidate.Stages);
        Assert.Equal(split.DeviceBudgets, candidate.DeviceBudgets);
        Assert.Throws<NotSupportedException>(() => ExpertOffloadSetup.CheckPrefetch(split, Required));
    }

    [Fact]
    public void RealMemoryShortageAndSupportedRequestsKeepTheirOwnVerdicts()
    {
        TextPlacement shortage = SmallCache with { Feasible = false, Reason = "Insufficient RAM." };
        Assert.Null(MemoryEstimationService.PreviewPrefetchRefusal(shortage, Request, VramTier.Auto));
        Assert.Equal(MemoryFitVerdict.Infeasible, MemoryEstimationService.FitFromPlacement(shortage, VramTier.Auto).Verdict);
        Assert.Null(MemoryEstimationService.PreviewPrefetchRefusal(SmallCache with { CanPrefetchExperts = true },
            Request, VramTier.Auto));
        Assert.Null(MemoryEstimationService.PreviewPrefetchRefusal(SmallCache,
            Request with { Memory = Required with { Prefetch = "off" } }, VramTier.Auto));
    }
}
