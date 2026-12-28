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
    public void WarmRefusalUsesNewPromptAndIncrementalBudgetsButKeepsTheAttachedCache()
    {
        const long GiB = 1L << 30;
        LoadedModelPlacement slot = new("cuda:1", "existing.gguf", SmallCache);
        TextRequest input = Request with
        {
            Device = "cuda:1", RawTokenIds = [1, 2, 3, 4], MaxTokens = 128,
            Memory = Required with { VramReserve = "2GiB" },
        };
        TextPlacement refreshed = Assert.IsType<TextPlacement>(TextService.WarmPrefetchRefusal(slot, input,
            (resident, work, live) =>
            {
                Assert.True(live);
                Assert.Same(slot, resident);
                Assert.Same(input, work);
                TextPlacement context = TextService.CheckQwen4Context(resident.Placement, work.RawTokenIds!.Count,
                    work.MaxTokens, 8192, 1024);
                TextPlacement run = TextService.ForecastQwen4Run(context, [new(250, 50, 80, 5 * GiB)],
                    work.Memory!.VramReserveBytes!.Value, 630);
                return TextService.ForecastQwen4Copies(run with { ExpertHostBudgetBytes = 100 }, 75, 805, 630, 0, run.CommitBytes);
            }));
        MemoryFit fit = Assert.IsType<MemoryFit>(MemoryEstimationService.PreviewPrefetchRefusal(refreshed, input, VramTier.Auto));
        Assert.Equal(MemoryFitVerdict.Unknown, fit.Verdict);
        Assert.Equal(4, fit.Placement!.PromptTokens);
        Assert.Equal(128, fit.Placement.MaxNewTokens);
        Assert.Equal(SmallCache.ExpertBudgetBytes, fit.Placement.ExpertBudgetBytes);
        Assert.False(fit.Placement.CanPrefetchExperts);
        TextPlacementCandidate current = Assert.Single(fit.Placement.AutoCandidates);
        Assert.False(current.Feasible);
        Assert.False(current.AssumedContext);
        Assert.Equal(1024, current.ContextTokens);
        Assert.Equal(25, current.HostRequiredBytes);
        Assert.Equal(805, current.HostAvailableBytes);
        Assert.Equal(305, current.CommitBytes);
        Assert.Equal(630, current.CommitAvailableBytes);
        TextDeviceBudget stage = Assert.Single(current.DeviceBudgets!);
        Assert.Equal(2 * GiB + 280, stage.RequiredBytes);
        Assert.Equal(5 * GiB, stage.AvailableBytes);
        Assert.Equal(2 * GiB, stage.ReserveBytes);
        Assert.Equal(4096, slot.Placement.ContextTokens);
    }

    [Fact]
    public void BusyWarmRefusalCannotReportThePreviousRequestsReadings()
    {
        LoadedModelPlacement slot = new("cuda:1", "existing.gguf", SmallCache);
        TextPlacement rejected = Assert.IsType<TextPlacement>(TextService.WarmPrefetchRefusal(slot, Request,
            (resident, _, _) => resident.Placement with { Feasible = false, TelemetryMissing = true, Reason = "Busy." }));
        Assert.True(rejected.PrefetchRejected);
        Assert.True(rejected.TelemetryMissing);
        Assert.Null(rejected.HostAvailableBytes);
        Assert.Null(rejected.DeviceBudgets);
        Assert.Null(rejected.CommitAvailableBytes);
        Assert.Null(rejected.ContextTokens);
        Assert.Contains("Busy", rejected.Reason);
        Assert.Null(TextService.WarmPrefetchRefusal(slot, Request with { Memory = new() { Prefetch = "off" } },
            (_, _, _) => throw new InvalidOperationException("Unexpected probe.")));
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
