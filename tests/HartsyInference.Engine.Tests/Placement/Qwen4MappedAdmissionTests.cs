using HartsyInference.Core.Exceptions;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;

namespace HartsyInference.Engine.Tests.Placement;

[Collection(HartsyInference.Engine.Tests.Services.HostMemoryCountersCollection.Name)]
public sealed class Qwen4MappedAdmissionTests
{
    private const long MiB = 1L << 20, GiB = 1L << 30;
    private const long Window = 2 * GiB, Scratch = 512 * MiB;
    private const long ColdRam = 6 * GiB, ColdCommit = 14 * GiB;

    private static TextPlacement Cold => new(TextPlacementMode.Offload, true, ["cuda:0"], GiB, 10 * GiB, 12 * GiB, "Offload")
    {
        CpuExperts = true, ExpertHostBudgetBytes = GiB, Qwen4PrefillBytes = 128 * MiB,
        HostRequiredBytes = ColdRam, HostAvailableBytes = ColdRam, HostPeakPhase = "load",
        CommitBytes = ColdCommit, CommitAvailableBytes = ColdCommit,
    };

    [Fact]
    public void MappingRequiresAKnownResidentShortfallIncludingTheReserve()
    {
        MemoryPolicy policy = new() { RamReserve = "1GiB" };
        bool CanMap(long? free) => TextPlacementProbe.CanMapQwen4(policy, TextPlacementMode.Auto, free, 32 * GiB, "auto");

        Assert.False(CanMap(null));
        Assert.False(CanMap(33 * GiB));
        Assert.True(CanMap(33 * GiB - 1));
        Assert.True(CanMap(0));
    }

    [Fact]
    public void SingleDeviceMappingHonorsForcedPlacementAndPermissions()
    {
        static bool CanMap(MemoryPolicy policy, TextPlacementMode mode = TextPlacementMode.Auto, string? warmup = null) =>
            TextPlacementProbe.CanMapQwen4(policy, mode, ColdRam, 32 * GiB, warmup);

        Assert.True(CanMap(new() { CpuFallback = "off", MultiGpu = "off" }, TextPlacementMode.Offload, "off"));
        Assert.False(CanMap(new(), TextPlacementMode.Gpu));
        Assert.False(CanMap(new(), TextPlacementMode.Split));
        Assert.False(CanMap(new(), TextPlacementMode.Cpu));
        Assert.False(CanMap(new(), warmup: "ON"));
        Assert.False(CanMap(new(), warmup: " on "));
        Assert.False(CanMap(new() { CpuCompute = "off" }));
        Assert.False(CanMap(new() { CpuOffload = "off" }));
        Assert.False(CanMap(new() { StorageOffload = "off" }, TextPlacementMode.Offload));
        Assert.False(CanMap(new() { SplitMode = "layer" }));
        Assert.False(CanMap(new() { Devices = ["cuda:0", "cuda:1"], SplitRatios = [1, 2] }));
    }

    [Fact]
    public void ExactColdFitKeepsTheDeviceCacheWithoutPinnedMissCopies()
    {
        TextPlacement loaded = Admit(Cold, limit: ColdRam);
        Assert.True(loaded.Feasible, loaded.Reason);
        Assert.True(loaded.StorageBacked);
        Assert.True(loaded.CpuExperts);
        Assert.Contains("Storage", loaded.Reason);
        Assert.Equal(0, loaded.ExpertHostBudgetBytes);
        Assert.Equal(GiB, loaded.ExpertBudgetBytes);
        Assert.Null(Cold.MappedRunHostBytes);
        Assert.Equal(Window, loaded.MappedRunHostBytes);
        Assert.Equal(Window, loaded.Qwen4MappedRun?.Window);
        Assert.Equal(Scratch, loaded.Qwen4MappedRun?.Commit);
        Assert.Equal(ColdRam, loaded.HostRequiredBytes);
        Assert.Equal(ColdCommit, loaded.CommitBytes);

        MemoryPolicy limits = new() { PinnedRamLimit = "0", ExpertCacheRam = "0", RamLimit = "6GiB" };
        TextRequest request = new() { Messages = [], Placement = "auto" };
        TextService.ValidateReuse(loaded, limits, request);
        Assert.Throws<HartsyInferenceException>(() => TextService.ValidateReuse(loaded, limits with { StorageOffload = "off" }, request));
        Assert.Throws<HartsyInferenceException>(() => TextService.ValidateReuse(loaded, limits with { RamLimit = "5GiB" }, request));
    }

    [Fact]
    public void LargeCudaDeviceCanOffloadWhenHostResidencyFailsAndCommitCapsTheCache()
    {
        TextPlacementDemand demand = new(2 * GiB, 8 * GiB, 8, 0, 8192) { SupportsEmptyExpertCache = true };
        TextPlacementDevice device = new("cuda:0", 32 * GiB);
        long fixedNeed = 2 * GiB + TextPlacementPlanner.ReserveBytes;
        long owned = 4 * GiB;
        TextPlacement Plan(long? commit, long? fixedCache = null) =>
            TextPlacementProbe.PlanMappedOffload(demand with { FixedExpertCache = fixedCache }, device,
                new() { ExpertCacheVram = "6GiB" }, 5 * GiB, commit, owned, 484);

        TextPlacement full = Plan(null);
        Assert.True(full.Feasible, full.Reason);
        Assert.Equal(TextPlacementMode.Offload, full.Mode);
        Assert.Equal(6 * GiB, full.ExpertBudgetBytes);
        TextPlacement bounded = Plan(owned + fixedNeed + 2 * GiB);
        Assert.True(bounded.Feasible, bounded.Reason);
        Assert.Equal(2 * GiB, bounded.ExpertBudgetBytes);
        Assert.Equal(fixedNeed + 2 * GiB, bounded.RequiredBytes);
        Assert.Equal(0, Plan(owned + fixedNeed).ExpertBudgetBytes);
        Assert.Equal(4 * GiB, Plan(owned + fixedNeed, 4 * GiB).ExpertBudgetBytes);
    }

    [Fact]
    public void AutoCacheAllowsForSmallChangesAfterProbingAndRetriesOnlyRecoverableFailures()
    {
        TextPlacementDemand demand = new(2 * GiB, 8 * GiB, 8, 0, 8192) { SupportsEmptyExpertCache = true };
        long free = 5 * GiB + TextPlacementPlanner.ReserveBytes;
        TextPlacement plan = TextPlacementProbe.PlanMappedOffload(demand, new("cuda:0", free), new(), 5 * GiB, null, 0, 484);
        Assert.True(plan.Feasible, plan.Reason);
        Assert.InRange(plan.RequiredBytes, free - 256 * MiB, free - 128 * MiB);
        Exception drift = MemoryReservation.Refusal(new("cuda:0", plan.RequiredBytes, plan.RequiredBytes - 1), plan.RequiredBytes - 1, 0);
        Assert.Null(TextService.SmallerExpertCache(plan, new(), drift));
        plan = plan with { Qwen4MappedRun = (Window, Scratch) };
        Assert.Equal(plan.ExpertBudgetBytes - 256 * MiB, TextService.SmallerExpertCache(plan, new(), drift)?.ExpertCacheVramBytes);
        Exception exhausted = MemoryReservation.Refusal(new("cuda:0", plan.RequiredBytes, 0), 0, 0);
        Assert.Null(TextService.SmallerExpertCache(plan, new(), exhausted));
        Assert.Null(TextService.SmallerExpertCache(plan, new() { AllowFallback = false }, drift));
        Assert.Null(TextService.SmallerExpertCache(plan, new(), new OperationCanceledException()));
        Assert.Null(TextService.SmallerExpertCache(plan, new(), new InvalidDataException()));
    }

    [Fact]
    public void MappedAutoCanGiveUpTheLastCacheStepButCannotSpendTheReserve()
    {
        const long cache = 256 * MiB;
        TextPlacement plan = Admit(Cold) with { ExpertBudgetBytes = cache };
        MemoryPolicy? Retry(long deficit, MemoryPolicy? policy = null)
        {
            long free = plan.RequiredBytes - deficit;
            Exception error = MemoryReservation.Refusal(new("cuda:0", plan.RequiredBytes, free), free, 0);
            return TextService.SmallerExpertCache(plan, policy ?? new(), error);
        }

        Assert.Equal(0, Retry(1)?.ExpertCacheVramBytes);
        Assert.Equal(0, Retry(cache)?.ExpertCacheVramBytes);
        Assert.Null(Retry(cache + 1));
        Assert.Null(Retry(1, new() { ExpertCacheVram = "256MiB" }));
        Assert.Null(Retry(1, new() { AllowFallback = false }));
    }

    [Fact]
    public void ColdShortfallsIdentifyTheLimitingBudgetBeforeEnablingStorage()
    {
        TextPlacement shortRam = Cold with { HostAvailableBytes = ColdRam - 1 };
        Reject(Admit(shortRam), "Free");
        Reject(Admit(shortRam, limit: ColdRam - 1), "Raise the RAM limit");
        Reject(Admit(Cold with { CommitAvailableBytes = ColdCommit - 1 }), "commit");

        static void Reject(TextPlacement result, string reason)
        {
            Assert.False(result.Feasible);
            Assert.False(result.TelemetryMissing);
            Assert.Contains(reason, result.Reason);
            Assert.Null(result.Qwen4MappedRun);
        }
    }

    [Fact]
    public void MissingAndExhaustedReadingsStayDistinctOnColdAndWarmRequests()
    {
        TextPlacement loaded = Admit(Cold);
        TextService.Qwen4StageUsage stage = new(0, 0, 0, 4 * GiB);
        TextPlacement Run(long? host, long? commit, bool windows = true) => TextService.CheckQwen4Window(
            TextService.ForecastQwen4Run(loaded, [stage], 0, commit), host, 0, windows);

        foreach (long? reading in new long?[] { null, 0 })
        {
            Check(Admit(Cold with { HostAvailableBytes = reading }), reading is null);
            Check(Admit(Cold with { CommitAvailableBytes = reading }), reading is null);
            Check(Run(reading, ColdCommit), reading is null);
            Check(Run(ColdRam, reading), reading is null);
        }
        Assert.True(Admit(Cold with { CommitAvailableBytes = null }, windows: false).Feasible);
        Assert.True(Run(ColdRam, null, windows: false).Feasible);

        static void Check(TextPlacement plan, bool missing)
        {
            Assert.False(plan.Feasible);
            Assert.Equal(missing, plan.TelemetryMissing);
        }
    }

    [Fact]
    public void WarmChecksKeepTheReadWindowAndChargeOnlyNewAllocations()
    {
        TextPlacement loaded = Admit(Cold);
        // A GiB of context and 128 MiB each of cache growth, pending parameters and prefill remain.
        const long growth = GiB + 384 * MiB;
        const long host = Window + GiB;
        const long commit = Scratch + growth;
        const long device = growth + TextPlacementPlanner.ReserveBytes;
        TextService.Qwen4StageUsage stage = new(3 * GiB, 2 * GiB, 128 * MiB, device, 128 * MiB);
        TextPlacement Run(long? free, long ram, long availableCommit) => TextService.CheckQwen4Window(
            TextService.ForecastQwen4Run(loaded, [stage with { Available = free }], 0, availableCommit), ram, GiB, windows: true);

        TextPlacement fit = Run(device, host, commit);
        Assert.True(fit.Feasible, fit.Reason);
        Assert.Equal(host, fit.HostRequiredBytes);
        Assert.Equal(host, fit.HostAvailableBytes);
        Assert.Equal(commit, fit.CommitBytes);
        Assert.Equal(device, fit.RequiredBytes);
        Assert.Equal("prefill", fit.HostPeakPhase);
        Assert.Equal(0, fit.ExpertHostBudgetBytes);
        Assert.True(fit.StorageBacked);

        TextPlacement shortRam = Run(device, host - 1, commit);
        Assert.False(shortRam.Feasible);
        Assert.Contains("host RAM", shortRam.Reason);
        Assert.False(Run(device, host, commit - 1).Feasible);
        TextPlacement shortCommit = Run(device, 0, commit - 1);
        Assert.False(shortCommit.Feasible);
        Assert.Contains("host commit", shortCommit.Reason);
        TextPlacement shortDevice = Run(device - 1, 0, commit);
        Assert.False(shortDevice.Feasible);
        Assert.Contains("cuda:0", shortDevice.Reason);
        TextPlacement unknownDevice = Run(null, host, commit);
        Assert.True(unknownDevice.TelemetryMissing);
        Assert.Equal(host, unknownDevice.HostAvailableBytes);
        Assert.Equal(host, unknownDevice.HostRequiredBytes);
        foreach (TextPlacement rejected in new[] { shortCommit, shortDevice })
        {
            Assert.Equal(0, rejected.HostAvailableBytes);
            Assert.Equal(host, rejected.HostRequiredBytes);
            Assert.Equal(Window, rejected.MappedRunHostBytes);
        }
        Assert.False(Run(0, host, commit).TelemetryMissing);
        Assert.Equal(ColdRam, loaded.HostRequiredBytes);
    }

    [Fact]
    public void ADiscardedConversationCanReleaseBothDeviceStorageAndWindowsCommit()
    {
        TextPlacement loaded = Admit(Cold);
        const long release = 512 * MiB;
        const long growth = GiB + 128 * MiB;
        const long device = growth + TextPlacementPlanner.ReserveBytes;
        const long commit = Scratch + growth;
        TextService.Qwen4StageUsage stage = new(GiB, 0, 0, device - release);
        TextPlacement Preview(long? gpu, long? room) => TextService.ForecastQwen4Reset(loaded, stage, 0, gpu, room, release);
        Assert.False(TextService.ForecastQwen4Run(loaded, [stage], 0, commit - release).Feasible);
        TextPlacement fit = Preview(device - release, commit - release);
        Assert.True(fit.Feasible, fit.Reason);
        Assert.Equal(device, fit.RequiredBytes);
        Assert.Equal(commit, fit.CommitBytes);
        Assert.True(Preview(device, commit - release).Feasible);
        Assert.False(Preview(device - release, commit - release - 1).Feasible);
        Assert.False(Preview(device - release - 1, commit).Feasible);
        Assert.True(Preview(null, commit).TelemetryMissing);
        Assert.Null(Preview(device, null).CommitAvailableBytes);
        // Execution must still refuse if the new measurements do not confirm the projected release.
        Assert.False(TextService.ForecastQwen4Run(loaded, [stage with { Available = device }], 0, commit - 1).Feasible);
    }

    private static TextPlacement ShortTurn => Admit(Cold) with
    {
        ContextTokens = 8192, PromptTokens = 484, MaxNewTokens = 16,
        Qwen4PrefillBytes = 1248 * MiB, Qwen4PrefillBytesPerToken = 159_744,
    };

    private static long RunScratch(TextPlacement plan, int pendingRows = 2051) =>
        Qwen4MappedProfile.RunScratch(plan, 16, pendingRows, 8192, 2048, 9);

    [Fact]
    public void ShortMappedTurnFitsAfterContextResetWithoutSpendingTheReserve()
    {
        TextPlacement loaded = ShortTurn;
        const long reserve = 2 * GiB, release = 512 * MiB;
        const long growth = GiB + 128 * MiB;
        const long deficit = (long)(38.87 * MiB);
        long device = reserve + growth + loaded.Qwen4PrefillBytes - deficit;
        long commit = Scratch + growth + loaded.Qwen4PrefillBytes;
        TextService.Qwen4StageUsage stage = new(GiB, 0, 128 * MiB, device);
        TextPlacement Preview(TextPlacement plan) =>
            TextService.ForecastQwen4Reset(plan, stage, reserve, device - release, commit - release, release);

        TextPlacement full = Preview(loaded);
        Assert.False(full.Feasible);
        Assert.Equal(deficit, full.RequiredBytes - full.AvailableBytes);

        long scratch = RunScratch(loaded);
        // 312 MiB of pass activations plus the larger per-layer embedding window.
        Assert.Equal(531_660_800L, scratch);
        TextPlacement turn = loaded with { Qwen4PrefillBytes = scratch };
        TextPlacement preview = Preview(turn);
        Assert.True(preview.Feasible, preview.Reason);
        TextPlacement run = TextService.ForecastQwen4Run(turn, [stage], reserve, commit);
        Assert.True(run.Feasible, run.Reason);
        Assert.Equal(reserve + growth + scratch, run.RequiredBytes);
        Assert.Equal(preview.RequiredBytes, run.RequiredBytes);
        Assert.Equal(Scratch + growth + scratch, run.CommitBytes);
        Assert.Equal(reserve, run.DeviceBudgets![0].ReserveBytes);
        Assert.Equal(8192, run.ContextTokens);
        Assert.Equal(1248 * MiB, loaded.Qwen4PrefillBytes);
    }

    [Fact]
    public void UnverifiedOrMultiPassTurnsKeepTheFullWorkspace()
    {
        TextPlacement loaded = ShortTurn;
        long full = loaded.Qwen4PrefillBytes;
        Assert.Equal(full, RunScratch(loaded with { PromptTokens = null }));
        Assert.Equal(full, RunScratch(loaded with { PromptTokens = 0 }));
        Assert.Equal(full, RunScratch(loaded with { MaxNewTokens = null }));
        Assert.Equal(full, RunScratch(loaded with { MaxNewTokens = 0 }));
        Assert.Equal(full, RunScratch(loaded with { AssumedContext = true }));
        Assert.Equal(full, RunScratch(loaded with { Qwen4PrefillBytesPerToken = 0 }));
        Assert.Equal(full, RunScratch(loaded with { Qwen4PrefillBytesPerToken = -1 }));
        Assert.Equal(full, RunScratch(loaded with { Qwen4MappedRun = null }));
        Assert.Equal(full, RunScratch(loaded with { Devices = ["cuda:0", "cuda:1"] }));
        Assert.Equal(full, RunScratch(loaded with { PromptTokens = 2033 }, pendingRows: 4096));
        // The 484-token prompt and 16-token reply also need eight padding rows.
        Assert.Equal(full, RunScratch(loaded, pendingRows: 507));
        Assert.Equal(RunScratch(loaded), RunScratch(loaded, pendingRows: 508));
    }

    [Fact]
    public void OrdinaryOffloadRetainsItsOwnWarmChecks()
    {
        TextPlacement run = TextService.ForecastQwen4Run(Cold, [new(0, 0, 0, 4 * GiB)], 0, 128 * MiB);
        Assert.True(run.Feasible, run.Reason);
        Assert.Equal(128 * MiB, run.CommitBytes);
        Assert.Same(run, TextService.CheckQwen4Window(run, null, GiB, windows: true));
    }

    private static TextPlacement Admit(TextPlacement plan, bool windows = true, long? limit = null) =>
        TextPlacementProbe.AdmitMappedQwen4(plan, Window, Scratch, windows, limit);
}
