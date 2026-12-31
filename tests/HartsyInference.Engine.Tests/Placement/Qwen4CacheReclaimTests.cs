using HartsyInference.Core.Backends.Experts;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Moe;
using HartsyInference.Core.Moe.Residency;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Services;

namespace HartsyInference.Engine.Tests.Placement;

[Collection(HartsyInference.Engine.Tests.Services.HostMemoryCountersCollection.Name)]
public sealed class Qwen4CacheReclaimTests
{
    private const long MiB = 1L << 20, GiB = 1L << 30;
    private const long Budget = 2816 * MiB, Target = 2304 * MiB;
    private const long Window = 2 * GiB, Scratch = 512 * MiB;
    private const long Device = 3758 * MiB, Free = Device - 212 * MiB;
    private const long Commit = Device - TextPlacementPlanner.ReserveBytes + Scratch;

    private static TextPlacement Loaded => new(TextPlacementMode.Offload, true, ["cuda:0"], Budget,
        10 * GiB, 12 * GiB, "Offload")
    {
        CpuExperts = true, ExpertHostBudgetBytes = 0, StorageBacked = true, ContextTokens = 8192,
        Qwen4MappedRun = (Window, Scratch), Qwen4PrefillBytes = 512 * MiB,
    };

    // Representative breakdown for the 3.67 GiB warm prefill with 3.46 GiB free on a 12 GiB card.
    private static TextService.Qwen4StageUsage Stage => new(1536 * MiB, 0, 0, Free, 174 * MiB);

    [Fact]
    public void IdleTrimOnlyEnumeratesExpertsUnderMeasuredHostPressure()
    {
        int enumerations = 0;
        IEnumerable<Tensor> Experts()
        {
            enumerations++;
            yield break;
        }
        TextPlacement plan = Loaded;
        MemoryPolicy policy = new() { RamReserve = "1MiB" };
        TextService.TrimIdleQwen4Pages(plan, policy, Experts(), [], () => Window + MiB, default);
        TextService.TrimIdleQwen4Pages(plan, policy, Experts(), [], () => null, default);
        TextService.TrimIdleQwen4Pages(plan, policy, Experts(), [], () => 0, new CancellationToken(true));
        Assert.Equal(0, enumerations);
        TextService.TrimIdleQwen4Pages(plan, policy, Experts(), [], () => Window, default);
        Assert.Equal(1, enumerations);
        Assert.Equal(Loaded.ExpertBudgetBytes, plan.ExpertBudgetBytes);
        Assert.False(TextService.CheckQwen4Window(plan, Window, MiB, windows: false).Feasible);
    }

    [Fact]
    public void LateHostClaimCanRequireASecondTrimAndIsNeverCreditedAsReleased()
    {
        int scans = 0;
        IEnumerable<Tensor> Experts()
        {
            scans++;
            yield break;
        }
        const long reserve = 512 * MiB, physical = Window + reserve + 32 * MiB;
        long? Probe() => physical;
        TextPlacement plan = Loaded;
        MemoryPolicy policy = new() { RamReserve = "512MiB" };
        TextService.TrimIdleQwen4Pages(plan, policy, Experts(), [], Probe, default);
        Assert.Equal(0, scans);
        using (MemoryReservation other = MemoryReservation.Acquire([new("host", 319 * MiB, physical)]))
        {
            // A forecast cannot evict pages or assume they will be released. Even after a real
            // attempt, only the physical reading minus the pending claim authorizes admission.
            TextPlacement Check(long room) => TextService.CheckQwen4Window(plan,
                MemoryReservation.Available("host", room), reserve, windows: false);
            Assert.False(Check(physical).Feasible);
            Assert.Equal(0, scans);
            TextService.TrimIdleQwen4Pages(plan, policy, Experts(), [], Probe, default);
            Assert.Equal(1, scans);
            Assert.False(Check(physical).Feasible);
            Assert.False(Check(physical + 287 * MiB - 1).Feasible);
            Assert.True(Check(physical + 287 * MiB).Feasible);
            Assert.Equal(physical - 319 * MiB, MemoryReservation.Available("host", physical));
        }
        Assert.Equal(physical, MemoryReservation.Available("host", physical));
    }

    [Fact]
    public void IdleTrimSkipsOtherPlacementsAndToleratesProbeFailures()
    {
        int probes = 0;
        long? Probe()
        {
            probes++;
            throw new IOException("Host telemetry unavailable");
        }
        TextPlacement plan = Loaded;
        TextService.TrimIdleQwen4Pages(plan with { Qwen4MappedRun = null }, null, [], [], Probe, default);
        TextService.TrimIdleQwen4Pages(plan with { Devices = ["cuda:0", "cuda:1"] }, null, [], [], Probe, default);
        TextService.TrimIdleQwen4Pages(plan with { Devices = ["vulkan:0"] }, null, [], [], Probe, default);
        TextService.TrimIdleQwen4Pages(plan with { ExpertHostBudgetBytes = MiB }, null, [], [], Probe, default);
        TextService.TrimIdleQwen4Pages(plan with { CpuExperts = false }, null, [], [], Probe, default);
        Assert.Equal(0, probes);
        TextService.TrimIdleQwen4Pages(plan, null, [], [], Probe, default);
        Assert.Equal(1, probes);
    }

    [Fact]
    public void WarmTurnReclaimsOnlyAnAutomaticCacheAndRetainsTheFullRequestAndReserve()
    {
        TextPlacement loaded = Loaded;
        TextPlacement failed = Run(Free);
        Assert.False(failed.Feasible);
        Assert.Equal(Device, failed.RequiredBytes);
        Assert.Equal(212 * MiB, failed.RequiredBytes - failed.AvailableBytes);
        Assert.Equal(Target, Trim(failed));

        TextPlacement preview = TextService.ForecastQwen4Trim(loaded, Stage, 0, Free, Commit, Budget, Target);
        Assert.True(preview.Feasible, preview.Reason);
        Assert.Equal(Free + Budget - Target, preview.AvailableBytes);
        Assert.Equal(Commit + Budget - Target, preview.CommitAvailableBytes);
        Assert.Equal(Target, preview.ExpertBudgetBytes);
        Assert.Equal(Budget, loaded.ExpertBudgetBytes);
        Assert.Equal(Device, preview.RequiredBytes);
        Assert.Equal(TextPlacementPlanner.ReserveBytes, Assert.Single(preview.DeviceBudgets!).ReserveBytes);
        Assert.Equal(8192, preview.ContextTokens);
        Assert.Equal(loaded.Qwen4PrefillBytes, preview.Qwen4PrefillBytes);
        Assert.Equal(0, preview.ExpertHostBudgetBytes);
        Assert.True(preview.StorageBacked);
        Assert.Contains("expert cache", preview.Reason);
        Assert.Contains("CPU", preview.Reason);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void RepriceKeepsFullContextCostsAndUpdatesOnlyTheReleasedCache(bool commitKnown)
    {
        TextDeviceBudget device = new("cuda:0", 10 * GiB, 12 * GiB, 2 * GiB);
        TextPlacement loaded = Loaded with
        {
            DeviceBudgets = [device], HostRequiredBytes = 6 * GiB,
            CommitBytes = commitKnown ? 14 * GiB : 0, CommitAvailableBytes = commitKnown ? 16 * GiB : null,
            Qwen4PrefetchFloorBytes = 8 * MiB, CanPrefetchExperts = true,
        };
        TextPlacement smaller = TextService.RepriceQwen4Cache(loaded, Target);
        const long reduction = Budget - Target;
        Assert.Equal(loaded.RequiredBytes - reduction, smaller.RequiredBytes);
        Assert.Equal(device with { RequiredBytes = smaller.RequiredBytes }, Assert.Single(smaller.DeviceBudgets!));
        Assert.Equal(commitKnown ? 14 * GiB - reduction : 0, smaller.CommitBytes);
        Assert.Equal(loaded.CommitAvailableBytes, smaller.CommitAvailableBytes);
        Assert.Equal(loaded.HostRequiredBytes, smaller.HostRequiredBytes);
        Assert.Equal(loaded.Qwen4MappedRun, smaller.Qwen4MappedRun);
        Assert.Equal(loaded.ContextTokens, smaller.ContextTokens);
        Assert.True(smaller.CanPrefetchExperts);
        Assert.Equal(Target, smaller.ExpertBudgetBytes);

        TextPlacement hostOnly = TextService.RepriceQwen4Cache(smaller, 0);
        Assert.False(hostOnly.CanPrefetchExperts);
        Assert.Equal(0, hostOnly.ExpertBudgetBytes);
        Assert.Equal(loaded.RequiredBytes - Budget, hostOnly.RequiredBytes);
        Assert.Equal(10 * GiB, loaded.RequiredBytes);
    }

    [Fact]
    public void ResetAndTrimCreditsCannotReplaceFreshReadings()
    {
        const long release = 512 * MiB;
        TextPlacement reset = TextService.ForecastQwen4Reset(Loaded, Stage, 0,
            Free - release, Commit - release, release);
        Assert.False(reset.Feasible);
        Assert.Equal(Target, Trim(reset));
        TextPlacement preview = TextService.ForecastQwen4Trim(Loaded, Stage, 0, Free, Commit, Budget, Target);
        Assert.True(preview.Feasible, preview.Reason);

        TextPlacement Recheck(long gpu, long commit, long host, long growth = 0) => TextService.CheckQwen4Window(
            TextService.ForecastQwen4Run(Loaded with { ExpertBudgetBytes = Target },
                [Stage with { Available = gpu, ExpertGrowth = growth }], 0, commit), host, GiB, windows: true);

        Assert.False(Recheck(Device - 1, Commit, Window + GiB).Feasible);
        Assert.False(Recheck(Device, Commit - 1, Window + GiB).Feasible);
        Assert.False(Recheck(Device, Commit, Window + GiB - 1).Feasible);
        // Evicting whole experts can leave a partially empty cache. Its future growth still counts.
        Assert.False(Recheck(Device, Commit, Window + GiB, 1).Feasible);
        Assert.True(Recheck(Device + 1, Commit + 1, Window + GiB, 1).Feasible);
    }

    [Theory]
    [InlineData(2816, 512, 0)]
    [InlineData(2560, 256, 0)]
    [InlineData(2048, 0, 256)]
    [InlineData(0, 0, 2304)]
    public void PreviewSeparatesResidentReleaseFromAvoidedGrowth(int residentMiB, int releasedMiB, int growthMiB)
    {
        long resident = residentMiB * MiB;
        TextService.Qwen4StageUsage stage = Stage with { ExpertGrowth = Budget - resident };
        TextPlacement preview = TextService.ForecastQwen4Trim(Loaded, stage, 0, Free, Commit, resident, Target);
        Assert.Equal(Free + releasedMiB * MiB, preview.AvailableBytes);
        Assert.Equal(Commit + releasedMiB * MiB, preview.CommitAvailableBytes);
        Assert.Equal(Device + growthMiB * MiB, preview.RequiredBytes);
        Assert.Equal(Commit + growthMiB * MiB, preview.CommitBytes);
        Assert.Equal(residentMiB >= 2560, preview.Feasible);
    }

    [Fact]
    public void PreviewSubtractsOtherAdmissionsBeforeReportingARecoveredFit()
    {
        const long afterTrim = Free + Budget - Target;
        using (MemoryReservation other = MemoryReservation.Acquire(
            [new("cuda:0", afterTrim - Device + 1, Free), new("commit", Budget - Target + 1, Commit)]))
        {
            TextPlacement preview = TextService.ForecastQwen4Trim(Loaded, Stage, 0, Free, Commit, Budget, Target);
            Assert.False(preview.Feasible);
            Assert.Equal(Device - 1, preview.AvailableBytes);
            Assert.Equal(Commit - 1, preview.CommitAvailableBytes);
        }
        Assert.True(TextService.ForecastQwen4Trim(Loaded, Stage, 0, Free, Commit, Budget, Target).Feasible);
    }

    [Fact]
    public void LargestDeficitControlsTheTrimAndCannotExceedTheWholeCache()
    {
        Assert.Equal(Target, Trim(Run(Free, Commit - 350 * MiB)));
        Assert.Equal(Target, Trim(Run(Device, Commit - 350 * MiB)));
        Assert.Equal(2560 * MiB, Trim(Run(Device - 128 * MiB)));
        Assert.Equal(Target, Trim(Run(Device - 128 * MiB - 1)));
        Assert.Equal(0L, Trim(Run(Device - Budget)));
        Assert.Null(Trim(Run(Device - Budget - 1)));
        Assert.Null(Trim(Run(0)));
    }

    [Fact]
    public void CacheCeilingChangesOnlyAfterAtomicAdmission()
    {
        TextPlacement loaded = Loaded with { DeviceBudgets = [new("cuda:0", 10 * GiB, 12 * GiB, TextPlacementPlanner.ReserveBytes)] };
        TextPlacement run = TextService.ForecastQwen4Trim(loaded, Stage, 0, Free, Commit, Budget, Target);
        Assert.True(run.Feasible);
        using MoeExpertOffload offload = new(new HostExpertCache(Budget), null, new DecayedLfuHysteresisPolicy(0.99996, 0.25));
        TextDeviceSlot slot = new() { PlannedPlacement = loaded };
        slot.ExpertOffloads.Add(offload);
        MemoryClaim[] claims = [new("host", Window, Window), new("cuda:0", Device, Device), new("commit", Commit, Commit)];
        MemoryReservation Admit(CancellationToken cancel = default) => TextService.ReserveQwen4Run(slot, loaded, run, claims, cancel);

        using (MemoryReservation competing = MemoryReservation.Acquire([new("cuda:0", 1, Device)]))
            Assert.Throws<OutOfVramException>(() => Admit());
        Assert.Throws<OperationCanceledException>(() => Admit(new CancellationToken(canceled: true)));
        Assert.Same(loaded, slot.PlannedPlacement);
        Assert.Equal(Budget, offload.CacheBase.BudgetBytes);
        using (MemoryReservation lease = Admit())
        {
            Assert.Equal(0L, MemoryReservation.Available("cuda:0", Device));
            Assert.Equal(Target, offload.CacheBase.BudgetBytes);
            Assert.Equal(Target, slot.PlannedPlacement!.ExpertBudgetBytes);
        }
        Assert.Equal(Device, MemoryReservation.Available("cuda:0", Device));
    }

    [Fact]
    public void FailedBudgetPublicationReleasesAllClaims()
    {
        TextPlacement loaded = Loaded with { DeviceBudgets = [new("cuda:0", 10 * GiB, 12 * GiB, TextPlacementPlanner.ReserveBytes)] };
        TextPlacement run = TextService.ForecastQwen4Trim(loaded, Stage, 0, Free, Commit, Budget, Target);
        TextDeviceSlot slot = new() { PlannedPlacement = loaded };
        using MoeExpertOffload offload = new(new HostExpertCache(Budget), null, new DecayedLfuHysteresisPolicy(0.99996, 0.25));
        slot.ExpertOffloads.Add(offload);
        offload.Dispose();
        MemoryClaim[] claims = [new("host", Window, Window), new("cuda:0", Device, Device), new("commit", Commit, Commit)];
        Assert.Throws<ObjectDisposedException>(() => TextService.ReserveQwen4Run(slot, loaded, run, claims, CancellationToken.None));
        Assert.Same(loaded, slot.PlannedPlacement);
        using MemoryReservation next = MemoryReservation.Acquire(claims);
    }

    [Fact]
    public void AutomaticUploadRetryDoesNotLockTheWarmCache()
    {
        MemoryPolicy automatic = new() { RamReserve = "512MiB" };
        TextPlacement cold = Loaded with { ExpertBudgetBytes = 3 * GiB, AdmissionPolicy = automatic };
        long free = cold.RequiredBytes - MiB;
        Exception shortage = MemoryReservation.Refusal(new("cuda:0", cold.RequiredBytes, free), free, 0);
        MemoryPolicy retry = Assert.IsType<MemoryPolicy>(TextService.SmallerExpertCache(cold, automatic, shortage));
        Assert.Equal(Budget, retry.ExpertCacheVramBytes);
        TextPlacement actual = Loaded with { AdmissionPolicy = retry };
        TextPlacement published = TextService.PublishUploadRetry(actual, automatic, "replanned");
        Assert.Equal(Budget, published.ExpertBudgetBytes);
        Assert.Equal("replanned", published.UploadRetryReason);
        Assert.Equal(automatic, published.AdmissionPolicy);
        TextPlacement warm = TextService.ForecastQwen4Run(published, [Stage], 0, Commit);
        Assert.Equal(212 * MiB, warm.RequiredBytes - warm.AvailableBytes);
        Assert.Equal(Target, Trim(warm));

        MemoryPolicy forced = automatic with { ExpertCacheVram = "2816MiB" };
        Assert.Null(TextService.SmallerExpertCache(cold, forced, shortage));
        TextPlacement capped = TextService.PublishUploadRetry(actual with { AdmissionPolicy = forced }, forced, "resident retry");
        Assert.Null(Trim(TextService.ForecastQwen4Run(capped, [Stage], 0, Commit)));
    }

    [Fact]
    public void ExplicitCacheFallbackAndPinnedChoicesArePreserved()
    {
        TextPlacement failed = Run(Free);
        MemoryPolicy capped = new() { ExpertCacheVram = "2816MiB" };
        MemoryPolicy strict = new() { AllowFallback = false };
        Assert.Null(Trim(failed, capped));
        Assert.Null(Trim(failed with { AdmissionPolicy = capped }));
        Assert.Null(Trim(failed, strict));
        Assert.Null(Trim(failed with { AdmissionPolicy = strict }));
        Assert.Null(Trim(failed with { Qwen4FixedCache = true }));
        Assert.Null(TextService.Qwen4TrimBudget(failed, null, 0, Budget, 0));
        Assert.Null(TextService.Qwen4TrimBudget(failed, null, 2816, Budget, 0));
        Assert.Null(TextService.Qwen4TrimBudget(failed, null, -1, Budget, 1));
        Assert.Null(TextService.Qwen4TrimBudget(failed, null, -1, Budget - 1, 0));
    }

    [Fact]
    public void RequiredPrefetchKeepsRoomForAWholeExpertOrRefuses()
    {
        MemoryPolicy required = new() { Prefetch = "on" };
        TextPlacement unknown = Run(Free) with { CanPrefetchExperts = true };
        Assert.Null(Trim(unknown, required));
        Assert.Null(Trim(unknown with { AdmissionPolicy = required }));

        const long floor = 8 * MiB;
        TextPlacement Failed(long remaining) => Qwen4StagePlacement.WithPrefetchCapacity(
            Run(Device - Budget + remaining), [0, 12 * MiB * 128, floor * 128], 128);
        TextPlacement failed = Failed(floor);
        Assert.Equal(floor, failed.Qwen4PrefetchFloorBytes);
        Assert.Equal(floor, Trim(failed, required));
        Assert.Null(Trim(Failed(floor - 1), required));
    }

    [Fact]
    public void OnlyMeasuredMappedSingleDeviceOffloadShortagesQualify()
    {
        TextPlacement failed = Run(Free);
        Assert.Null(Trim(Run(Device)));
        Assert.Null(Trim(Run(null)));
        Assert.Null(Trim(TextService.CheckQwen4Window(Run(Device), Window - 1, 0, windows: true)));
        Assert.Null(Trim(TextService.CheckQwen4Window(Run(Device), null, 0, windows: true)));
        Assert.Null(Trim(failed with { Qwen4MappedRun = null }));
        Assert.Null(Trim(failed with { Mode = TextPlacementMode.Gpu }));
        Assert.Null(Trim(failed with { CpuExperts = false }));
        Assert.Null(Trim(failed with { Devices = ["cuda:0", "cuda:1"] }));
        Assert.Null(Trim(failed with { DeviceBudgets = null }));
    }

    private static TextPlacement Run(long? free, long commit = Commit) =>
        TextService.ForecastQwen4Run(Loaded, [Stage with { Available = free }], 0, commit);

    private static long? Trim(TextPlacement failed, MemoryPolicy? policy = null) =>
        TextService.Qwen4TrimBudget(failed, policy, -1, Budget, 0);
}
