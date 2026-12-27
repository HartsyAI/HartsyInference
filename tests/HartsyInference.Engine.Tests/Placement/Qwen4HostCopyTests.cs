using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Services;

namespace HartsyInference.Engine.Tests.Placement;

public sealed class Qwen4HostCopyTests
{
    private const long MiB = 1L << 20;
    private const long GiB = 1L << 30;

    private static TextPlacement Single => new(TextPlacementMode.Offload, true, ["cuda:0"], 2 * GiB, 10 * GiB, 12 * GiB, "single")
    {
        CpuExperts = true, HostRequiredBytes = 12 * GiB, HostAvailableBytes = 32 * GiB,
        CommitBytes = 11 * GiB, CommitAvailableBytes = 14 * GiB,
    };

    [Fact]
    public void AutoSelectsOffloadWhenOnlyTheEagerUploadWouldSpendThePhysicalMargin()
    {
        TextPlacementDemand demand = new(128 * MiB, GiB, 1, 0, 8192) { ExpertsHostRunnable = true };
        TextPlacementDevice tight = new("cuda:1", 3 * GiB) { TotalBytes = 12 * GiB };
        TextPlacementDemand constrained = Qwen4StagePlacement.ForResidentLoader(demand, tight);
        TextPlacement forced = TextPlacementPlanner.Plan(constrained, [tight], 16 * GiB, TextPlacementMode.Gpu);
        Assert.False(forced.Feasible);
        Assert.Contains("headroom", forced.Reason);
        Assert.Equal(5 * GiB + 128 * MiB, forced.RequiredBytes);
        TextPlacement automatic = TextPlacementPlanner.Plan(constrained, [tight], 16 * GiB, TextPlacementMode.Auto);
        Assert.True(automatic.Feasible, automatic.Reason);
        Assert.Equal(TextPlacementMode.Offload, automatic.Mode);

        // The physical guard does not remove four GiB a second time from a smaller user cap.
        TextPlacementDemand ample = Qwen4StagePlacement.ForResidentLoader(demand, tight with { FreeBytes = 10 * GiB });
        TextPlacement resident = TextPlacementPlanner.Plan(ample, [tight], 16 * GiB, TextPlacementMode.Auto);
        Assert.Equal(TextPlacementMode.Gpu, resident.Mode);
        Assert.True(resident.Feasible);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(256)]
    public void HostCapableExecutorCanUseSmallOrEmptyCachesWithoutRelaxingOtherRoutes(int mib)
    {
        TextPlacementDemand demand = new(128 * MiB, GiB, 1, 0, 8192) { ExpertsHostRunnable = true, ExpertLimit = mib * MiB };
        TextPlacementDevice device = new("cuda:0", 3 * GiB) { TotalBytes = 8 * GiB };
        TextPlacementDemand host = Qwen4StagePlacement.ForResidentLoader(demand, device);
        TextPlacement Plan(TextPlacementDemand input, long free) =>
            TextPlacementPlanner.Plan(input, [device with { FreeBytes = free }], 16 * GiB, TextPlacementMode.Auto);
        TextPlacement auto = Plan(host, device.FreeBytes);
        Assert.True(auto.Feasible, auto.Reason);
        Assert.Equal(TextPlacementMode.Offload, auto.Mode);
        Assert.Equal(mib * MiB, auto.ExpertBudgetBytes);
        Assert.False(Plan(host with { SupportsEmptyExpertCache = false }, device.FreeBytes).Feasible);
        Assert.False(Plan(host with { ExpertsHostRunnable = false }, device.FreeBytes).Feasible);
        long minimum = demand.DenseBytes + TextPlacementPlanner.ReserveBytes;
        Assert.True(Plan(host, minimum).Feasible);
        Assert.False(Plan(host, minimum - 1).Feasible);
    }

    [Fact]
    public void SplitEnforcesPhysicalAndPrefillMarginsAtTheirOwnPeaks()
    {
        TextPlacementDevice device = new("cuda:0", 12 * GiB) { TotalBytes = 12 * GiB };
        long Usable(MemoryPolicy memory) => Qwen4StagePlacement.Budget(device, memory, 2 * GiB) - TextService.Qwen4PlanSlackBytes;
        Assert.Equal(8 * GiB, Usable(new()));
        Assert.Equal(7 * GiB, Usable(new() { VramReserve = "3GiB" }));
        Assert.Equal(6 * GiB, Usable(new() { VramLimit = "9GiB", VramReserve = "1GiB" }));
        Assert.Equal(0, Qwen4StagePlacement.Budget(device, new() { VramLimit = "2GiB" }, 2 * GiB));
    }

    [Fact]
    public void OpenedSplitHonorsTheSameUploadAndPrefillPeaksWithoutCountingItsOwnReservation()
    {
        const string key = "cuda:62551";
        TextPlacementDevice live = new(key, 10 * GiB) { TotalBytes = 12 * GiB };
        MemoryPolicy policy = new() { VramReserve = "7 GiB" };
        TextDeviceBudget stage = new(key, 10 * GiB, 10 * GiB, 7 * GiB);
        long forecast = Qwen4StagePlacement.Budget(live, policy, GiB);
        Assert.Equal(2 * GiB + TextService.Qwen4PlanSlackBytes, forecast);
        using MemoryReservation lease = MemoryReservation.Acquire([new MemoryClaim(key, stage.RequiredBytes, live.FreeBytes)]);
        long Recheck(TextPlacementDevice device) => Qwen4StagePlacement.RecheckBudget(stage, device, policy, GiB, lease);
        Assert.Equal(forecast, Recheck(live));
        Assert.Throws<OutOfVramException>(() => Recheck(live with { FreeBytes = live.FreeBytes - 1 }));
        Assert.Throws<NotSupportedException>(() => Recheck(live with { TotalBytes = 0 }));
        using MemoryReservation competing = MemoryReservation.Acquire([new MemoryClaim(key, MiB, live.FreeBytes + MiB)]);
        Assert.Throws<OutOfVramException>(() => Recheck(live));
        Assert.Equal(forecast, Recheck(live with { FreeBytes = live.FreeBytes + MiB }));
    }

    [Fact]
    public void OpenedSplitCanLoseItsUploadMarginWhileThePrefillEstimateStillFits()
    {
        const string key = "cuda:62552";
        TextPlacementDevice live = new(key, 10 * GiB) { TotalBytes = 12 * GiB };
        long scratch = GiB, reserve = TextService.Qwen4PlanSlackBytes;
        TextDeviceBudget stage = new(key, 6 * GiB + scratch + reserve, live.FreeBytes, reserve);
        using MemoryReservation lease = MemoryReservation.Acquire([new MemoryClaim(key, stage.RequiredBytes, live.FreeBytes)]);
        Assert.Equal(Qwen4StagePlacement.Budget(live, new(), scratch),
            Qwen4StagePlacement.RecheckBudget(stage, live, new(), scratch, lease));
        TextPlacementDevice reduced = live with { FreeBytes = live.FreeBytes - MiB };
        Assert.True(reduced.FreeBytes > stage.RequiredBytes);
        Assert.Throws<OutOfVramException>(() => Qwen4StagePlacement.RecheckBudget(stage, reduced, new(), scratch, lease));
        using MemoryReservation competing = MemoryReservation.Acquire([new MemoryClaim(key, MiB, live.FreeBytes)]);
        Assert.Throws<OutOfVramException>(() => Qwen4StagePlacement.RecheckBudget(stage, live, new(), scratch, lease));
    }

    [Fact]
    public void CudaTableLayoutCanBeCheckedWithoutOpeningTheDevice()
    {
        Assert.False(CudaBackend.SupportsEmbedRowLayout(DType.Q4_K, 2048));
        Assert.False(CudaBackend.SupportsEmbedRowLayout(DType.Q8_0, 2047));
        Assert.True(CudaBackend.SupportsEmbedRowLayout(DType.Q8_0, 2048));
        Assert.True(CudaBackend.SupportsEmbedRowLayout(DType.BF16, 2048));
    }

    [Fact]
    public void OptionalDeviceEmbeddingUsesOnlyTheFirstStagesRemainingBudgetAndCommit()
    {
        TextPlacement resident = Single with
        {
            Mode = TextPlacementMode.Gpu,
            DeviceBudgets = [new("cuda:0", 10 * GiB, 12 * GiB, GiB)],
        };
        long bytes = 2 * GiB - sizeof(int);
        TextPlacementDevice device = new("cuda:0", 16 * GiB) { TotalBytes = 16 * GiB };
        TextPlacement promoted = Qwen4StagePlacement.WithDeviceEmbedding(resident, bytes, 2 * GiB, device);
        Assert.Same(resident, Qwen4StagePlacement.WithDeviceEmbedding(resident, bytes, null, device with { FreeBytes = 12 * GiB }));
        Assert.True(promoted.AllowQwen4DeviceEmbedding);
        Assert.Equal(12 * GiB, promoted.RequiredBytes);
        Assert.Equal(12 * GiB, promoted.DeviceBudgets![0].RequiredBytes);
        Assert.Equal(10 * GiB, resident.DeviceBudgets![0].RequiredBytes);
        Assert.Same(resident, Qwen4StagePlacement.WithDeviceEmbedding(resident, bytes, 2 * GiB - 1, device));
        Assert.Same(resident, Qwen4StagePlacement.WithDeviceEmbedding(resident, bytes + 1, null, device));
        Assert.False(Qwen4StagePlacement.WithDeviceEmbedding(Single, bytes, null, device).AllowQwen4DeviceEmbedding);
    }

    [Fact]
    public void RecheckEachStageWithItsOwnLazyRowsAndExpertGrowth()
    {
        TextPlacement loaded = Single with
        {
            Mode = TextPlacementMode.Split, Devices = ["cuda:1", "cuda:3"], Qwen4PrefillBytes = 40 * MiB,
        };
        TextService.Qwen4StageUsage first = new(4 * GiB, 3 * GiB, 60 * MiB, 12 * GiB);
        TextService.Qwen4StageUsage second = new(2 * GiB, 0, 0, 2 * GiB);
        TextPlacement Run(TextService.Qwen4StageUsage last, long? commit = null) =>
            TextService.ForecastQwen4Run(loaded, [first, last], GiB, commit);
        TextPlacement cold = Run(second);
        Assert.False(cold.Feasible);
        Assert.Contains("cuda:3", cold.Reason);
        Assert.Contains("prefill", cold.Reason);
        Assert.False(cold.TelemetryMissing);
        Assert.True(Run(second with { Available = null }).TelemetryMissing);
        Assert.False(Run(second with { Available = 0 }).TelemetryMissing);

        TextService.Qwen4StageUsage warm = second with { Held = 2 * GiB };
        long growth = GiB + 140 * MiB;
        TextPlacement fits = Run(warm, growth);
        Assert.True(fits.Feasible);
        Assert.Equal(2 * GiB + 100 * MiB, fits.DeviceBudgets![0].RequiredBytes);
        Assert.Equal(GiB + 40 * MiB, fits.DeviceBudgets[1].RequiredBytes);
        Assert.Equal(growth, fits.CommitBytes);
        Assert.Equal(0, fits.HostRequiredBytes);
        Assert.Contains("host commit", Run(warm, growth - 1).Reason);
        Assert.False(Run(warm with { PendingParameters = GiB }).Feasible);
    }

    [Fact]
    public void MandatoryPrefillCommitLeavesOnlyTheRemainderForPinnedCopies()
    {
        TextPlacement loaded = Single with { ExpertHostBudgetBytes = 4 * GiB };
        TextPlacement run = TextService.ForecastQwen4Copies(loaded, GiB, 8 * GiB, 2 * GiB, 0, 2 * GiB - MiB);
        Assert.Equal(GiB + MiB, run.ExpertHostBudgetBytes);
        Assert.Equal(MiB, run.HostRequiredBytes);
        Assert.Equal(2 * GiB, run.CommitBytes);
        Assert.Equal(2 * GiB, run.CommitAvailableBytes);
    }

    [Fact]
    public void CommitLimitsOptionalCopiesWithoutChargingMappedExpertsAgain()
    {
        TextPlacement plan = TextService.WithQwen4HostCopies(Single, 10 * GiB, new(), -1);
        Assert.Equal(3 * GiB, plan.ExpertHostBudgetBytes);
        Assert.Equal(15 * GiB, plan.HostRequiredBytes);
        Assert.Equal(14 * GiB, plan.CommitBytes);
        Assert.Equal(Single.RequiredBytes, plan.RequiredBytes);
        Assert.True(plan.Feasible);
    }

    [Theory]
    [InlineData("13GiB", null, null, -1, 1024)]
    [InlineData(null, "500MiB", "900MiB", -1, 500)]
    [InlineData(null, "500MiB", "100MiB", -1, 100)]
    [InlineData(null, null, null, 10, 10)]
    [InlineData(null, null, null, 0, 0)]
    [InlineData(null, null, null, -1, 8192)]
    public void PhysicalAndPolicyLimitsAllApply(string? ram, string? copies, string? pinned, long knob, long expectedMiB)
    {
        MemoryPolicy policy = new() { RamLimit = ram, ExpertCacheRam = copies, PinnedRamLimit = pinned };
        TextPlacement source = Single with { CommitAvailableBytes = null, CommitBytes = GiB };
        TextPlacement plan = TextService.WithQwen4HostCopies(source, 10 * GiB, policy, knob);
        Assert.Equal(expectedMiB * MiB, plan.ExpertHostBudgetBytes);
        Assert.Equal(GiB, plan.CommitBytes);
    }

    [Fact]
    public void NoSpareRoomOrHostOnlyExpertExecutionStillFitsWithoutCopies()
    {
        foreach (TextPlacement source in new[]
        {
            Single with { HostAvailableBytes = null },
            Single with { HostAvailableBytes = Single.HostRequiredBytes },
            Single with { CommitAvailableBytes = Single.CommitBytes },
            Single with { ExpertBudgetBytes = 1 },
        })
        {
            TextPlacement plan = TextService.WithQwen4HostCopies(source, 10 * GiB, new(), -1);
            Assert.Equal(0L, plan.ExpertHostBudgetBytes);
            Assert.True(plan.Feasible);
        }
    }

    [Fact]
    public void SplitSharesOneGlobalBudgetAndSkipsResidentStages()
    {
        Qwen4StagePlacement stages = new(
            [new("cuda:0", 0, 1), new("cuda:1", 1, 2), new("cuda:2", 2, 4)],
            [true, false, true], [GiB + MiB, 0, 2 * GiB], [0, 0, 0, 0], [2 * GiB, 12 * GiB, 2 * GiB, 3 * GiB], 0);
        TextPlacement split = Single with
        {
            Mode = TextPlacementMode.Split, Devices = ["cuda:0", "cuda:1", "cuda:2"], Qwen4Stages = stages,
        };
        TextPlacement plan = TextService.WithQwen4HostCopies(split, 19 * GiB, new(), -1);
        long[] ceilings = TextService.Qwen4StageCopyCeilings(stages, -1);
        Assert.Equal([GiB, 3 * GiB], ceilings);
        Assert.Equal(3 * GiB, plan.ExpertHostBudgetBytes);
        Assert.Equal([768 * MiB, 2304 * MiB], TextService.Qwen4CopyShares(plan.ExpertHostBudgetBytes!.Value, ceilings));
        Assert.Equal([MiB, MiB], TextService.Qwen4StageCopyCeilings(stages, 1));
        Assert.Equal(7L, TextService.Qwen4CopyShares(7, ceilings).Sum());
    }

    [Fact]
    public void WarmAdmissionChargesOnlyLazyGrowthAndHonorsFreshTelemetry()
    {
        TextPlacement loaded = TextService.WithQwen4HostCopies(Single, 10 * GiB, new(), -1);
        TextPlacement warm = TextService.ForecastQwen4Copies(loaded, GiB, 8 * GiB, 4 * GiB, 0);
        Assert.Equal(2 * GiB, warm.HostRequiredBytes);
        Assert.Equal(2 * GiB, warm.CommitBytes);
        Assert.Equal(3 * GiB, warm.ExpertHostBudgetBytes);
        TextPlacement tight = TextService.ForecastQwen4Copies(loaded, GiB, 8 * GiB, 16 * MiB, 0);
        Assert.Equal(16 * MiB, tight.HostRequiredBytes);
        Assert.Equal(GiB + 16 * MiB, tight.ExpertHostBudgetBytes);
        TextPlacement reserved = TextService.ForecastQwen4Copies(loaded, GiB, GiB + MiB, 4 * GiB, GiB);
        Assert.Equal(MiB, reserved.CommitBytes);
        Assert.Equal(GiB + MiB, reserved.ExpertHostBudgetBytes);
        TextPlacement unknown = TextService.ForecastQwen4Copies(loaded, GiB, 8 * GiB, null, 0);
        Assert.Equal(0L, unknown.HostRequiredBytes);
        Assert.Equal(0L, unknown.CommitBytes);
        Assert.Equal(GiB, unknown.ExpertHostBudgetBytes);
        Assert.Equal(3 * GiB, loaded.ExpertHostBudgetBytes);
    }
}
