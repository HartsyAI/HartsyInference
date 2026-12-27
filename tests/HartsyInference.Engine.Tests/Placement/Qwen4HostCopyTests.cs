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
