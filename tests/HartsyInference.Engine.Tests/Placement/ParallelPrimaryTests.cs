using HartsyInference.Cuda;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Planning.Memory;

namespace HartsyInference.Engine.Tests.Placement;

public sealed class ParallelPrimaryTests
{
    private static GpuTopologyInfo Card(int ordinal, int freeGiB, int sms) =>
        new(ordinal, $"Card {ordinal}", 24L << 30, (long)freeGiB << 30, 8, 0, sms);

    private static ParallelPlanRequest Plan(int? primary, GpuTopologyInfo first, GpuTopologyInfo second) => new()
    {
        Modality = Modality.Image,
        ModelBytes = 8L << 30,
        PrimaryOrdinal = primary,
        Gpus = [first, second],
        Links = [new(first.Ordinal, second.Ordinal, true, 0, true, true), new(second.Ordinal, first.Ordinal, true, 0, true, true)],
    };

    [Fact]
    public void RestrictedPrimaryOwnsStageZeroEvenWhenTheFastestGpuCouldFitTheModel()
    {
        MemoryPolicy policy = new() { Devices = ["cuda:1", "cuda:0"] };
        int primary = MemoryDeviceInventory.PrimaryOrdinal("auto", policy);
        ParallelPlanRequest request = Plan(primary, Card(1, 6, 48), Card(0, 20, 120));
        ParallelPlan result = ParallelPlanner.Suggest(request);
        Assert.True(result.Placement.EnableDitSharding);
        Assert.Equal(["cuda:1", "cuda:0"], result.Placement.ShardDevices);
        Assert.True(ParallelPlanner.Suggest(request with { PrimaryOrdinal = 0 }).Placement.IsSingle);
    }

    [Fact]
    public void ContextRanksStartWithThePinnedCardAndNeedRoomOnBothDevices()
    {
        ParallelPlanRequest request = Plan(1, Card(0, 20, 90), Card(1, 20, 80));
        Assert.Equal(["cuda:1", "cuda:0"], ParallelPlanner.Suggest(request).Placement.ContextParallelDevices);
        Assert.Equal(["cuda:0", "cuda:1"], ParallelPlanner.Suggest(request with { PrimaryOrdinal = null }).Placement.ContextParallelDevices);
        Assert.True(ParallelPlanner.Suggest(Plan(1, Card(0, 5, 90), Card(1, 20, 80))).Placement.IsSingle);
    }

    [Fact]
    public void SlowPrimaryDoesNotInflateSmRatioOrBecomeItsOwnCfgReplica()
    {
        ParallelPlanRequest request = Plan(1, Card(0, 20, 120), Card(1, 20, 48));
        Assert.True(ParallelPlanner.Suggest(request).Placement.IsSingle);
        ParallelPlan video = ParallelPlanner.Suggest(request with { Modality = Modality.Video });
        Assert.Equal("cuda:0", video.Placement.CfgParallelDevice);
    }

    [Fact]
    public void AbsentPrimaryDoesNotSubstituteAnotherGpu()
    {
        ParallelPlanRequest request = Plan(2, Card(0, 6, 120), Card(1, 6, 48));
        Assert.True(ParallelPlanner.Suggest(request).Placement.IsSingle);
    }
}
