using HartsyInference.Core.Memory.Vram;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;

namespace HartsyInference.Engine.Tests.MemoryAdmission;

public sealed class SpecializedAdmissionTests
{
    private const long GiB = 1L << 30;

    [Fact]
    public void NestedTextLimitsDoNotEraseOuterAdmissionPolicy()
    {
        MemoryEstimateRequest request = new(0, 0)
        {
            Memory = new MemoryPolicy { RamLimit = "2GiB", CpuCompute = "off" },
            Text = new TextRequest { Messages = [], Memory = new MemoryPolicy { RamLimit = "6GiB" } },
        };
        MemoryPolicy limits = MemoryEstimationService.ResolveTextLimits(new MemoryPolicy { RamReserve = "1GiB" }, request);
        Assert.Equal(2 * GiB, limits.RamLimitBytes);
        Assert.Equal(GiB, limits.RamReserveBytes);
        Assert.False(limits.AllowsCpuCompute);
    }

    [Fact]
    public void DeepSeekDistinguishesStoredRowsFromWorkingMemory()
    {
        ResidencyDemand demand = new()
        {
            HeadroomBytes = GiB, DenseBytes = GiB, ExpertBytes = GiB, EngramBytes = 0,
            WorkingSet = new Dictionary<ResidencyAccount, long> { [ResidencyAccount.KvCache] = GiB },
        };
        Assert.Equal(MemoryFitVerdict.Resident, DeepSeekV41HostPlanner.Plan(demand, 4 * GiB, new()).Verdict);
        Assert.Equal(MemoryFitVerdict.Streamed, DeepSeekV41HostPlanner.Plan(demand, 4 * GiB, new() { RamLimit = "2GiB" }).Verdict);
        Assert.Equal(MemoryFitVerdict.Infeasible, DeepSeekV41HostPlanner.Plan(demand, 4 * GiB, new() { RamReserve = "4GiB" }).Verdict);
        Assert.Equal(MemoryFitVerdict.Infeasible, DeepSeekV41HostPlanner.Plan(demand, 0, new()).Verdict);
        MemoryPolicy noStorage = new() { StorageOffload = "off" };
        Assert.Throws<NotSupportedException>(() => DeepSeekV41HostPlanner.Plan(demand, 3 * GiB, noStorage));
        Assert.Throws<NotSupportedException>(() => DeepSeekV41HostPlanner.Plan(demand with { EngramBytes = 1 }, 5 * GiB, noStorage));
        Assert.Throws<NotSupportedException>(() => DeepSeekV41HostPlanner.Plan(demand, 4 * GiB, new() { CpuCompute = "off" }));
    }

    [Fact]
    public void MeshBudgetCannotBorrowFromTheDesktopOrIgnoreExhaustedRoom()
    {
        MemoryEstimate estimate = MeshMemoryProfile.Estimate("pixal3d", new MeshRequest { GridResolution = 1536 })!;
        MemoryFit Fit(MemoryPolicy limits, long? room) => MeshMemoryProfile.BoundedFit(estimate, 16 * GiB, VramTier.Auto, limits, room);
        Assert.Equal(MemoryFitVerdict.Resident, Fit(new(), 14 * GiB).Verdict);
        Assert.Equal(MemoryFitVerdict.Infeasible, Fit(new(), 0).Verdict);
        Assert.Equal(MemoryFitVerdict.Unknown, Fit(new(), null).Verdict);
        MemoryFit capped = Fit(new() { VramLimit = "1" }, 14 * GiB);
        Assert.Equal(MemoryFitVerdict.Infeasible, capped.Verdict);
        Assert.Equal(1, capped.CapacityBytes);
        Assert.Equal(MemoryFitVerdict.Infeasible, Fit(new() { VramReserve = "15GiB" }, 14 * GiB).Verdict);
        Assert.Throws<NotSupportedException>(() => MeshMemoryProfile.ValidatePolicy(new() { RamLimit = "2GiB" }));
    }
}
