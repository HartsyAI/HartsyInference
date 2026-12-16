using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Experts;
using HartsyInference.Core.Moe;
using HartsyInference.Core.Moe.Residency;
using HartsyInference.LLM.Transformer;
using Xunit;

namespace HartsyInference.LLM.Tests.Moe;

/// <summary>The room rule of the grouped offload route (<see cref="MoeFeedForward.GroupedOffloadFits"/>) on fake device-memory readings: the
/// copies an earlier call released into a pool that keeps them count as room, so a layer after a cold one takes the route the first did,
/// and the decline the loop runs instead is counted in the offload's stats.</summary>
public sealed class MoeGroupedOffloadFitTests
{
    private const long MiB = 1L << 20, GiB = 1L << 30;

    /// <summary>A 4090 stage with 1.6 GB of headroom and a cold layer's 1 GB of misses: before the first call the driver reports it all free;
    /// after it, the released misses sit in the pool. Both readings decide the same.</summary>
    [Fact]
    public void ReleasedCopiesInThePool_CountAsRoom()
    {
        long missing = 1 * GiB;
        DeviceMemoryUsage before = Usage(free: 1600 * MiB, reserved: 200 * MiB, used: 200 * MiB);
        DeviceMemoryUsage after = Usage(free: 600 * MiB, reserved: 1200 * MiB, used: 200 * MiB);
        Assert.True(MoeFeedForward.GroupedOffloadFits(missing, before));
        Assert.Equal(MoeFeedForward.GroupedOffloadFits(missing, before), MoeFeedForward.GroupedOffloadFits(missing, after));
        Assert.Equal(before.AvailableBytes, after.AvailableBytes);
    }

    [Theory]
    [InlineData(100L << 20, 0L, true)]                    // a warm cache's few misses: no reading needed
    [InlineData(1L << 30, 1600L << 20, true)]             // misses plus the 512 MB reserve fit
    [InlineData(1200L << 20, 1600L << 20, false)]         // they do not
    [InlineData(1L << 30, 0L, false)]                     // a device that reports nothing keeps the loop
    public void TheRule(long missing, long free, bool fits) =>
        Assert.Equal(fits, MoeFeedForward.GroupedOffloadFits(missing, Usage(free, reserved: -1, used: -1)));

    [Fact]
    public void AnUnreportedPool_AddsNothing()
    {
        Assert.Equal(0, Usage(free: GiB, reserved: -1, used: -1).PoolIdleBytes);
        Assert.Equal(0, Usage(free: GiB, reserved: 100 * MiB, used: 200 * MiB).PoolIdleBytes);
        Assert.Equal(-1, Usage(free: 0, reserved: 100 * MiB, used: 0).AvailableBytes);
    }

    [Fact]
    public void ADecline_IsCountedInTheOffloadStats()
    {
        using MoeExpertOffload offload = new(new HostExpertCache(MiB), host: null, new DecayedLfuHysteresisPolicy(0.999, 0.25));
        Assert.Equal(0, offload.Stats.GroupedDeclines);
        offload.RecordGroupedDecline();
        offload.RecordGroupedDecline();
        Assert.Equal(2, offload.Stats.GroupedDeclines);
    }

    private static DeviceMemoryUsage Usage(long free, long reserved, long used) => new(free, 24 * GiB, reserved, used, -1, -1);
}
