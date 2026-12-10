using HartsyInference.Core.Numerics;
using HartsyInference.Core.Runtime;
using Xunit;

namespace HartsyInference.Core.Tests.Runtime;

/// <summary>The shared slot clock of the live routes, on made-up times, and the latency histogram's caller-given bounds.</summary>
public sealed class PacedClockTests
{
    private const long Period = 100;

    [Fact]
    public void SlotsAndDues_FollowTheOriginAndTheLead()
    {
        PacedClock clock = new(Period, leadSlots: 2);
        clock.Start(1_000);
        Assert.Equal(1_300, clock.SlotNs(3));
        Assert.Equal(1_500, clock.DueNs(3));
    }

    [Fact]
    public void ALateSlot_IsCountedAndAStallRebases()
    {
        PacedClock clock = new(Period, leadSlots: 1);
        clock.Start(0);
        // Within the lead: on time.
        Assert.Equal(new PaceMark(false, false, -50), clock.Mark(1, 150));
        // Past the lead (due 300) but not a stall (slot 2 opens at 200; a stall is more than 3 periods after it).
        PaceMark late = clock.Mark(2, 450);
        Assert.True(late.Late);
        Assert.False(late.Rebased);
        Assert.Equal(150, late.LatenessNs);
        // A stall: slot 3 opens at 300 and is ready at 700, more than (1 + 2) periods after it. The clock restarts slot 3 at 700.
        PaceMark stall = clock.Mark(3, 700);
        Assert.True(stall.Late && stall.Rebased);
        Assert.Equal(700, clock.SlotNs(3));
        Assert.Equal(800, clock.SlotNs(4));
        Assert.Equal((2, 1), (clock.Late, clock.Rebases));
    }

    [Fact]
    public void ARestart_MovesTheClockWithoutCountingAnything()
    {
        PacedClock clock = new(Period, leadSlots: 0);
        clock.Start(0);
        clock.Restart(5, 10_000);
        Assert.Equal(10_000, clock.SlotNs(5));
        Assert.False(clock.Mark(5, 10_000).Late);
        Assert.Equal((0, 0), (clock.Late, clock.Rebases));
    }

    [Fact]
    public void Histogram_TakesItsOwnBounds()
    {
        LatencyHistogram h = new([1_000, 708_333, 5_000_000]);
        h.Record(500_000);           // 0.5 ms
        h.Record(600_000_000);       // 0.6 s
        h.Record(4_000_000_000);     // 4 s
        h.Record(9_000_000_000);     // 9 s, open-ended
        (long?, long)[] expected = [(1_000, 1), (708_333, 1), (5_000_000, 1), (null, 1)];
        Assert.Equal(expected, h.Buckets().Select(b => (b.UpperBoundUs, b.Count)));
        Assert.Equal(708_333, h.PercentileUs(0.5));
        Assert.Equal(9_000_000, h.PercentileUs(1));
        Assert.Throws<ArgumentException>(() => new LatencyHistogram([5, 5]));
        Assert.Equal(LatencyHistogram.BucketCount, new LatencyHistogram().Buckets().Count);
    }
}
