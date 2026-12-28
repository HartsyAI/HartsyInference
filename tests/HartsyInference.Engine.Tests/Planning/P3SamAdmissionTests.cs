using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Tests.PlacementChecks;

namespace HartsyInference.Engine.Tests.MemoryAdmission;

[Collection(GlobalLogSink.Name)]
public sealed class P3SamAdmissionTests
{
    private const long MiB = 1L << 20;
    private static readonly P3SamHostProfile Part = new(300 * MiB, 450 * MiB, 2_000 * MiB);
    private static readonly HostMemoryReading Room = new(8_192 * MiB, 2_300 * MiB, 2_300 * MiB);

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AResidentPipelineNeedsOnlyTheWorkspaceButItsWeightsStillCountTowardsCaps(bool cached)
    {
        long incremental = Part.CpuWorkspaceBytes + (cached ? 0 : Part.OwnedBytes);
        HostMemoryReading machine = Room with { AvailableBytes = incremental, AvailableCommitBytes = incremental };
        MemoryFit fit = Part.Preview(machine, new(), VramTier.Auto, cached, cpu: true);
        Assert.Equal(MemoryFitVerdict.Unknown, fit.Verdict);
        Assert.Equal(new SegmentationWorkspaceBudget(100_000, Part.CpuWorkspaceBytes, incremental), fit.Host!.Segmentation);
        Assert.Equal(cached ? 0 : Part.OwnedBytes, fit.Host.Load!.RequiredBytes);
        Assert.Equal(Part.MappedBytes, fit.Host.Estimate.MappedBytes);
        Assert.Equal(Part.OwnedBytes, fit.Host.Estimate.OwnedBytes);
        using (MemoryReservation? lease = Part.Reserve(machine, new(), default, cached, cpu: true))
        {
            Assert.Equal(0, MemoryReservation.Available("host", incremental));
            Assert.Equal(0, MemoryReservation.Available("commit", incremental));
        }
        Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
        MemoryPolicy tiny = new() { RamLimit = "100MiB" };
        MemoryFit capped = Part.Preview(machine, tiny, VramTier.Auto, cached, cpu: true);
        OutOfHostMemoryException failure = Assert.Throws<OutOfHostMemoryException>(() =>
            Part.Reserve(machine, tiny, default, cached, cpu: true));
        Assert.Equal(Part.OwnedBytes + Part.CpuWorkspaceBytes, failure.RequiredBytes);
        Assert.Equal(failure.Message, capped.Reason);
        MemoryPolicy limit = new() { RamLimit = "2299MiB" };
        MemoryFit denied = Part.Preview(machine, limit, VramTier.Auto, cached, cpu: true);
        Assert.Equal(MemoryFitVerdict.Infeasible, denied.Verdict);
        Assert.Contains("configured limit", denied.Reason);
        Assert.Equal(denied.Reason, Assert.Throws<OutOfHostMemoryException>(() =>
            Part.Reserve(machine, limit, default, cached, cpu: true)).Message);
        Assert.Throws<NotSupportedException>(() =>
            Part.Reserve(machine, new() { RamLimit = "2300MiB" }, default, cached, cpu: true));
    }

    [Theory]
    [InlineData(false, false)]
    [InlineData(false, true)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public void AOneByteShortfallPreventsMaskPredictionBeforeAllocation(bool commit, bool cached)
    {
        long bytes = Part.CpuWorkspaceBytes + (cached ? 0 : Part.OwnedBytes);
        HostMemoryReading machine = commit ? Room with { AvailableCommitBytes = bytes - 1 } : Room with { AvailableBytes = bytes - 1 };
        MemoryFit preview = Part.Preview(machine, new(), VramTier.Auto, cached, cpu: true);
        Assert.Equal(MemoryFitVerdict.Infeasible, preview.Verdict);
        Assert.Equal(HostMemoryVerdict.Infeasible, preview.Host!.Verdict);
        Assert.Contains("P3-SAM mask prediction", preview.Reason);
        Assert.Contains(commit ? "commit" : "host", preview.Reason);
        Assert.Contains("1 B", preview.Reason);
        OutOfHostMemoryException failure = Assert.Throws<OutOfHostMemoryException>(() =>
            Part.Reserve(machine, new(), default, cached, cpu: true));
        Assert.Equal(preview.Reason, failure.Message);
        Assert.False(failure.BlockedByReservation);
        Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
    }

    [Fact]
    public void ShapeConversionCompetesWithSegmentationAndReleasingItRestoresTheOriginalBudget()
    {
        Hunyuan3DHostProfile shape = new(128 * MiB, 32 * MiB);
        using (MemoryReservation? competing = shape.Reserve(Room, new(), default))
        {
            MemoryFit busy = Part.Preview(Room, new(), VramTier.Auto, false, cpu: true);
            Assert.True(busy.Host!.Load!.BlockedByReservation);
            Assert.Equal(shape.OwnedBytes, busy.Host.Load.PendingBytes);
            Assert.Equal(shape.OwnedBytes, busy.Host.Load.PendingCommitBytes);
            OutOfHostMemoryException failure = Assert.Throws<OutOfHostMemoryException>(() =>
                Part.Reserve(Room, new(), default, false, cpu: true));
            Assert.True(failure.BlockedByReservation);
            Assert.Equal(busy.Reason, failure.Message);
            Assert.Throws<OperationCanceledException>(() => Part.Reserve(Room, new(), new CancellationToken(true), false, cpu: true));
        }
        Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
        Assert.Equal(MemoryFitVerdict.Unknown, Part.Preview(Room, new(), VramTier.Auto, false, cpu: true).Verdict);
    }

    [Fact]
    public void LiveHeadBuffersDoNotAlsoBlockConcurrentJobsAsPending()
    {
        Assert.Null(P3SamHostProfile.TrackHeadBuffers(null));
        using MemoryReservation? workspace = Part.Reserve(Room, new(), default, cached: true, cpu: true);
        Action<long> observe = Assert.IsType<Action<long>>(P3SamHostProfile.TrackHeadBuffers(workspace));
        Assert.Equal((2_000 * MiB, 2_000 * MiB), MemoryReservation.PendingHost());
        observe(950 * MiB);
        observe(1_998 * MiB);
        observe(1_998 * MiB);
        Assert.Equal((2 * MiB, 2 * MiB), MemoryReservation.PendingHost());
        HostMemoryReading remaining = Room with { AvailableBytes = 302 * MiB, AvailableCommitBytes = 302 * MiB };
        using (MemoryReservation? concurrent = Part.Reserve(remaining, new(), default, cached: false, cpu: false))
            Assert.Equal((302 * MiB, 302 * MiB), MemoryReservation.PendingHost());
        observe(0);
        Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
    }

    [Fact]
    public void ADeviceJobClaimsOnlyItsKnownHostStorage()
    {
        HostMemoryReading machine = Room with { AvailableBytes = Part.OwnedBytes, AvailableCommitBytes = Part.OwnedBytes };
        MemoryFit preview = Part.Preview(machine, new(), VramTier.Auto, false, cpu: false);
        Assert.Equal(MemoryFitVerdict.Unknown, preview.Verdict);
        Assert.Null(preview.Host!.Segmentation);
        using (MemoryReservation? lease = Part.Reserve(machine, new(), default, false, cpu: false))
            Assert.Equal((Part.OwnedBytes, Part.OwnedBytes), MemoryReservation.PendingHost());
        Assert.Null(Part.Reserve(machine with { AvailableBytes = 0 }, new(), default, true, cpu: false));
    }

    [Fact]
    public void ReclaimablePagesHelpRamButNotCommitAndUnknownDoesNotMeanZero()
    {
        HostMemoryReading machine = Room with { AvailableBytes = 0 };
        Assert.Equal(MemoryFitVerdict.Infeasible, Part.Preview(machine, new(), VramTier.Auto, false, true).Verdict);
        machine = machine with { AnonymousRoomBytes = Room.AvailableBytes };
        Assert.Equal(MemoryFitVerdict.Unknown, Part.Preview(machine, new(), VramTier.Auto, false, true).Verdict);
        MemoryFit commit = Part.Preview(machine with { AvailableCommitBytes = 0 }, new(), VramTier.Auto, false, true);
        Assert.Equal(MemoryFitVerdict.Infeasible, commit.Verdict);
        Assert.Contains("commit", commit.Reason);
        MemoryFit unknown = Part.Preview(default, new(), VramTier.Auto, true, true);
        Assert.Null(unknown.Host!.Load!.AvailableBytes);
        Assert.Contains("Available RAM is unknown", unknown.Reason);
        Assert.Throws<NotSupportedException>(() => Part.Reserve(default, new() { RamReserve = "1MiB" }, default, true, true));
    }
}
