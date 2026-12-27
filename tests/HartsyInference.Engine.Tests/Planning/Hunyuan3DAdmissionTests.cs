using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Tests.PlacementChecks;
using HartsyInference.ThreeD.Models.Hunyuan3D;

namespace HartsyInference.Engine.Tests.MemoryAdmission;

[Collection(GlobalLogSink.Name)]
public sealed class Hunyuan3DAdmissionTests
{
    private const long GiB = 1L << 30;
    private static readonly Hunyuan3DHostProfile Shape = new(2 * GiB, 4 * GiB);
    private static readonly HostMemoryReading Exact = new(16 * GiB, 4 * GiB, 4 * GiB);

    [Fact]
    public void ExactPrivateFitDoesNotPromiseThatGenerationFits()
    {
        MemoryFit fit = Shape.Preview(Exact, new(), VramTier.Auto, cached: false);
        Assert.Equal(MemoryFitVerdict.Unknown, fit.Verdict);
        Assert.Equal(6 * GiB, fit.Host!.Estimate.TotalBytes);
        Assert.Equal(new HostLoadBudget(false, 4 * GiB, 4 * GiB, 4 * GiB, 4 * GiB, 0), fit.Host.Load);
        Assert.Contains("mesh extraction", fit.Reason);
        using MemoryReservation? lease = Shape.Reserve(Exact, new(), default);
        Assert.NotNull(lease);
        Assert.Equal(0, MemoryReservation.Available("host", Exact.AvailableBytes));
        Assert.Equal(0, MemoryReservation.Available("commit", Exact.AvailableCommitBytes));
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void LastByteOfHostOrCommitBlocksColdLoadsButNotReuse(bool commit)
    {
        HostMemoryReading machine = commit ? Exact with { AvailableCommitBytes = 4 * GiB - 1 }
            : Exact with { AvailableBytes = 4 * GiB - 1 };
        MemoryFit fit = Shape.Preview(machine, new(), VramTier.Auto, cached: false);
        Assert.Equal(MemoryFitVerdict.Infeasible, fit.Verdict);
        Assert.Contains(commit ? "commit" : "host", fit.Reason);
        Assert.Contains("1 B", fit.Reason);
        Assert.Equal(fit.Reason, Assert.Throws<OutOfHostMemoryException>(() => Shape.Reserve(machine, new(), default)).Message);
        MemoryFit warm = Shape.Preview(machine, new(), VramTier.Auto, cached: true);
        Assert.Equal(MemoryFitVerdict.Unknown, warm.Verdict);
        Assert.Equal(4 * GiB, warm.Host!.Estimate.OwnedBytes);
        Assert.Equal(new HostLoadBudget(true, 0, machine.AvailableBytes, 0, machine.AvailableCommitBytes, 0), warm.Host.Load);
    }

    [Fact]
    public void CgroupAnonymousRoomZeroAndUnknownStayDistinct()
    {
        HostMemoryReading machine = new(16 * GiB, 0, null);
        Assert.Equal(MemoryFitVerdict.Infeasible, Shape.Preview(machine, new(), VramTier.Auto, false).Verdict);
        machine = machine with { AnonymousRoomBytes = 4 * GiB };
        MemoryFit reclaimed = Shape.Preview(machine, new(), VramTier.Auto, false);
        Assert.Equal(MemoryFitVerdict.Unknown, reclaimed.Verdict);
        Assert.Equal(4 * GiB, reclaimed.Host!.Load!.AvailableBytes);
        Assert.Null(reclaimed.Host.Load.CommitAvailableBytes);
        MemoryFit missing = Shape.Preview(default, new(), VramTier.Auto, false);
        Assert.Equal(MemoryFitVerdict.Unknown, missing.Verdict);
        Assert.Null(missing.Host!.Load!.AvailableBytes);
        Assert.Contains("Available RAM is unknown", missing.Reason);
        Assert.Throws<NotSupportedException>(() => Shape.Reserve(default, new() { RamLimit = "8GiB" }, default));
    }

    [Fact]
    public void ReserveAndCapApplyBeforeAllocationAndRetainedCopiesStillCountTowardsACap()
    {
        MemoryPolicy policy = new() { RamReserve = "1GiB" };
        MemoryFit fit = Shape.Preview(Exact, policy, VramTier.Auto, false);
        Assert.Equal(MemoryFitVerdict.Infeasible, fit.Verdict);
        Assert.Equal(3 * GiB, fit.Host!.Load!.AvailableBytes);
        Assert.Equal(GiB, fit.Host.Load.ReserveBytes);
        Assert.Equal(fit.Reason, Assert.Throws<OutOfHostMemoryException>(() => Shape.Reserve(Exact, policy, default)).Message);
        foreach (bool cached in new[] { true, false })
        {
            MemoryFit capped = Shape.Preview(Exact, new() { RamLimit = "3GiB" }, VramTier.Auto, cached);
            Assert.Equal(MemoryFitVerdict.Infeasible, capped.Verdict);
            Assert.Contains("configured limit", capped.Reason);
        }
        Assert.Throws<NotSupportedException>(() => Shape.Reserve(Exact, new() { RamLimit = "8GiB" }, default));
        Assert.Equal(4 * GiB, MemoryReservation.Available("host", Exact.AvailableBytes));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AnExactLoadCanStillFailTheGenerationWindow(bool cached)
    {
        Hunyuan3DHostProfile profile = Shape with { Config = Hunyuan3DConfig.Hunyuan3D2 };
        MeshWorkspaceBudget work = Assert.IsType<MeshWorkspaceBudget>(profile.Workspace(128, true, 4096, cached));
        Assert.False(work.CheckpointDefault);
        Assert.Equal(128, work.FieldAxis);
        Assert.Equal((cached ? 0 : profile.OwnedBytes) + work.DecodeBytes, work.RequiredBytes);
        HostMemoryReading free = new(32 * GiB, work.RequiredBytes, work.RequiredBytes);
        MemoryFit fit = profile.Preview(free, new(), VramTier.Auto, cached, work);
        Assert.Equal(MemoryFitVerdict.Unknown, fit.Verdict);
        Assert.Equal(work, fit.Host!.Mesh);
        Assert.Equal(cached ? 0 : profile.OwnedBytes, fit.Host.Load!.RequiredBytes);
        using (MemoryReservation? lease = profile.Reserve(free, new(), default, cached, work))
        {
            Assert.Equal(0, MemoryReservation.Available("host", free.AvailableBytes));
            Assert.Equal(0, MemoryReservation.Available("commit", free.AvailableCommitBytes));
        }

        HostMemoryReading tighter = free with { AvailableCommitBytes = work.RequiredBytes - 1 };
        MemoryFit refused = profile.Preview(tighter, new(), VramTier.Auto, cached, work);
        Assert.Equal(MemoryFitVerdict.Infeasible, refused.Verdict);
        Assert.Contains("mesh decode", refused.Reason);
        Assert.Contains("commit", refused.Reason);
        Assert.Equal(refused.Reason, Assert.Throws<OutOfHostMemoryException>(
            () => profile.Reserve(tighter, new(), default, cached, work)).Message);
        Assert.Equal(work.RequiredBytes, MemoryReservation.Available("host", free.AvailableBytes));
        Assert.Equal(work.RequiredBytes, MemoryReservation.Available("commit", free.AvailableCommitBytes));
    }

    [Fact]
    public void ARequestCanOutgrowTheDefaultGridWithoutChangingWeights()
    {
        Hunyuan3DHostProfile profile = Shape with { Config = Hunyuan3DConfig.Hunyuan3D2 with { GridResolution = 128 } };
        MeshWorkspaceBudget normal = Assert.IsType<MeshWorkspaceBudget>(profile.Workspace(0, true, null, false));
        MeshWorkspaceBudget large = Assert.IsType<MeshWorkspaceBudget>(profile.Workspace(1024, true, null, false));
        Assert.True(normal.CheckpointDefault);
        Assert.Equal(128, normal.GridResolution);
        Assert.True(large.RequiredBytes > normal.RequiredBytes);
        HostMemoryReading machine = new(16 * GiB, normal.RequiredBytes, null);
        MemoryFit preview = profile.Preview(machine, new(), VramTier.Auto, false, normal);
        Assert.Equal(MemoryFitVerdict.Unknown, preview.Verdict);
        Assert.Contains("checkpoint default", preview.Reason);
        MemoryFit oversized = profile.Preview(machine, new(), VramTier.Auto, false, large);
        Assert.Equal(MemoryFitVerdict.Infeasible, oversized.Verdict);
        Assert.Contains("1024", oversized.Reason);
        Assert.Contains("host", oversized.Reason);
        Assert.Equal(preview.Host!.Load, oversized.Host!.Load);
    }

    [Fact]
    public void WarmWorkspaceIsIncrementalButTheConfiguredCapIncludesRetainedWeights()
    {
        Hunyuan3DHostProfile profile = Shape with { Config = Hunyuan3DConfig.Hunyuan3D2 };
        MeshWorkspaceBudget warm = Assert.IsType<MeshWorkspaceBudget>(profile.Workspace(128, false, null, true));
        Assert.Equal(warm.WorkspaceBytes, warm.RequiredBytes);
        MemoryPolicy limit = new() { RamLimit = "4GiB" };
        MemoryFit refused = profile.Preview(Exact, limit, VramTier.Auto, true, warm);
        Assert.Equal(MemoryFitVerdict.Infeasible, refused.Verdict);
        Assert.Contains("configured limit", refused.Reason);
        Assert.Equal(refused.Reason, Assert.Throws<OutOfHostMemoryException>(
            () => profile.Reserve(Exact, limit, default, true, warm)).Message);
    }

    [Fact]
    public void AnUnrelatedCommitLeaseOnlyBlocksTheGenerationWindow()
    {
        Hunyuan3DHostProfile profile = Shape with { Config = Hunyuan3DConfig.Hunyuan3D2 };
        MeshWorkspaceBudget work = profile.Workspace(16, true, null, false)!;
        HostMemoryReading machine = new(16 * GiB, work.RequiredBytes, work.RequiredBytes);
        using MemoryReservation other = MemoryReservation.Acquire([new MemoryClaim("commit", 1, work.RequiredBytes)]);
        MemoryFit fit = profile.Preview(machine, new(), VramTier.Auto, false, work);
        Assert.Equal(MemoryFitVerdict.Infeasible, fit.Verdict);
        Assert.Contains("mesh decode", fit.Reason);
        Assert.True(fit.Host!.Load!.BlockedByReservation);
        Assert.Equal(0, fit.Host.Load.PendingBytes);
        Assert.Equal(1, fit.Host.Load.PendingCommitBytes);
        Assert.Equal(work.RequiredBytes, fit.Host.Load.AvailableBytes);
        Assert.Equal(work.RequiredBytes - 1, fit.Host.Load.CommitAvailableBytes);
        other.Materialized("commit", 1);
        MemoryFit stillShort = profile.Preview(machine with { AvailableCommitBytes = work.RequiredBytes - 1 }, new(), VramTier.Auto, false, work);
        Assert.False(stillShort.Host!.Load!.BlockedByReservation);
        Assert.Equal(0, stillShort.Host.Load.PendingCommitBytes);
    }

    [Fact]
    public void PendingLoadsAreVisibleToPreviewAndCancellationDoesNotLeak()
    {
        using (MemoryReservation? first = Shape.Reserve(Exact, new(), default))
        {
            MemoryFit second = Shape.Preview(Exact, new(), VramTier.Auto, false);
            Assert.Equal(0, second.Host!.Load!.AvailableBytes);
            Assert.Equal(0, second.Host.Load.CommitAvailableBytes);
            Assert.Equal(Shape.OwnedBytes, second.Host.Load.PendingBytes);
            Assert.Equal(Shape.OwnedBytes, second.Host.Load.PendingCommitBytes);
            Assert.True(second.Host.Load.BlockedByReservation);
            Assert.Equal(MemoryFitVerdict.Infeasible, second.Verdict);
            OutOfHostMemoryException failure = Assert.Throws<OutOfHostMemoryException>(() => Shape.Reserve(Exact, new(), default));
            Assert.True(failure.BlockedByReservation);
            Assert.Equal(second.Reason, failure.Message);
        }
        Assert.Throws<OperationCanceledException>(() => Shape.Reserve(Exact, new(), new CancellationToken(true)));
        Assert.Equal(4 * GiB, MemoryReservation.Available("host", Exact.AvailableBytes));
        Assert.Equal(4 * GiB, MemoryReservation.Available("commit", Exact.AvailableCommitBytes));
    }
}
