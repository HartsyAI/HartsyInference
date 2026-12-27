using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Tests.PlacementChecks;

namespace HartsyInference.Engine.Tests.MemoryAdmission;

[Collection(GlobalLogSink.Name)]
public sealed class IdolAdmissionTests
{
    private const long MiB = 1L << 20;
    private const long Features = 16 * MiB, Vae = 160 * MiB;
    private static readonly HostMemoryReading Room = new(8_192 * MiB, 1_024 * MiB, 1_024 * MiB);
    private static readonly IdolHostAdmission Part = new(new IdolConditioningProfile(96 * MiB, 304 * MiB, Features, 124 * MiB, Vae));

    [Fact]
    public void EncoderWorkspaceOutlivesWeightConversionAndReplacesVaeAsPeak()
    {
        IdolHostAdmission plan = new(Part.Profile with { DinoWorkspaceBytes = 128 * MiB });
        const long peak = (96 + 128) * MiB;
        AssertRefused(plan, Room with { AvailableBytes = peak - 1 }, new(), peak);
        AssertRefused(plan, Room with { AvailableCommitBytes = peak - 1 }, new(), peak);
        AssertRefused(plan, Room with { AvailableBytes = peak + 304 * MiB - 1 }, new() { StorageOffload = "off" }, peak + 304 * MiB);
        using (MemoryReservation lease = plan.Reserve(Room, new(), default))
        {
            Assert.Equal((peak, peak), MemoryReservation.PendingHost());
            plan.DinoLoaded(lease);
            Assert.Equal((128 * MiB, 128 * MiB), MemoryReservation.PendingHost());
            Assert.Throws<OutOfHostMemoryException>(() =>
                IdolHostAdmission.Recheck(lease, Room with { AvailableCommitBytes = 128 * MiB - 1 }));
        }
        Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
    }

    [Theory]
    [InlineData(96, 304, 124, 160, 400)]
    [InlineData(256, 16, 352, 256, 512)]
    public void PhysicalAndCommitPeaksCanOccurInDifferentPhases(int dino, int dinoMap, int vaeMap, int ownedPeak, int physicalPeak)
    {
        IdolHostAdmission plan = new(new IdolConditioningProfile(dino * MiB, dinoMap * MiB, Features, vaeMap * MiB, Vae));
        long owned = ownedPeak * MiB, physical = physicalPeak * MiB;
        HostMemoryReading exact = Room with { AvailableBytes = owned, AvailableCommitBytes = owned };
        MemoryFit fit = plan.Preview(exact, new(), VramTier.Auto);
        Assert.Equal(MemoryFitVerdict.Unknown, fit.Verdict);
        Assert.Equal(dino * MiB, fit.Host!.Load!.RequiredBytes);
        Assert.Equal(Vae, fit.Host.Conditioning!.VaeWorkspaceBytes);
        Assert.Equal(owned, fit.Host.Conditioning.RequiredBytes);
        using (MemoryReservation lease = plan.Reserve(exact, new(), default))
        {
            Assert.Equal((owned, owned), MemoryReservation.PendingHost());
            plan.DinoLoaded(lease);
            long pending = owned - dino * MiB;
            Assert.Equal((pending, pending), MemoryReservation.PendingHost());
            using MemoryReservation next = plan.BeforeVae(lease,
                exact with { AvailableBytes = Vae - Features, AvailableCommitBytes = Vae - Features }, default);
            Assert.Equal((Vae - Features, Vae - Features), MemoryReservation.PendingHost());
        }
        Assert.Equal((0L, 0L), MemoryReservation.PendingHost());

        // Mappings only join their own phase. Even with storage disabled, they consume no commit.
        MemoryPolicy storage = new() { StorageOffload = "off" };
        HostMemoryReading enough = exact with { AvailableBytes = physical };
        MemoryFit mapped = plan.Preview(enough, storage, VramTier.Auto);
        Assert.Equal(MemoryFitVerdict.Unknown, mapped.Verdict);
        Assert.Equal((dino + dinoMap) * MiB, mapped.Host!.Load!.RequiredBytes);
        Assert.Equal(owned, mapped.Host.Conditioning!.RequiredBytes);
        Assert.Equal(physical, mapped.Host.Conditioning.PhysicalBytes);
        Assert.Equal(dino + dinoMap >= 160 + vaeMap ? "DINOv3" : "VAE", mapped.Host.Conditioning.Phase);
        Assert.Equal(dino >= 160 ? "DINOv3" : "VAE", mapped.Host.Conditioning.CommitPhase);
        HostMemoryReading shortRam = enough with { AvailableBytes = physical - 1, AnonymousRoomBytes = physical };
        AssertRefused(plan, shortRam, storage, physical);
        AssertRefused(plan, enough with { AvailableCommitBytes = owned - 1 }, storage, owned);
    }

    [Fact]
    public void KnownMinimumRejectsSmallCapsButCannotCertifyTheEntireRun()
    {
        MemoryPolicy small = new() { RamLimit = "159MiB" };
        AssertRefused(Part, Room, small, Vae);
        MemoryPolicy larger = new() { RamLimit = "512MiB" };
        Assert.Equal(MemoryFitVerdict.Unknown, Part.Preview(Room, larger, VramTier.Auto).Verdict);
        Assert.Throws<NotSupportedException>(() => Part.Reserve(Room, larger, default));
        Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void CompetingClaimsCannotOvercommitEitherResource(bool commit)
    {
        HostMemoryReading machine = commit ? Room with { AvailableCommitBytes = 2 * Vae - 1 }
            : Room with { AvailableBytes = 2 * Vae - 1 };
        using (MemoryReservation first = Part.Reserve(machine, new(), default))
        {
            Assert.Equal((Vae, Vae), MemoryReservation.PendingHost());
            MemoryFit blocked = Part.Preview(machine, new(), VramTier.Auto);
            Assert.Equal(MemoryFitVerdict.Infeasible, blocked.Verdict);
            OutOfHostMemoryException error = Assert.Throws<OutOfHostMemoryException>(() => Part.Reserve(machine, new(), default));
            Assert.True(error.BlockedByReservation);
            Assert.Equal(blocked.Reason, error.Message);
            Assert.Equal((Vae, Vae), MemoryReservation.PendingHost());
        }
        Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
        Assert.Equal(MemoryFitVerdict.Unknown, Part.Preview(machine, new(), VramTier.Auto).Verdict);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void RecheckChargesOnlyTheRemainingWorkspaceAndCatchesNewPressure(bool commit)
    {
        long remaining = Vae - Features;
        HostMemoryReading changed = commit ? Room with { AvailableCommitBytes = remaining - 1 }
            : Room with { AvailableBytes = remaining - 1 };
        using (MemoryReservation lease = Part.Reserve(Room, new(), default))
        {
            Part.DinoLoaded(lease);
            OutOfHostMemoryException error = Assert.Throws<OutOfHostMemoryException>(() => Part.BeforeVae(lease, changed, default));
            Assert.Equal(remaining, error.RequiredBytes);
            Assert.False(error.BlockedByReservation);
            Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
        }
        Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void OpeningTheVaeCanExposeAPeerAllocationAfterTheFirstReading(bool commit)
    {
        long remaining = Vae - Features;
        HostMemoryReading tight = commit ? Room with { AvailableCommitBytes = remaining - 1 }
            : Room with { AvailableBytes = remaining - 1 };
        using (MemoryReservation lease = Part.Reserve(Room, new(), default))
        {
            Part.DinoLoaded(lease);
            using MemoryReservation next = Part.BeforeVae(lease, Room, default);
            IdolHostAdmission.Recheck(next, Room);
            OutOfHostMemoryException error = Assert.Throws<OutOfHostMemoryException>(() => IdolHostAdmission.Recheck(next, tight));
            Assert.Equal(remaining, error.RequiredBytes);
            Assert.False(error.BlockedByReservation);
        }
        Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
    }

    [Fact]
    public void TransitionRetiresOnlyItsOwnClaimAndStillCountsConcurrentWork()
    {
        long remaining = Vae - Features;
        HostMemoryReading exact = Room with { AvailableBytes = remaining, AvailableCommitBytes = remaining };
        using (MemoryReservation lease = Part.Reserve(Room, new(), default))
        {
            Part.DinoLoaded(lease);
            using (MemoryReservation competing = MemoryReservation.AcquireHost(Room, 1, default))
            {
                OutOfHostMemoryException error = Assert.Throws<OutOfHostMemoryException>(() => Part.BeforeVae(lease, exact, default));
                Assert.True(error.BlockedByReservation);
                Assert.Equal((1L, 1L), MemoryReservation.PendingHost());
            }
        }
        Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
    }

    [Fact]
    public void CancellationBeforeEitherPhaseLeavesNoOutstandingClaimsAfterDisposal()
    {
        CancellationToken cancelled = new(true);
        Assert.Throws<OperationCanceledException>(() => Part.Reserve(Room, new(), cancelled));
        Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
        using (MemoryReservation lease = Part.Reserve(Room, new(), default))
        {
            Part.DinoLoaded(lease);
            Assert.Throws<OperationCanceledException>(() => Part.BeforeVae(lease, Room, cancelled));
        }
        Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
    }

    private static void AssertRefused(IdolHostAdmission plan, HostMemoryReading machine, MemoryPolicy policy, long required)
    {
        MemoryFit fit = plan.Preview(machine, policy, VramTier.Auto);
        Assert.Equal(MemoryFitVerdict.Infeasible, fit.Verdict);
        OutOfHostMemoryException failure = Assert.Throws<OutOfHostMemoryException>(() => plan.Reserve(machine, policy, default));
        Assert.Equal(required, failure.RequiredBytes);
        Assert.Equal(fit.Reason, failure.Message);
        Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
    }
}
