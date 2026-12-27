using HartsyInference.Core.Memory.Vram;
using HartsyInference.ThreeD.Models.Hunyuan3D.Part;

namespace HartsyInference.Engine.Planning.Memory;

/// <summary>Host weights common to P3-SAM backends, plus a CPU-only lower bound on the head buffers.</summary>
internal readonly record struct P3SamHostProfile(long OwnedBytes, long MappedBytes, long CpuWorkspaceBytes)
{
    internal static P3SamHostProfile? Read(string checkpoint) =>
        P3SamMemory.Read(checkpoint) is { } profile
            ? new P3SamHostProfile(profile.OwnedBytes, profile.MappedBytes, profile.CpuWorkspaceBytes)
            : null;

    private PartialHostAdmission Admission(bool cpu)
    {
        HostMemoryEstimate weights = new()
        {
            OwnedBytes = OwnedBytes,
            StagedBytes = OwnedBytes,
            MappedBytes = MappedBytes,
            Declared = false,
            Parts = [new HostMemoryPart("P3-SAM convolution slices and head weights", OwnedBytes, 0, true),
                new HostMemoryPart("P3-SAM checkpoint mapping", 0, MappedBytes)],
        };
        return new PartialHostAdmission("P3-SAM", weights, cpu ? CpuWorkspaceBytes : 0,
            cpu ? "P3-SAM mask prediction minimum" : null, UnknownDevicePeak: false);
    }

    internal MemoryFit Preview(HostMemoryReading machine, MemoryPolicy memory, VramTier tier, bool cached, bool cpu)
    {
        string resident = cached ? "already retains" : "load requires";
        string reason = $"P3-SAM {resident} {MemoryReservation.Size(OwnedBytes)} of private F32 weights "
            + $"and {MemoryReservation.Size(MappedBytes)} of file mappings.";
        int points = new P3SamAutoMask.Options().PointCount;
        if (cpu)
            reason += $" Mask prediction for {points:N0} surface points needs at least {MemoryReservation.Size(CpuWorkspaceBytes)} more.";
        reason += " Encoder activations, managed arrays and labeling peaks are unknown.";
        MemoryFit fit = Admission(cpu).Preview(machine, memory, tier, cached, reason);
        if (!cpu) return fit;
        SegmentationWorkspaceBudget work = new(points, CpuWorkspaceBytes, checked((cached ? 0 : OwnedBytes) + CpuWorkspaceBytes));
        return fit with { Host = fit.Host! with { Segmentation = work } };
    }

    /// <summary>Move retained head buffers out of pending once live free readings include them.
    /// The caller still owns the lease and disposes it on failures before the first callback.</summary>
    internal static Action<long>? TrackHeadBuffers(MemoryReservation? workspace)
    {
        if (workspace is null) return null;
        long retained = 0;
        return live =>
        {
            if (live == 0)
            {
                workspace.Dispose();
                return;
            }
            if (live <= retained) return;
            long increase = live - retained;
            workspace.Materialized("host", increase);
            workspace.Materialized("commit", increase);
            retained = live;
        };
    }

    internal MemoryReservation? Reserve(HostMemoryReading machine, MemoryPolicy memory, CancellationToken cancel, bool cached, bool cpu) =>
        Admission(cpu).Reserve(machine, memory, cancel, cached);
}
