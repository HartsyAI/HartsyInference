using HartsyInference.Core.Memory.Vram;

namespace HartsyInference.Engine.Planning.Memory;

/// <summary>CPU conditioning shared by Idol, Turbo and Budget3D. Every request opens both files
/// afresh. The pipeline releases the encoder and its mapping before it calls the VAE loader.</summary>
internal readonly record struct IdolHostAdmission(IdolConditioningProfile Profile)
{
    private PartialHostAdmission Admission()
    {
        HostMemoryEstimate dino = new()
        {
            OwnedBytes = Profile.DinoOwnedBytes, StagedBytes = Profile.DinoOwnedBytes,
            MappedBytes = Profile.DinoMappedBytes, Declared = false,
            Parts = [new HostMemoryPart("Idol DINOv3 F32 copies", Profile.DinoOwnedBytes, 0, true),
                new HostMemoryPart("Idol DINOv3 mapping", 0, Profile.DinoMappedBytes)],
        };
        return new PartialHostAdmission("Idol", dino, Profile.VaeWorkspaceBytes, "Idol conditioning minimum",
            UnknownDevicePeak: false, LaterMappingBytes: Profile.VaeMappedBytes, FirstWorkspaceBytes: Profile.DinoWorkspaceBytes);
    }

    internal MemoryFit Preview(HostMemoryReading machine, MemoryPolicy policy, VramTier tier)
    {
        PartialHostAdmission admission = Admission();
        (long first, long next, long required) = admission.SeparatePhases(policy);
        string reason = $"Idol CPU conditioning needs at least {MemoryReservation.Size(required)} of private memory. "
            + $"DINOv3 needs {MemoryReservation.Size(Profile.DinoOwnedBytes)} of copies plus {MemoryReservation.Size(Profile.DinoWorkspaceBytes)} of workspace. "
            + $"The later VAE convolution and retained features need {MemoryReservation.Size(Profile.VaeWorkspaceBytes)}. "
            + "The complete matting, encoder, denoising and splat decode peaks are unknown.";
        MemoryFit fit = admission.Preview(machine, policy, tier, cached: false, reason);
        ConditioningWorkspaceBudget work = new(Profile.FeatureBytes, Profile.VaeMappedBytes, Profile.VaeWorkspaceBytes, required,
            Math.Max(first, next), first >= next ? "DINOv3" : "VAE",
            Profile.DinoOwnedBytes + Profile.DinoWorkspaceBytes >= Profile.VaeWorkspaceBytes ? "DINOv3" : "VAE")
        {
            EncoderWorkspaceBytes = Profile.DinoWorkspaceBytes,
        };
        return fit with { Host = fit.Host! with { Conditioning = work } };
    }

    internal MemoryReservation Reserve(HostMemoryReading machine, MemoryPolicy policy, CancellationToken cancel) =>
        Admission().Reserve(machine, policy, cancel, cached: false)!;

    internal static void Recheck(MemoryReservation lease, HostMemoryReading machine)
    {
        // A hard host policy never reaches execution until the rest of the pipeline is profiled.
        lease.Recheck("host", machine.LoadRoom(allowStorage: true));
        lease.Recheck("commit", machine.AvailableCommitBytes);
    }

    internal void DinoLoaded(MemoryReservation lease)
    {
        lease.Materialized("host", Profile.DinoOwnedBytes);
        lease.Materialized("commit", Profile.DinoOwnedBytes);
    }

    internal MemoryReservation BeforeVae(MemoryReservation lease, HostMemoryReading machine, CancellationToken cancel)
    {
        // The encoder is gone. Its output already reduces live free memory. Acquire the new
        // private claims together, before opening the second mapping or allocating any pixels.
        lease.Dispose();
        return MemoryReservation.AcquireHost(machine, checked(Profile.VaeWorkspaceBytes - Profile.FeatureBytes), cancel);
    }
}
