using HartsyInference.Core.Memory.Vram;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Audio;

/// <summary>Verified CPU allocations for a music runner. The same inventory drives preview and execution.</summary>
internal abstract record MusicHostProfile(long MappedBytes)
{
    /// <summary>Private copies held until the runner is evicted.</summary>
    internal abstract long OwnedBytes { get; }

    /// <summary>Request geometry and simultaneous allocations, excluding unsupported phases.</summary>
    internal abstract (int Batch, int Capacity, PartialHostAdmission Admission) Plan(MusicRequest request);

    protected abstract string FamilyId { get; }

    protected abstract string Describe(MusicRequest request);

    /// <summary>Report only a lower bound, including the workspace of a resident runner's next request.</summary>
    internal MemoryFit Preview(MusicRequest request, HostMemoryReading machine, MemoryPolicy memory, VramTier tier, bool cached, bool assumed)
    {
        (int batch, int capacity, PartialHostAdmission admission) = Plan(request);
        MemoryFit fit = admission.Preview(machine, memory, tier, cached, Describe(request));
        HostMemoryFit host = fit.Host!;
        long required = checked(host.Load!.RequiredBytes + admission.WorkspaceBytes);
        MusicWorkspaceBudget music = new(batch, capacity, admission.WorkspaceBytes, required, admission.Phase!)
        {
            Cached = cached, AssumedDefaults = assumed,
        };
        return fit with
        {
            Host = host with { Music = music },
            Estimate = new MemoryEstimate
            {
                FamilyId = FamilyId, Accuracy = MemoryEstimateAccuracy.HeaderOnly,
                Phases = [new MemoryPhase(MemoryComponent.Stage, checked(MappedBytes + OwnedBytes), admission.WorkspaceBytes,
                    OwnedBytes, Streamable: MappedBytes > 0)],
            },
        };
    }
}
