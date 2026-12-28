using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Memory.Vram;

namespace HartsyInference.Engine.Planning.Memory;

/// <summary>Host admission for known weight and workspace minima. By default, weights survive
/// generation. A later mapping denotes a new phase after the original weights are released.
/// The caps count the whole run. Live readings already exclude cached weights. The load and the
/// subsequent run acquire the same claims, using fresh free readings and cache state each time.</summary>
internal readonly record struct PartialHostAdmission(string Model, HostMemoryEstimate Weights, long WorkspaceBytes,
    string? Phase, bool UnknownDevicePeak, long ReusedWorkspaceBytes = 0, long? LaterMappingBytes = null, long FirstWorkspaceBytes = 0)
{
    internal MemoryFit Preview(HostMemoryReading machine, MemoryPolicy memory, VramTier tier, bool cached, string reason)
    {
        if ((!cached || WorkspaceBytes > 0) && machine.LoadRoom(memory.AllowsStorage) is null)
            reason += " Available RAM is unknown. Check host memory telemetry before loading.";
        if (RecipeMemoryAdmission.HostBound(memory)) reason += " The requested host memory policy cannot be guaranteed.";
        if (UnknownDevicePeak && (memory.VramLimitBytes.HasValue || memory.VramReserveBytes.HasValue))
            reason += " The requested device memory policy cannot be guaranteed.";
        MemoryFit fit = RecipeMemoryAdmission.PreviewHostLoad(machine, memory, tier, Weights, reason, cached);
        if (WorkspaceBytes == 0) return fit;

        HostMemoryFit host = fit.Host!;
        HostLoadBudget load = host.Load!;
        try
        {
            // Share the exact pending snapshot with the weight forecast, including the retryable flag.
            RecipeMemoryAdmission.ValidateClaims(Claims(machine, memory, cached), (load.PendingBytes, load.PendingCommitBytes));
            return fit;
        }
        catch (OutOfHostMemoryException failure)
        {
            reason = RefusalReason(failure);
            host = host with
            {
                Verdict = HostMemoryVerdict.Infeasible,
                Reason = reason,
                Load = load with { BlockedByReservation = failure.BlockedByReservation },
            };
            return fit with { Host = host, Verdict = MemoryFitVerdict.Infeasible, Reason = reason };
        }
        catch (NotSupportedException missing)
        {
            return fit with { Host = host with { Reason = missing.Message }, Reason = missing.Message };
        }
    }

    /// <summary>Physical RAM can peak in a different phase from commit when file-backed
    /// pages have to stay resident. The two checkpoints never overlap.</summary>
    internal (long First, long Next, long Commit) SeparatePhases(MemoryPolicy memory)
    {
        long mapping = LaterMappingBytes ?? throw new InvalidOperationException("Expected a second checkpoint.");
        long owned = checked(Weights.OwnedBytes + FirstWorkspaceBytes);
        long first = checked(owned + (memory.AllowsStorage ? 0 : Weights.MappedBytes));
        long next = checked(WorkspaceBytes + (memory.AllowsStorage ? 0 : mapping));
        return (first, next, Math.Max(owned, WorkspaceBytes));
    }

    private List<MemoryClaim> Claims(HostMemoryReading machine, MemoryPolicy memory, bool cached)
    {
        if (WorkspaceBytes == 0)
            return RecipeMemoryAdmission.HostClaims(machine, memory, cached, Weights, streamed: false);
        // Check the entire known phase before testing live room, even if the cap is below
        // the weights alone. Warm runs still retain the weights, but need no second copy.
        HostMemoryEstimate phase;
        long committed;
        if (LaterMappingBytes is long nextMapping)
        {
            (long First, long Next, long Commit) phases = SeparatePhases(memory);
            committed = phases.Commit;
            phase = phases.First >= phases.Next ? Weights with { CpuWorkspaceBytes = FirstWorkspaceBytes } : new HostMemoryEstimate
            {
                OwnedBytes = 0, StagedBytes = 0, MappedBytes = nextMapping,
                CpuWorkspaceBytes = WorkspaceBytes, Declared = false, Parts = [],
            };
        }
        else
        {
            phase = Weights with { CpuWorkspaceBytes = checked(WorkspaceBytes + ReusedWorkspaceBytes) };
            committed = cached ? WorkspaceBytes : checked(Weights.OwnedBytes + WorkspaceBytes);
        }
        long physical = RecipeMemoryAdmission.CheckHostLimit(phase, memory, streamed: false, cached);
        long? available = machine.LoadRoom(memory.AllowsStorage) is long free ? Math.Max(0, free - (memory.RamReserveBytes ?? 0)) : null;
        if (available is null && RecipeMemoryAdmission.HostBound(memory))
            throw new NotSupportedException("Available RAM is unknown. Cannot enforce the requested host budget.");
        return [new MemoryClaim("host", cached ? WorkspaceBytes : physical, available),
            new MemoryClaim("commit", committed, machine.AvailableCommitBytes)];
    }

    private string RefusalReason(Exception failure) => Phase is null ? failure.Message
        : $"The {Phase} exceeds the budget. {failure.Message}";

    internal MemoryReservation? Reserve(HostMemoryReading machine, MemoryPolicy memory, CancellationToken cancel, bool cached)
    {
        cancel.ThrowIfCancellationRequested();
        try
        {
            List<MemoryClaim> claims = Claims(machine, memory, cached);
            if (RecipeMemoryAdmission.HostBound(memory))
            {
                RecipeMemoryAdmission.ValidateClaims(claims);
                throw new NotSupportedException($"The full {Model} generation peak is unknown. The requested host memory policy cannot be guaranteed.");
            }
            if (UnknownDevicePeak && (memory.VramLimitBytes.HasValue || memory.VramReserveBytes.HasValue))
            {
                RecipeMemoryAdmission.ValidateClaims(claims);
                throw new NotSupportedException($"The {Model} GPU peak is unknown. The requested device memory policy cannot be guaranteed.");
            }
            return claims.Count == 0 ? null : MemoryReservation.Acquire(claims, cancel);
        }
        catch (OutOfHostMemoryException failure) when (Phase is not null)
        {
            throw new OutOfHostMemoryException(RefusalReason(failure), failure.RequiredBytes,
                failure.TotalBytes, failure.AvailableBytes ?? 0) { BlockedByReservation = failure.BlockedByReservation };
        }
    }
}
