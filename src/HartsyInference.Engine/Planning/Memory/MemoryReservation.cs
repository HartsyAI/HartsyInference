using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Logging;

namespace HartsyInference.Engine.Planning.Memory;

/// <summary>Process-wide promises of memory which are not yet visible in free-memory readings.</summary>
internal sealed class MemoryReservation : IDisposable
{
    private static readonly object Sync = new();
    private static readonly Dictionary<string, long> Pending = new(StringComparer.OrdinalIgnoreCase);
    private readonly Dictionary<string, MemoryClaim> _claims = new(StringComparer.OrdinalIgnoreCase);

    private MemoryReservation() { }

    /// <summary>Use one ledger snapshot for all phases of a load-only forecast.</summary>
    internal static (long Host, long Commit) PendingHost()
    {
        lock (Sync)
            return (Pending.GetValueOrDefault("host"), Pending.GetValueOrDefault("commit"));
    }

    /// <summary>Against a live reading, subtract only unmaterialized claims. Null means telemetry is missing.</summary>
    internal static long? Available(string resource, long? availableBytes)
    {
        if (availableBytes is not long available) return null;
        ArgumentOutOfRangeException.ThrowIfNegative(available);
        lock (Sync)
        {
            return Math.Max(0, available - Pending.GetValueOrDefault(resource));
        }
    }

    /// <summary>Claim mandatory anonymous storage in physical RAM and OS commit even if the first probe is missing.
    /// Storage-backed inputs are independently reclaimable on these loaders.</summary>
    internal static MemoryReservation AcquireHost(HostMemoryReading reading, long bytes, CancellationToken cancel)
    {
        return Acquire([new MemoryClaim("host", bytes, reading.LoadRoom(allowStorage: true)),
            new MemoryClaim("commit", bytes, reading.AvailableCommitBytes)], cancel);
    }

    /// <summary>Reserves all resources together or none. Give raw free readings, without subtracting other leases.</summary>
    internal static MemoryReservation Acquire(IReadOnlyList<MemoryClaim> claims, CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(claims);
        cancel.ThrowIfCancellationRequested();
        MemoryReservation lease = new();
        foreach (MemoryClaim claim in claims)
        {
            ArgumentException.ThrowIfNullOrWhiteSpace(claim.Resource);
            ArgumentOutOfRangeException.ThrowIfNegative(claim.RequiredBytes);
            if (claim.AvailableBytes < 0) throw new ArgumentOutOfRangeException(nameof(claims), "Free memory cannot be negative.");
            if (claim.RequiredBytes == 0) continue;
            long bytes = claim.RequiredBytes;
            long? free = claim.AvailableBytes;
            if (lease._claims.TryGetValue(claim.Resource, out MemoryClaim existing))
            {
                bytes = checked(bytes + existing.RequiredBytes);
                if (existing.AvailableBytes is long first) free = Math.Min(first, free ?? first);
            }
            lease._claims[claim.Resource] = new MemoryClaim(claim.Resource, bytes, free);
        }
        foreach (MemoryClaim claim in lease._claims.Values)
        {
            // Commit telemetry is only implemented on Windows. Retain the claim on every
            // platform so an injected or newly available reading can still be checked.
            if (claim.AvailableBytes is null && (claim.Resource != "commit" || OperatingSystem.IsWindows()))
                Logs.Warning($"[Memory] No free reading for {claim.Resource}. Its {Size(claim.RequiredBytes)} reservation is unverified.");
        }
        lock (Sync)
        {
            cancel.ThrowIfCancellationRequested();
            foreach (MemoryClaim claim in lease._claims.Values)
            {
                long pending = Pending.GetValueOrDefault(claim.Resource);
                if (claim.AvailableBytes is long available && claim.RequiredBytes > available - pending)
                    throw Refusal(claim, Math.Max(0, available - pending), pending);
                _ = checked(pending + claim.RequiredBytes);
            }
            foreach (MemoryClaim claim in lease._claims.Values)
                Pending[claim.Resource] = Pending.GetValueOrDefault(claim.Resource) + claim.RequiredBytes;
        }
        return lease;
    }

    /// <summary>Checks a fresh reading before allocation, after any wait for the device or eviction. Does not count this lease twice.</summary>
    internal void Recheck(string resource, long? availableBytes)
    {
        if (availableBytes is long available) RecheckRoom(resource, available);
    }

    /// <summary>Recheck the pending claim and return room net of competing leases, from the same reading and lock.</summary>
    internal long RecheckRoom(string resource, long available)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(available);
        lock (Sync)
        {
            if (!_claims.TryGetValue(resource, out MemoryClaim claim))
                return Math.Max(0, available - Pending.GetValueOrDefault(resource));
            long pending = Pending[resource] - claim.RequiredBytes;
            if (claim.RequiredBytes > available - pending)
                throw Refusal(claim with { AvailableBytes = available }, Math.Max(0, available - pending), pending);
            return available - pending;
        }
    }

    /// <summary>Retires a measured allocation from the pending ledger once free-memory telemetry already reflects it.</summary>
    internal void Materialized(string resource, long actualBytes)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(actualBytes);
        lock (Sync)
        {
            if (!_claims.TryGetValue(resource, out MemoryClaim claim)) return;
            long bytes = Math.Min(claim.RequiredBytes, actualBytes);
            Release(claim.Resource, bytes);
            if (bytes == claim.RequiredBytes) _claims.Remove(resource);
            else _claims[resource] = claim with { RequiredBytes = claim.RequiredBytes - bytes };
        }
    }

    private static void Release(string resource, long bytes)
    {
        long remaining = Pending[resource] - bytes;
        if (remaining == 0) Pending.Remove(resource);
        else Pending[resource] = remaining;
    }

    /// <summary>Names the resource and incremental shortfall using the same message for preview and execution.</summary>
    internal static Exception Refusal(MemoryClaim claim, long available, long pending)
    {
        string reason = $"{claim.Resource} admission needs {Size(claim.RequiredBytes)}. {Size(available)} is available "
            + $"after {Size(pending)} pending. Free {Size(claim.RequiredBytes - available)} or wait for other work to finish.";
        return claim.Resource.ToLowerInvariant() is "host" or "pinned" or "commit"
            ? new OutOfHostMemoryException(reason, claim.RequiredBytes, 0, available)
            {
                BlockedByReservation = pending > 0 && claim.AvailableBytes >= claim.RequiredBytes,
            }
            : new OutOfVramException(reason, claim.RequiredBytes, available);
    }

    /// <summary>Distinguish a policy limit from live pressure. Increasing a limit does not create physical memory.</summary>
    internal static string LimitReason(string resource, long required, long limit, bool loadOnly = false) =>
        $"{resource} needs {Size(required)}. The configured limit is {Size(limit)}, short by {Size(required - limit)}. "
        + (loadOnly ? $"Known allocations require at least {required:N0} bytes. The full generation peak is unknown."
            : $"Raise the limit to at least {required:N0} bytes and preview again.");

    internal static string Size(long bytes) => bytes >= 1L << 30 ? $"{bytes / (double)(1L << 30):N2} GiB"
        : bytes >= 1L << 20 ? $"{bytes / (double)(1L << 20):N2} MiB"
        : bytes >= 1L << 10 ? $"{bytes / 1024.0:N2} KiB" : $"{bytes:N0} B";

    public void Dispose()
    {
        lock (Sync)
        {
            foreach (MemoryClaim claim in _claims.Values) Release(claim.Resource, claim.RequiredBytes);
            _claims.Clear();
        }
    }
}
