using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Logging;

namespace HartsyInference.Engine.Planning.Memory;

/// <summary>Process-wide promises of memory which are not yet visible in free-memory readings.</summary>
internal sealed class MemoryReservation : IDisposable
{
    private static readonly object Sync = new();
    private static readonly Dictionary<string, long> Pending = new(StringComparer.OrdinalIgnoreCase);
    private static (ulong Host, ulong Commit) _released;
    private readonly Dictionary<string, MemoryClaim> _claims = new(StringComparer.OrdinalIgnoreCase);

    private MemoryReservation() { }

    /// <summary>Use one ledger snapshot for all phases of a load-only forecast.</summary>
    internal static (long Host, long Commit) PendingHost()
    {
        lock (Sync)
            return (Pending.GetValueOrDefault("host"), Pending.GetValueOrDefault("commit"));
    }

    /// <summary>Subtract a single snapshot of outstanding promises from both physical readings and commit.</summary>
    internal static HostMemoryReading AvailableHost(HostMemoryReading reading)
    {
        (long host, long commit) = PendingHost();
        return Subtract(reading, (ulong)host, (ulong)commit);
    }

    /// <summary>Read-only forecast. As in RecheckHost, retry once if a promise retired during the probe.
    /// Charge another overlap to the reading itself, since retired bytes cannot be recovered by waiting for a lease.</summary>
    internal static (HostMemoryReading Raw, HostMemoryReading Available) SampleHost(
        Func<HostMemoryReading> probe, CancellationToken cancel)
    {
        for (int attempt = 0; ; attempt++)
        {
            cancel.ThrowIfCancellationRequested();
            (ulong Host, ulong Commit) before;
            lock (Sync) before = _released;
            HostMemoryReading now = probe();
            lock (Sync)
            {
                cancel.ThrowIfCancellationRequested();
                if (attempt == 0 && before != _released) continue;
                HostMemoryReading raw = Subtract(now, unchecked(_released.Host - before.Host), unchecked(_released.Commit - before.Commit));
                return (raw, AvailableHost(raw));
            }
        }
    }

    private static HostMemoryReading Subtract(HostMemoryReading reading, ulong host, ulong commit) => reading with
    {
        AvailableBytes = Remaining(reading.AvailableBytes, host),
        AnonymousRoomBytes = Remaining(reading.AnonymousRoomBytes, host),
        AvailableCommitBytes = Remaining(reading.AvailableCommitBytes, commit),
    };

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

    /// <summary>Keep the claim pending until the sample and any concurrent retirements agree.</summary>
    internal static MemoryReservation AcquireHost(Func<HostMemoryReading> probe, long bytes, CancellationToken cancel)
    {
        cancel.ThrowIfCancellationRequested();
        (ulong Host, ulong Commit) before;
        lock (Sync) before = _released;
        HostMemoryReading first = probe();
        MemoryReservation lease = AcquireHost(first, bytes, cancel);
        try
        {
            lock (Sync)
            {
                if (before == _released) return lease;
            }
            lease.RecheckHost(probe, first, before, cancel);
            return lease;
        }
        catch
        {
            lease.Dispose();
            throw;
        }
    }

    /// <summary>Sample outside the ledger lock. On repeated overlap, conservatively charge releases since the last sample began.</summary>
    internal void RecheckHost(Func<HostMemoryReading> probe, CancellationToken cancel) =>
        RecheckHost(probe, default, default, cancel);

    private void RecheckHost(Func<HostMemoryReading> probe, HostMemoryReading first,
        (ulong Host, ulong Commit) sampled, CancellationToken cancel)
    {
        long? host = first.LoadRoom(allowStorage: true);
        long? commit = first.AvailableCommitBytes;
        for (int attempt = 0; ; attempt++)
        {
            cancel.ThrowIfCancellationRequested();
            (ulong Host, ulong Commit) before;
            lock (Sync) before = _released;
            HostMemoryReading now = probe();
            // A missing field on retry cannot invalidate a known constraint from an earlier sample.
            if (now.LoadRoom(allowStorage: true) is long ram) (host, sampled.Host) = (ram, before.Host);
            if (now.AvailableCommitBytes is long available) (commit, sampled.Commit) = (available, before.Commit);
            lock (Sync)
            {
                cancel.ThrowIfCancellationRequested();
                if (attempt == 0 && before != _released) continue;
                Recheck("host", Remaining(host, unchecked(_released.Host - sampled.Host)));
                Recheck("commit", Remaining(commit, unchecked(_released.Commit - sampled.Commit)));
                return;
            }
        }
    }

    private static long? Remaining(long? room, ulong released)
    {
        if (room is not long available) return null;
        ArgumentOutOfRangeException.ThrowIfNegative(available);
        return released >= (ulong)available ? 0 : available - (long)released;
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

    /// <summary>Replace a drained device phase in one transaction. The selector does arithmetic only, using
    /// the free reading net of other claims. A refusal or cancellation leaves the previous claim intact.</summary>
    internal static MemoryReservation NextDevicePhase(MemoryReservation? previous, string device, long room,
        Func<long, long> selectBytes, CancellationToken cancel)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(device);
        ArgumentOutOfRangeException.ThrowIfNegative(room);
        if (device.ToLowerInvariant() is "host" or "commit" or "pinned") throw new ArgumentException("Expected a device.", nameof(device));
        MemoryReservation next = new();
        lock (Sync)
        {
            cancel.ThrowIfCancellationRequested();
            long own = previous?._claims.GetValueOrDefault(device).RequiredBytes ?? 0;
            long other = Pending.GetValueOrDefault(device) - own;
            long available = Math.Max(0, room - other);
            long required = selectBytes(available);
            ArgumentOutOfRangeException.ThrowIfNegativeOrZero(required);
            MemoryClaim claim = new(device, required, room);
            if (required > available) throw Refusal(claim, available, other);
            cancel.ThrowIfCancellationRequested();
            next._claims.Add(device, claim);
            Pending[device] = checked(other + required);
            previous?._claims.Remove(device);
        }
        return next;
    }

    /// <summary>Checks a fresh reading before allocation, after any wait for the device or eviction. Does not count this lease twice.</summary>
    internal void Recheck(string resource, long? availableBytes)
    {
        if (availableBytes is long available) RecheckRoom(resource, available);
    }

    /// <summary>Recheck the pending claim and return room net of competing leases, from the same reading and lock.</summary>
    /// <param name="resource">Key of the original claim.</param>
    /// <param name="available">Current free bytes before subtracting competing leases.</param>
    /// <param name="requiredNow">During a partial upload, check the remaining phase without
    /// releasing the rest of the original promise until the allocation is confirmed.</param>
    internal long RecheckRoom(string resource, long available, long? requiredNow = null)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(available);
        if (requiredNow.HasValue) ArgumentOutOfRangeException.ThrowIfNegative(requiredNow.Value);
        lock (Sync)
        {
            if (!_claims.TryGetValue(resource, out MemoryClaim claim))
                return Math.Max(0, available - Pending.GetValueOrDefault(resource));
            long pending = Pending[resource] - claim.RequiredBytes;
            long required = requiredNow ?? claim.RequiredBytes;
            if (required > available - pending)
                throw Refusal(claim with { AvailableBytes = available, RequiredBytes = required }, Math.Max(0, available - pending), pending);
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
        // A disposed claim may already have materialized. Its bytes can disappear from Pending during a free-memory probe.
        if (resource.Equals("host", StringComparison.OrdinalIgnoreCase)) _released.Host = unchecked(_released.Host + (ulong)bytes);
        if (resource.Equals("commit", StringComparison.OrdinalIgnoreCase)) _released.Commit = unchecked(_released.Commit + (ulong)bytes);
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
