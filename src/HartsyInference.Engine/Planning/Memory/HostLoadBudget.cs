namespace HartsyInference.Engine.Planning.Memory;

/// <summary>A load-only forecast. Free bytes exclude competing reservations and the requested RAM reserve.
/// A null reading is unavailable. Retained weight bytes are reported in the host estimate even on a cache hit.</summary>
public sealed record HostLoadBudget(bool Cached, long RequiredBytes, long? AvailableBytes, long CommitBytes,
    long? CommitAvailableBytes, long ReserveBytes)
{
    /// <summary>Unmaterialized claims by other jobs, already subtracted from available bytes.</summary>
    public long PendingBytes { get; init; }

    /// <summary>Competing private commit claims, already subtracted from available commit.</summary>
    public long PendingCommitBytes { get; init; }

    /// <summary>Waiting for concurrent work may suffice without changing the request.</summary>
    public bool BlockedByReservation { get; init; }
}
