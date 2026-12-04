namespace HartsyInference.Core.Runtime;

/// <summary>The slot arithmetic of a stream played at a fixed period: slot <c>k</c> opens at <c>origin + k · period</c>, and a listener that holds
/// <see cref="LeadSlots"/> slots before it plays needs slot <c>k</c> by <c>origin + (lead + k) · period</c>. A slot ready after that is late for
/// the listener; one ready more than <c>lead + 2</c> periods after it opened is a stall, and the clock rebases so that slot opens when it was ready,
/// rather than the following slots running back to back to catch up. All times are <see cref="MonotonicClock.NowNs"/> readings.</summary>
/// <remarks>Shared by the live routes: <c>DuplexVoiceSession</c> ticks a model step per slot, and the Duo live session paces finished chunks
/// out on it. Not thread-safe: one thread marks slots; the counters can be read from any thread.</remarks>
public sealed class PacedClock
{
    private long _originNs;
    private long _late;
    private long _rebases;

    /// <param name="periodNs">Length of one slot in nanoseconds.</param>
    /// <param name="leadSlots">Slots a listener holds before it starts playing.</param>
    public PacedClock(long periodNs, int leadSlots)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(periodNs, 1);
        ArgumentOutOfRangeException.ThrowIfNegative(leadSlots);
        PeriodNs = periodNs;
        LeadSlots = leadSlots;
    }

    /// <summary>Length of one slot in nanoseconds.</summary>
    public long PeriodNs { get; }

    /// <summary>Slots a listener holds before it starts playing.</summary>
    public int LeadSlots { get; }

    /// <summary>Slots that were ready after a listener with <see cref="LeadSlots"/> needed them.</summary>
    public long Late => Volatile.Read(ref _late);

    /// <summary>Stalls after which the clock restarted from the stalled slot.</summary>
    public long Rebases => Volatile.Read(ref _rebases);

    /// <summary>Puts slot 0 at <paramref name="originNs"/>.</summary>
    public void Start(long originNs) => _originNs = originNs;

    /// <summary>Puts slot <paramref name="slot"/> at <paramref name="nowNs"/> without counting a stall: for a stream that paused on purpose (nothing to
    /// play), not one that fell behind.</summary>
    public void Restart(long slot, long nowNs) => _originNs = nowNs - (slot * PeriodNs);

    /// <summary>When slot <paramref name="slot"/> opens.</summary>
    public long SlotNs(long slot) => _originNs + (slot * PeriodNs);

    /// <summary>When a listener holding <see cref="LeadSlots"/> slots needs slot <paramref name="slot"/>.</summary>
    public long DueNs(long slot) => _originNs + ((LeadSlots + slot) * PeriodNs);

    /// <summary>Records that slot <paramref name="slot"/> was ready at <paramref name="readyNs"/>: late when after <see cref="DueNs"/>, and a rebase
    /// (the slot now opens at <paramref name="readyNs"/>) when more than <c>lead + 2</c> periods after it opened.</summary>
    public PaceMark Mark(long slot, long readyNs)
    {
        long due = DueNs(slot);
        bool late = readyNs > due;
        if (late)
        {
            Interlocked.Increment(ref _late);
        }
        bool rebased = readyNs - SlotNs(slot) > (LeadSlots + 2L) * PeriodNs;
        if (rebased)
        {
            _originNs = readyNs - (slot * PeriodNs);
            Interlocked.Increment(ref _rebases);
        }
        return new PaceMark(late, rebased, readyNs - due);
    }
}

/// <summary>What <see cref="PacedClock.Mark"/> saw for one slot.</summary>
/// <param name="Late">Ready after a listener with the clock's lead needed it.</param>
/// <param name="Rebased">A stall: the clock now starts this slot when it was ready.</param>
/// <param name="LatenessNs">Ready time minus the listener's need time, measured before any rebase; negative when early.</param>
public readonly record struct PaceMark(bool Late, bool Rebased, long LatenessNs);
