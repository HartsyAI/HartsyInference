using HartsyInference.Core.Exceptions;
using HartsyInference.Video.Pipelines;

namespace HartsyInference.Engine.Planning.Memory;

/// <summary>One rollout, after prompt encoding. The engine collects RGB frames even for a device-resident cache.
/// The executor announces the actual cache bytes when it places the generator, before the first write.</summary>
internal sealed class FastFramesHostWindow(Func<HostMemoryReading> probe, long outputBytes, CancellationToken cancel)
    : IFastFramesHostBudget, IDisposable
{
    private readonly MemoryReservation _output = MemoryReservation.AcquireHost(probe, outputBytes, cancel);
    private MemoryReservation? _cache;

    public void ReserveCache(long bytes)
    {
        if (_cache is not null) throw new InvalidOperationException("FastFrames already reserved its host rows.");
        _cache = MemoryReservation.AcquireHost(probe, bytes, cancel);
    }

    // The output claim remains live across frames. Its recheck includes every pending cache claim.
    public void Recheck() => _output.RecheckHost(probe, cancel);

    /// <summary>Decline optional K/V on unknown RAM or a known shortage. The caller can reproject each pass.</summary>
    public IDisposable? TryReserveText(long bytes)
    {
        HostMemoryReading OptionalRoom()
        {
            HostMemoryReading reading = probe();
            return reading.LoadRoom(allowStorage: true).HasValue ? reading : reading with { AvailableBytes = 0 };
        }
        try
        {
            return MemoryReservation.AcquireHost(OptionalRoom, bytes, cancel);
        }
        catch (OutOfHostMemoryException)
        {
            return null;
        }
    }

    public void Materialized(long bytes)
    {
        if (_cache is null) throw new InvalidOperationException("FastFrames allocated host rows before placement.");
        Retire(_cache, bytes);
    }

    public void DecoderMaterialized(long bytes) => Retire(_output, bytes);

    internal void Buffered(long bytes) => Retire(_output, bytes);

    private static void Retire(MemoryReservation reservation, long bytes)
    {
        reservation.Materialized("host", bytes);
        reservation.Materialized("commit", bytes);
    }

    public void Dispose()
    {
        _cache?.Dispose();
        _output.Dispose();
    }
}
