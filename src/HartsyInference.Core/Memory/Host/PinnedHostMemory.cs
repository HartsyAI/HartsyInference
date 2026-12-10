namespace HartsyInference.Core.Memory.Host;

/// <summary>The page-locked host memory this process holds for caches it keeps on the host (an offloaded frame cache), counted across every
/// pipeline and backend, so concurrent clips cannot each lock what one snapshot of free memory allowed, and the host-memory planner can see
/// what is locked. Thread-safe.</summary>
public static class PinnedHostMemory
{
    private static long _bytes;

    /// <summary>Page-locked bytes held now.</summary>
    public static long Bytes => Interlocked.Read(ref _bytes);

    /// <summary>The most the process page-locks in all: half the machine's RAM; zero when the total is not readable.</summary>
    public static long ProcessCapBytes(long? totalBytes) => totalBytes is long total && total > 0 ? total / 2 : 0;

    /// <summary>Reserves <paramref name="bytes"/> when the process total stays within <paramref name="capBytes"/>; false, reserving nothing,
    /// otherwise. A reservation is returned with <see cref="Release"/>.</summary>
    public static bool TryReserve(long bytes, long capBytes)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(bytes);
        while (true)
        {
            long held = Interlocked.Read(ref _bytes);
            if (held + bytes > capBytes)
                return false;
            if (Interlocked.CompareExchange(ref _bytes, held + bytes, held) == held)
                return true;
        }
    }

    /// <summary>Returns a reservation made with <see cref="TryReserve"/>.</summary>
    public static void Release(long bytes)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(bytes);
        if (Interlocked.Add(ref _bytes, -bytes) < 0)
            throw new InvalidOperationException("More page-locked host memory was released than was reserved.");
    }
}
