using System.Diagnostics;

namespace HartsyInference.Core.Memory.Host;

/// <summary>Host time spent moving mapped weights toward a device, as running totals in <see cref="Stopwatch"/> ticks, for a caller that wants to
/// split a step into where its host thread went. Ticks only: nothing here waits on a device, and nothing reads a clock unless an upload happens.
/// The totals are process-wide, like the streaming cache they describe (one per backend); read two <see cref="Snapshot"/>s and subtract.</summary>
/// <remarks>The parts overlap in one place: <see cref="Snapshot.ReadTicks"/> counts every read of a mapped tensor, including those inside
/// <see cref="Snapshot.HostCopyTicks"/>. A device copy queued on a stream (a pinned upload) costs the host only its submit; the wait for the
/// bytes happens on the device stream and is not measured here.</remarks>
public static class UploadTimings
{
    private static long _readTicks, _readBytes, _hostCopyTicks, _hostCopyBytes, _hostCopies, _stagedTicks, _stagedCalls, _pinnedSubmitTicks, _pinnedUploads, _pinnedBytes;

    /// <summary>Running totals at one moment.</summary>
    /// <param name="ReadTicks">Reading mapped tensor bytes into host memory (page faults on the file included), for every caller.</param>
    /// <param name="ReadBytes">Bytes those reads moved.</param>
    /// <param name="HostCopyTicks">Making owned host copies: the allocation (page-locking included) and the read into it.</param>
    /// <param name="HostCopyBytes">Bytes of host copies made.</param>
    /// <param name="HostCopies">Host copies made.</param>
    /// <param name="StagedTicks">Uploads of a mapped weight that has no host copy, after its read: the queued copy and the host's wait for it, chunk by chunk.</param>
    /// <param name="StagedCalls">Chunks uploaded that way (one call per chunk of a weight, so a weight larger than the staging chunk counts more than once).</param>
    /// <param name="PinnedSubmitTicks">Queuing an upload that reads a page-locked host copy (the host does not wait for it).</param>
    /// <param name="PinnedUploads">Uploads of that kind.</param>
    /// <param name="PinnedBytes">Bytes they move.</param>
    public readonly record struct Snapshot(long ReadTicks, long ReadBytes, long HostCopyTicks, long HostCopyBytes, long HostCopies,
        long StagedTicks, long StagedCalls, long PinnedSubmitTicks, long PinnedUploads, long PinnedBytes)
    {
        /// <summary>The totals since <paramref name="earlier"/>.</summary>
        public Snapshot Since(Snapshot earlier) => new(ReadTicks - earlier.ReadTicks, ReadBytes - earlier.ReadBytes, HostCopyTicks - earlier.HostCopyTicks,
            HostCopyBytes - earlier.HostCopyBytes, HostCopies - earlier.HostCopies, StagedTicks - earlier.StagedTicks, StagedCalls - earlier.StagedCalls,
            PinnedSubmitTicks - earlier.PinnedSubmitTicks, PinnedUploads - earlier.PinnedUploads, PinnedBytes - earlier.PinnedBytes);

        /// <summary>Converts <paramref name="ticks"/> to milliseconds.</summary>
        public static double Ms(long ticks) => ticks * 1000.0 / Stopwatch.Frequency;
    }

    /// <summary>The running totals now.</summary>
    public static Snapshot Read() => new(Interlocked.Read(ref _readTicks), Interlocked.Read(ref _readBytes), Interlocked.Read(ref _hostCopyTicks),
        Interlocked.Read(ref _hostCopyBytes), Interlocked.Read(ref _hostCopies), Interlocked.Read(ref _stagedTicks), Interlocked.Read(ref _stagedCalls),
        Interlocked.Read(ref _pinnedSubmitTicks), Interlocked.Read(ref _pinnedUploads), Interlocked.Read(ref _pinnedBytes));

    /// <summary>Adds one read of a mapped tensor.</summary>
    internal static void AddRead(long startTimestamp, long bytes)
    {
        Interlocked.Add(ref _readTicks, Stopwatch.GetTimestamp() - startTimestamp);
        Interlocked.Add(ref _readBytes, bytes);
    }

    /// <summary>Adds one host copy made.</summary>
    internal static void AddHostCopy(long startTimestamp, long bytes)
    {
        Interlocked.Add(ref _hostCopyTicks, Stopwatch.GetTimestamp() - startTimestamp);
        Interlocked.Add(ref _hostCopyBytes, bytes);
        Interlocked.Increment(ref _hostCopies);
    }

    /// <summary>Adds the copy-and-wait part of one staged upload.</summary>
    public static void AddStaged(long ticks)
    {
        Interlocked.Add(ref _stagedTicks, ticks);
        Interlocked.Increment(ref _stagedCalls);
    }

    /// <summary>Adds the queuing of one upload from a page-locked host copy.</summary>
    public static void AddPinnedSubmit(long startTimestamp, long bytes)
    {
        Interlocked.Add(ref _pinnedSubmitTicks, Stopwatch.GetTimestamp() - startTimestamp);
        Interlocked.Increment(ref _pinnedUploads);
        Interlocked.Add(ref _pinnedBytes, bytes);
    }
}
