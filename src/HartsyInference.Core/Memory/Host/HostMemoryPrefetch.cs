using System.Runtime.InteropServices;

namespace HartsyInference.Core.Memory.Host;

/// <summary>Asks the OS to bring mapped file ranges into memory ahead of use: <c>PrefetchVirtualMemory</c> on Windows, <c>madvise(MADV_WILLNEED)</c> on Linux.</summary>
/// <remarks>A hint, never load-bearing: false means the OS declined or the platform has no call, and the range is read on demand as before.</remarks>
public static unsafe partial class HostMemoryPrefetch
{
    private const int MadvWillNeed = 3;
    private const int MadvPopulateRead = 22;

    /// <summary>Hints that <paramref name="length"/> bytes at <paramref name="start"/> will be read soon. The caller keeps the mapping alive for the call.</summary>
    public static bool Prefetch(byte* start, long length)
    {
        if (length <= 0) return false;
        ReadOnlySpan<(nint Start, long Length)> one = [((nint)start, length)];
        return Prefetch(one);
    }

    /// <summary>Reads a range into memory and maps it before returning (<c>MADV_POPULATE_READ</c>, Linux 5.14 and later); false where the call is missing or refused.</summary>
    public static bool Populate(byte* start, long length)
    {
        if (length <= 0 || !OperatingSystem.IsLinux()) return false;
        long page = Environment.SystemPageSize;
        long aligned = (long)start / page * page;
        try
        {
            return Madvise((nint)aligned, (nuint)(length + ((long)start - aligned)), MadvPopulateRead) == 0;
        }
        catch (Exception ex) when (ex is EntryPointNotFoundException or DllNotFoundException or BadImageFormatException)
        {
            return false;
        }
    }

    /// <summary>Hints several ranges at once; on Windows the kernel queues them as one batch, so the reads overlap.</summary>
    public static bool Prefetch(ReadOnlySpan<(nint Start, long Length)> ranges)
    {
        if (ranges.IsEmpty) return false;
        try
        {
            if (OperatingSystem.IsWindows()) return PrefetchWindows(ranges);
            if (OperatingSystem.IsLinux()) return PrefetchLinux(ranges);
        }
        catch (Exception ex) when (ex is EntryPointNotFoundException or DllNotFoundException or BadImageFormatException)
        {
            return false;
        }
        return false;
    }

    private static bool PrefetchWindows(ReadOnlySpan<(nint Start, long Length)> ranges)
    {
        Span<MemoryRangeEntry> entries = ranges.Length <= 64 ? stackalloc MemoryRangeEntry[ranges.Length] : new MemoryRangeEntry[ranges.Length];
        for (int i = 0; i < ranges.Length; i++) entries[i] = new MemoryRangeEntry { VirtualAddress = ranges[i].Start, NumberOfBytes = (nuint)ranges[i].Length };
        fixed (MemoryRangeEntry* p = entries) return PrefetchVirtualMemory(-1, (nuint)entries.Length, p, 0);
    }

    private static bool PrefetchLinux(ReadOnlySpan<(nint Start, long Length)> ranges)
    {
        long page = Environment.SystemPageSize;
        bool all = true;
        foreach ((nint start, long length) in ranges)
        {
            nint aligned = (nint)((long)start / page * page);
            all &= Madvise(aligned, (nuint)(length + ((long)start - (long)aligned)), MadvWillNeed) == 0;
        }
        return all;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct MemoryRangeEntry
    {
        public nint VirtualAddress;
        public nuint NumberOfBytes;
    }

    [LibraryImport("kernel32.dll", EntryPoint = "PrefetchVirtualMemory")]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static partial bool PrefetchVirtualMemory(nint process, nuint entryCount, MemoryRangeEntry* entries, uint flags);

    [LibraryImport("libc", EntryPoint = "madvise")]
    private static partial int Madvise(nint address, nuint length, int advice);
}
