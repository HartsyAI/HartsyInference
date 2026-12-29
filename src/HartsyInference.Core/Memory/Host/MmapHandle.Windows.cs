using System.Buffers;
using System.Runtime.InteropServices;

namespace HartsyInference.Core.Memory.Host;

public sealed unsafe partial class MmapHandle
{
    private const int ErrorNotLocked = 158;

    /// <summary>Upper bound for a single working-set query made under the mapping's disposal gate.</summary>
    internal const int IdlePageBatch = 1024;

    /// <summary>Only resident, unlocked, read-only file pages in this view are eligible.</summary>
    internal static bool CanTrimIdlePage(nuint attributes)
    {
        // PSAPI_WORKING_SET_EX_BLOCK. Other fields are undefined unless Valid is set.
        const uint valid = 1, shareable = 1u << 15, locked = 1u << 22, large = 1u << 23, bad = 1u << 31;
        const uint readOnly = 2;
        // Windows can report ShareCount=7 even for a fresh file with one view. Only this view
        // leaves the working set. Another view can still hold the page, so never credit that as RAM.
        return (attributes & (valid | shareable | locked | large | bad)) == (valid | shareable)
            && ((attributes >> 4) & 0x7ff) == readOnly;
    }

    /// <summary>Trims a batch of whole pages from an idle read-only mapping. The caller must exclude readers and
    /// host registration until this returns. The result counts observed working-set exits, not free system RAM.</summary>
    internal bool TryTrimIdlePages(long offset, int pages, out long exitedBytes)
    {
        exitedBytes = 0;
        int page = Environment.SystemPageSize;
        if (!OperatingSystem.IsWindows() || pages is <= 0 or > IdlePageBatch || offset < 0
            || offset % page != 0 || offset > ByteLength - (long)pages * page)
            return false;
        lock (_gate)
        {
            if (_basePointer == 0) return false;
            WorkingSetPage[] batch = ArrayPool<WorkingSetPage>.Shared.Rent(pages);
            try
            {
                fixed (WorkingSetPage* entries = batch)
                {
                    for (int i = 0; i < pages; i++)
                        entries[i] = new WorkingSetPage { Address = _basePointer + (nint)offset + i * page, Attributes = 0 };
                    if (QueryWorkingSetEx(-1, entries, (uint)(pages * sizeof(WorkingSetPage))) == 0) return false;
                    int touched = 0;
                    for (int i = 0; i < pages;)
                    {
                        if (!CanTrimIdlePage(entries[i].Attributes))
                        {
                            i++;
                            continue;
                        }
                        nint start = entries[i].Address;
                        int first = i;
                        // Compact the queried addresses for the second measurement, skipping gaps and locked pages.
                        do
                        {
                            entries[touched++] = entries[i++];
                        }
                        while (i < pages && CanTrimIdlePage(entries[i].Attributes));
                        // VirtualUnlock on unlocked pages removes them from the working set and reports ERROR_NOT_LOCKED.
                        if (VirtualUnlock(start, (nuint)((i - first) * page)) != 0 || Marshal.GetLastPInvokeError() != ErrorNotLocked)
                            return false;
                    }
                    if (touched == 0) return true;
                    if (QueryWorkingSetEx(-1, entries, (uint)(touched * sizeof(WorkingSetPage))) == 0) return false;
                    for (int i = 0; i < touched; i++)
                        if ((entries[i].Attributes & 1) == 0) exitedBytes += page;
                    return true;
                }
            }
            finally
            {
                ArrayPool<WorkingSetPage>.Shared.Return(batch);
            }
        }
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct WorkingSetPage
    {
        public nint Address;
        public nuint Attributes;
    }

    [LibraryImport("kernel32.dll", EntryPoint = "K32QueryWorkingSetEx")]
    private static partial int QueryWorkingSetEx(nint process, WorkingSetPage* entries, uint bytes);

    [LibraryImport("kernel32.dll", SetLastError = true)]
    private static partial int VirtualUnlock(nint address, nuint bytes);
}
