using System.ComponentModel;
using System.Runtime.InteropServices;

namespace HartsyInference.Core.Tests.Backends;

/// <summary>An address range of <c>chunks</c> equal chunks that takes the memory of two: every chunk but the last is the same memory, mapped again and again, and the
/// last has its own. A kernel walks it like a tensor of the full size, so whether it reached the end shows in the last chunk alone. Windows only.</summary>
internal sealed unsafe class RepeatedMemory : IDisposable
{
    private const uint PageReadWrite = 4, MemReserve = 0x2000, PageNoAccess = 1, MemRelease = 0x8000, FileMapAllAccess = 0xF001F;
    private const int MapAttempts = 8;

    private readonly nint _section;
    private readonly nint _base;
    private readonly int _chunks;
    private readonly long _chunkBytes;

    public RepeatedMemory(int chunks, long chunkBytes)
    {
        _chunks = chunks;
        _chunkBytes = chunkBytes;
        _section = CreateFileMappingW(-1, 0, PageReadWrite, (uint)(2 * chunkBytes >> 32), (uint)(2 * chunkBytes), null);
        if (_section == 0) throw new Win32Exception();
        // The views need a fixed place, so the range is reserved to find one, released and mapped; another thread may take it in between.
        for (int attempt = 0; attempt < MapAttempts && _base == 0; attempt++) _base = TryMap();
        if (_base != 0) return;
        CloseHandle(_section);
        throw new InvalidOperationException($"No room for {chunks} views of {chunkBytes} bytes in a row.");
    }

    /// <summary>The start of the range.</summary>
    public void* Pointer => (void*)_base;

    /// <summary>The start of the last chunk.</summary>
    public void* Last => (byte*)_base + (_chunks - 1) * _chunkBytes;

    public void Dispose()
    {
        Unmap(_base, _chunks);
        CloseHandle(_section);
    }

    private nint TryMap()
    {
        nint start = VirtualAlloc(0, (nuint)(_chunks * _chunkBytes), MemReserve, PageNoAccess);
        if (start == 0) throw new Win32Exception();
        VirtualFree(start, 0, MemRelease);
        for (int chunk = 0; chunk < _chunks; chunk++)
        {
            long offset = chunk == _chunks - 1 ? _chunkBytes : 0;
            nint at = start + (nint)(chunk * _chunkBytes);
            if (MapViewOfFileEx(_section, FileMapAllAccess, (uint)(offset >> 32), (uint)offset, (nuint)_chunkBytes, at) == at) continue;
            Unmap(start, chunk);
            return 0;
        }
        return start;
    }

    private void Unmap(nint start, int chunks)
    {
        for (int chunk = 0; chunk < chunks; chunk++) UnmapViewOfFile(start + (nint)(chunk * _chunkBytes));
    }

    [DllImport("kernel32", SetLastError = true, CharSet = CharSet.Unicode)]
    private static extern nint CreateFileMappingW(nint file, nint attributes, uint protect, uint sizeHigh, uint sizeLow, string? name);

    [DllImport("kernel32", SetLastError = true)]
    private static extern nint MapViewOfFileEx(nint section, uint access, uint offsetHigh, uint offsetLow, nuint bytes, nint at);

    [DllImport("kernel32", SetLastError = true)]
    private static extern int UnmapViewOfFile(nint at);

    [DllImport("kernel32", SetLastError = true)]
    private static extern nint VirtualAlloc(nint at, nuint bytes, uint type, uint protect);

    [DllImport("kernel32", SetLastError = true)]
    private static extern int VirtualFree(nint at, nuint bytes, uint type);

    [DllImport("kernel32", SetLastError = true)]
    private static extern int CloseHandle(nint handle);
}
