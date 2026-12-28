using System.IO.MemoryMappedFiles;
using System.Runtime.InteropServices;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Logging;
using Microsoft.Win32.SafeHandles;

namespace HartsyInference.Core.Memory.Host;

/// <summary>Manages the lifetime of a memory-mapped file for zero-copy model weight loading.</summary>
public sealed unsafe partial class MmapHandle : IDisposable
{
    // 4 on the x86_64 and arm64 ABIs this targets (glibc and musl); s390x uses 6.
    private const int PosixFadvDontNeed = 4;

    private static long _liveBytes;

    private nint _basePointer;
    private MemoryMappedFile? _mmf;
    private MemoryMappedViewAccessor? _accessor;
    private readonly SafeFileHandle _fileHandle;
    private readonly object _gate = new();

    private MmapHandle(MemoryMappedFile mmf, MemoryMappedViewAccessor accessor, SafeFileHandle fileHandle, byte* basePointer,
        long byteLength, string filePath)
    {
        _mmf = mmf;
        _accessor = accessor;
        _fileHandle = fileHandle;
        _basePointer = (nint)basePointer;
        ByteLength = byteLength;
        FilePath = filePath;
        Interlocked.Add(ref _liveBytes, byteLength);
    }

    /// <summary>Bytes of every mapping not yet released, process-wide; a model unload must bring it back to where it was.</summary>
    public static long LiveMappedBytes => Interlocked.Read(ref _liveBytes);

    /// <summary>Total byte length of the memory-mapped region.</summary>
    public long ByteLength { get; }

    /// <summary>Whether the mapping has been released.</summary>
    public bool IsDisposed => Volatile.Read(ref _basePointer) == 0;

    /// <summary>File path that was mapped.</summary>
    public string FilePath { get; }

    /// <summary>Base pointer to the start of the mapped memory. Throws if disposed.</summary>
    public byte* BasePointer
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        get
        {
            nint ptr = _basePointer;
            if (ptr == 0)
                throw new ObjectDisposedException(nameof(MmapHandle));
            return (byte*)ptr;
        }
    }

    /// <summary>Opens a file as a read-only memory-mapped region.</summary>
    public static MmapHandle OpenRead(string filePath)
    {
        if (!File.Exists(filePath))
            throw new FileNotFoundException($"Model file not found: {filePath}", filePath);

        // Open the file ourselves and measure the stream so the length follows symlinks to the
        // real target. FileInfo.Length reports the link's own size for a symlink, which yields a
        // truncated mapping and a bogus "invalid header length" on otherwise-valid weight files.
        return OpenReadOwned(new FileStream(filePath, FileMode.Open, FileAccess.Read, FileShare.Read), filePath);
    }

    /// <summary>Take ownership of the open stream, including on failure. Map it from offset zero so
    /// the mapping and positional reads use the same file that the caller inspected.</summary>
    internal static MmapHandle OpenReadOwned(FileStream source, string filePath)
    {
        ArgumentNullException.ThrowIfNull(source);
        MemoryMappedFile? mmf = null;
        MemoryMappedViewAccessor? accessor = null;
        byte* pointer = null;
        try
        {
            long fileLength = source.Length;
            mmf = MemoryMappedFile.CreateFromFile(
                source, null, 0, MemoryMappedFileAccess.Read, HandleInheritability.None, leaveOpen: false);
            accessor = mmf.CreateViewAccessor(0, fileLength, MemoryMappedFileAccess.Read);
            accessor.SafeMemoryMappedViewHandle.AcquirePointer(ref pointer);
            return new MmapHandle(mmf, accessor, source.SafeFileHandle, pointer, fileLength, filePath);
        }
        catch
        {
            if (pointer != null) accessor!.SafeMemoryMappedViewHandle.ReleasePointer();
            accessor?.Dispose();
            if (mmf is null) source.Dispose();
            else mmf.Dispose();
            throw;
        }
    }

    /// <summary>Returns a pointer offset from the base; allows an offset equal to <see cref="ByteLength"/> so trailing zero-byte marker tensors resolve to a valid past-the-end pointer.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public byte* PointerAt(long byteOffset)
    {
        nint ptr = _basePointer;
        if (ptr == 0)
            throw new ObjectDisposedException(nameof(MmapHandle));

        // Allow byteOffset == ByteLength so 0-byte marker tensors at the end of a file
        // (e.g. ComfyUI fp8_scaled `*.scaled_fp8` markers with shape=[0]) return a
        // past-the-end pointer that callers must not read from.
        if ((ulong)byteOffset > (ulong)ByteLength)
            throw new ArgumentOutOfRangeException(nameof(byteOffset));

        return (byte*)ptr + byteOffset;
    }

    /// <summary>Reads bytes of the mapped file by positional read through the handle that created the mapping, bypassing the mapping itself.</summary>
    /// <remarks>Safe from several threads at once, and the reads overlap: a network volume serves one reader far slower than several.</remarks>
    /// <exception cref="ObjectDisposedException">The handle was disposed before the read started.</exception>
    public void ReadAt(long offset, Span<byte> destination)
    {
        // A fast path only: Dispose can run right after this check, and the handle reference below is what guards the read.
        if (Volatile.Read(ref _basePointer) == 0)
            throw new ObjectDisposedException(nameof(MmapHandle));
        if (offset < 0 || offset > ByteLength - destination.Length)
            throw new ArgumentOutOfRangeException(nameof(offset), $"Read of {destination.Length} bytes at {offset} is outside the {ByteLength}-byte mapping.");
        // A reference on the file handle, not a lock, keeps it open for this read: Dispose's close takes effect once the last reader
        // releases it, and a read that starts after the close throws ObjectDisposedException here.
        bool referenced = false;
        try
        {
            _fileHandle.DangerousAddRef(ref referenced);
            int done = 0;
            while (done < destination.Length)
            {
                int read = RandomAccess.Read(_fileHandle, destination[done..], offset + done);
                if (read == 0)
                    throw new HartsyInferenceException($"'{FilePath}' ended after {done} of {destination.Length} bytes at offset {offset}; the file changed while it was mapped.");
                done += read;
            }
        }
        finally
        {
            if (referenced) _fileHandle.DangerousRelease();
        }
    }

    /// <summary>Hints the kernel about access to a byte range; false where madvise is unavailable or refuses, and never load-bearing.</summary>
    public bool Advise(long offset, long length, MmapAdvice advice)
    {
        if (Volatile.Read(ref _basePointer) == 0)
            throw new ObjectDisposedException(nameof(MmapHandle));
        if (offset < 0 || length < 0 || offset > ByteLength - length)
            throw new ArgumentOutOfRangeException(nameof(length), $"Range [{offset}, {offset + length}) is outside the {ByteLength}-byte mapping.");
        if (length == 0 || !OperatingSystem.IsLinux())
            return false;

        // Under the same gate Dispose takes, so the view cannot be unmapped between the check and the hint.
        lock (_gate)
        {
            nint ptr = _basePointer;
            if (ptr == 0)
                throw new ObjectDisposedException(nameof(MmapHandle));

            // madvise wants a page-aligned start; widening downward keeps the requested range covered.
            long page = Environment.SystemPageSize;
            long start = offset / page * page;
            long span = offset + length - start;
            try
            {
                return MadviseChecked(ptr + (nint)start, (nuint)span, (int)advice) == 0;
            }
            catch (EntryPointNotFoundException) { return false; }
            catch (DllNotFoundException) { return false; }
            catch (BadImageFormatException) { return false; }
        }
    }

    /// <summary>Advises the kernel that nothing on the host will read a byte range again (Linux only): <c>MADV_DONTNEED</c> on this process's
    /// view of the range, so its page-table entries no longer hold the pages, then <c>POSIX_FADV_DONTNEED</c> on the file, so the clean pages no
    /// other process maps leave the page cache. The range stays mapped and read-only: a later read faults the bytes back from the file. Dirty,
    /// writeback and otherwise mapped pages are skipped by the kernel, so the count is what was advised, not what left memory.</summary>
    /// <returns>The bytes advised, the range shrunk inward to whole pages; 0 off Linux, after <see cref="Dispose"/>, or when a call fails
    /// (logged with its error number).</returns>
    public long DropPages(long offset, long length)
    {
        if (offset < 0 || length < 0 || offset > ByteLength - length)
            throw new ArgumentOutOfRangeException(nameof(length), $"Range [{offset}, {offset + length}) is outside the {ByteLength}-byte mapping.");
        long page = Environment.SystemPageSize;
        // Inward, so a page shared with a neighbouring range that is still in use is left alone.
        long start = (offset + page - 1) / page * page;
        long end = (offset + length) / page * page;
        if (end <= start || !OperatingSystem.IsLinux())
            return 0;
        // Under the gate Dispose takes, so the view cannot be unmapped (and its address reused) between the check and madvise.
        // posix_fadvise runs outside it: it needs only the file handle (kept open by the reference below), and over a large range
        // it can take long enough that holding the gate would stall readers of the same mapping.
        lock (_gate)
        {
            nint ptr = _basePointer;
            if (ptr == 0)
                return 0;
            try
            {
                if (MadviseChecked(ptr + (nint)start, (nuint)(end - start), (int)MmapAdvice.DontNeed) != 0)
                {
                    Logs.Warning($"[mmap] madvise(MADV_DONTNEED) on '{FilePath}' [{start}, {end}) failed: errno {Marshal.GetLastPInvokeError()}.");
                    return 0;
                }
            }
            catch (Exception ex) when (ex is EntryPointNotFoundException or DllNotFoundException or BadImageFormatException)
            {
                Logs.Warning($"[mmap] Advising the pages of '{FilePath}' away failed: {ex.Message}");
                return 0;
            }
        }

        bool referenced = false;
        try
        {
            _fileHandle.DangerousAddRef(ref referenced);
            // posix_fadvise returns the error number itself rather than -1. OpenRead maps from file offset 0, so the
            // mapping offset is also the file offset it wants; a view mapped at another offset would advise the wrong range.
            int error = PosixFadvise((int)_fileHandle.DangerousGetHandle(), start, end - start, PosixFadvDontNeed);
            if (error == 0)
                return end - start;
            Logs.Warning($"[mmap] posix_fadvise(POSIX_FADV_DONTNEED) on '{FilePath}' [{start}, {end}) failed: errno {error}.");
            return 0;
        }
        catch (Exception ex) when (ex is EntryPointNotFoundException or DllNotFoundException or BadImageFormatException or ObjectDisposedException)
        {
            Logs.Warning($"[mmap] Advising the pages of '{FilePath}' away failed: {ex.Message}");
            return 0;
        }
        finally
        {
            if (referenced) _fileHandle.DangerousRelease();
        }
    }

    [LibraryImport("libc", EntryPoint = "madvise", SetLastError = true)]
    private static partial int MadviseChecked(nint address, nuint length, int advice);

    [LibraryImport("libc", EntryPoint = "posix_fadvise")]
    private static partial int PosixFadvise(int fd, long offset, long length, int advice);

    /// <summary>Releases the memory-mapped view and file via atomic pointer exchange.</summary>
    public void Dispose()
    {
        // In-flight ReadAt calls hold a reference on the file handle, so its close here takes effect when the last of them releases it.
        // The gate also orders concurrent Dispose calls and keeps the view mapped while DropPages or Advise use it.
        lock (_gate)
        {
            nint ptr = Interlocked.Exchange(ref _basePointer, 0);
            if (ptr != 0)
            {
                _accessor?.SafeMemoryMappedViewHandle.ReleasePointer();
                _accessor?.Dispose();
                _accessor = null;
                _mmf?.Dispose();
                _mmf = null;
                Interlocked.Add(ref _liveBytes, -ByteLength);
            }
        }
        GC.SuppressFinalize(this);
    }

    ~MmapHandle()
    {
        nint ptr = Interlocked.Exchange(ref _basePointer, 0);
        if (ptr != 0)
        {
            _accessor?.SafeMemoryMappedViewHandle.ReleasePointer();
            _accessor?.Dispose();
            _mmf?.Dispose();
            Interlocked.Add(ref _liveBytes, -ByteLength);
        }
    }
}
