using System.Runtime.InteropServices;
using System.Threading;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Core.Memory.Host;

/// <summary>Owned host copies of file-mapped weights, read from their mapping once and kept until released: the block-streamed denoiser's
/// weights for one denoise, and text-encoder weights for as long as their mapping lives.</summary>
/// <remarks>Not thread-safe: it belongs to the inference thread that owns the backend. Pinned copies are DMA sources, so free them only after
/// the uploads that read them have drained.</remarks>
public sealed unsafe class StreamedWeightHostCopies : IDisposable
{
    /// <summary>Largest single file read; a bigger weight is read in pieces of this size.</summary>
    internal const long ReadChunkBytes = 64L << 20;

    private readonly Dictionary<Tensor, Entry> _copies = new(ReferenceEqualityComparer.Instance);
    private readonly Func<long, nint>? _pinnedAllocate;
    private readonly Action<nint>? _pinnedFree;
    private int _disposed;

    /// <summary>Creates a cache that holds at most <paramref name="capBytes"/> of copies. With <paramref name="pinnedAllocate"/> (returns 0 when it
    /// cannot allocate) copies are page-locked and fall back to native memory per copy; <paramref name="pinnedFree"/> releases them.</summary>
    public StreamedWeightHostCopies(long capBytes, Func<long, nint>? pinnedAllocate = null, Action<nint>? pinnedFree = null)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(capBytes);
        if ((pinnedAllocate is null) != (pinnedFree is null))
            throw new ArgumentException("Give both pinned delegates or neither.", nameof(pinnedFree));
        CapBytes = capBytes;
        _pinnedAllocate = pinnedAllocate;
        _pinnedFree = pinnedFree;
    }

    /// <summary>Finalizer safety net for the native copies.</summary>
    ~StreamedWeightHostCopies() => ReleaseAll();

    /// <summary>The most bytes the copies may hold together.</summary>
    public long CapBytes { get; }

    /// <summary>Bytes of copies currently held.</summary>
    public long BytesHeld { get; private set; }

    /// <summary>Number of tensors with a copy.</summary>
    public int Count => _copies.Count;

    /// <summary>Whether <paramref name="weight"/> already has a copy.</summary>
    public bool Holds(Tensor weight) => _copies.ContainsKey(weight);

    /// <summary>Returns the owned copy of <paramref name="weight"/>, reading it from its mapping on first request.</summary>
    /// <param name="pinned">True when the copy is page-locked, so a device copy may read it directly.</param>
    /// <returns>False when the tensor is not a mapped view, or its copy would exceed <see cref="CapBytes"/>.</returns>
    public bool TryGetOrCreate(Tensor weight, out nint host, out bool pinned)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        ArgumentNullException.ThrowIfNull(weight);
        if (_copies.TryGetValue(weight, out Entry held))
        {
            host = held.Pointer;
            pinned = held.Pinned;
            return true;
        }
        host = 0;
        pinned = false;
        if (!MappedTensorReads.IsMappedView(weight))
            return false;
        long bytes = weight.DType.ComputeByteCount(weight.ElementCount);
        if (bytes <= 0 || bytes > CapBytes - BytesHeld)
            return false;

        nint block = _pinnedAllocate is null ? 0 : _pinnedAllocate(bytes);
        bool isPinned = block != 0;
        if (!isPinned && !TryAllocateNative(bytes, out block))
            return false;
        try
        {
            Fill(weight, (byte*)block, bytes);
        }
        catch
        {
            Free(block, isPinned);
            throw;
        }
        _copies[weight] = new Entry(block, isPinned);
        BytesHeld += bytes;
        host = block;
        pinned = isPinned;
        return true;
    }

    /// <summary>Frees the copies of weights whose file mapping has been released (their model was unloaded); returns the bytes freed.
    /// Call only once the uploads that read them have drained.</summary>
    public long ReleaseUnmapped()
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        long freed = 0;
        foreach ((Tensor weight, Entry held) in _copies.ToArray())
        {
            if (!MappedTensorReads.IsMappingClosed(weight))
                continue;
            long bytes = weight.DType.ComputeByteCount(weight.ElementCount);
            Free(held.Pointer, held.Pinned);
            _copies.Remove(weight);
            BytesHeld -= bytes;
            freed += bytes;
        }
        return freed;
    }

    /// <summary>Frees every copy. Call only once the uploads that read them have drained.</summary>
    public void Clear()
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        ReleaseAll();
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        ReleaseAll();
        GC.SuppressFinalize(this);
    }

    private static bool TryAllocateNative(long bytes, out nint block)
    {
        try
        {
            block = (nint)NativeMemory.AlignedAlloc((nuint)bytes, 64);
        }
        catch (OutOfMemoryException)
        {
            block = 0;
            return false;
        }
        return block != 0;
    }

    private void Free(nint block, bool pinned)
    {
        if (pinned)
            _pinnedFree!(block);
        else
            NativeMemory.AlignedFree((void*)block);
    }

    private void ReleaseAll()
    {
        foreach (Entry held in _copies.Values)
            Free(held.Pointer, held.Pinned);
        _copies.Clear();
        BytesHeld = 0;
    }

    /// <summary>Reads the whole tensor into <paramref name="destination"/> in chunks, through <see cref="MappedTensorReads"/>.</summary>
    private static void Fill(Tensor weight, byte* destination, long bytes)
    {
        for (long offset = 0; offset < bytes;)
        {
            long count = Math.Min(ReadChunkBytes, bytes - offset);
            MappedTensorReads.Read(weight, offset, destination + offset, count);
            offset += count;
        }
    }

    private readonly record struct Entry(nint Pointer, bool Pinned);
}
