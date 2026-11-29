using System.Runtime.InteropServices;
using System.Threading;
using HartsyInference.Core.Backends.Gpu;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Core.Memory.Host;

/// <summary>Owned host copies of the streamed checkpoint weights, read from their mapping once and kept until released.</summary>
/// <remarks>Not thread-safe: it belongs to the inference thread that owns the backend.</remarks>
public sealed unsafe class StreamedWeightHostCopies : IDisposable
{
    /// <summary>Largest single file read; a bigger weight is read in pieces of this size.</summary>
    internal const long ReadChunkBytes = 64L << 20;

    private readonly Dictionary<Tensor, Entry> _copies = new(ReferenceEqualityComparer.Instance);
    private int _disposed;

    /// <summary>Creates a cache that holds at most <paramref name="capBytes"/> of copies.</summary>
    public StreamedWeightHostCopies(long capBytes)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(capBytes);
        CapBytes = capBytes;
    }

    /// <summary>Finalizer safety net for the native copies.</summary>
    ~StreamedWeightHostCopies() => ReleaseAll();

    /// <summary>The most bytes the copies may hold together.</summary>
    public long CapBytes { get; }

    /// <summary>Bytes of copies currently held.</summary>
    public long BytesHeld { get; private set; }

    /// <summary>Number of tensors with a copy.</summary>
    public int Count => _copies.Count;

    /// <summary>Returns the owned copy of <paramref name="weight"/>, reading it from its mapping on first request.</summary>
    /// <returns>False when the tensor is not a mapped view, or its copy would exceed <see cref="CapBytes"/>.</returns>
    public bool TryGetOrCreate(Tensor weight, out nint host)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        ArgumentNullException.ThrowIfNull(weight);
        if (_copies.TryGetValue(weight, out Entry held))
        {
            host = held.Pointer;
            return true;
        }
        host = 0;
        if (!MappedUploadStaging.IsMappedView(weight))
            return false;
        long bytes = weight.DType.ComputeByteCount(weight.ElementCount);
        if (bytes <= 0 || bytes > CapBytes - BytesHeld)
            return false;

        void* block;
        try
        {
            block = NativeMemory.AlignedAlloc((nuint)bytes, 64);
        }
        catch (OutOfMemoryException)
        {
            return false;
        }
        if (block is null)
            return false;
        try
        {
            Fill(weight, (byte*)block, bytes);
        }
        catch
        {
            NativeMemory.AlignedFree(block);
            throw;
        }
        _copies[weight] = new Entry((nint)block, bytes);
        BytesHeld += bytes;
        host = (nint)block;
        return true;
    }

    /// <summary>Frees every copy. The streaming scope calls it after the upload stream has drained, so no copy is still being read.</summary>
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

    private void ReleaseAll()
    {
        foreach (Entry held in _copies.Values)
            NativeMemory.AlignedFree((void*)held.Pointer);
        _copies.Clear();
        BytesHeld = 0;
    }

    /// <summary>Reads the tensor's bytes from its file when it is registered with one, else copies them from the mapping, in chunks.</summary>
    private static void Fill(Tensor weight, byte* destination, long bytes)
    {
        if (TensorFileExtents.TryGet(weight, out MmapHandle? owner, out long fileOffset))
        {
            for (long offset = 0; offset < bytes;)
            {
                int count = (int)Math.Min(ReadChunkBytes, bytes - offset);
                owner.ReadAt(fileOffset + offset, new Span<byte>(destination + offset, count));
                offset += count;
            }
            return;
        }
        Buffer.MemoryCopy((void*)weight.DataPointer, destination, bytes, bytes);
    }

    private readonly record struct Entry(nint Pointer, long Bytes);
}
