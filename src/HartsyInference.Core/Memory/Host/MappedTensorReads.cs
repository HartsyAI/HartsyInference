using HartsyInference.Core.Tensors;

namespace HartsyInference.Core.Memory.Host;

/// <summary>Reads the bytes of a borrowed mapped tensor: positional reads when the tensor is registered with its file, else a copy from the mapping.</summary>
public static unsafe class MappedTensorReads
{
    /// <summary>Whether the tensor's bytes lie inside a memory-mapped file, directly or through a chain of borrowed views.</summary>
    public static bool IsMappedView(Tensor tensor) => !tensor.OwnsMemory && FindMapping(tensor) is not null;

    private static long _bytesRead;

    /// <summary>Bytes read from mapped tensors by this process, for tests that check an upload did not touch the file.</summary>
    internal static long BytesRead => Interlocked.Read(ref _bytesRead);

    /// <summary>Copies <paramref name="count"/> bytes of <paramref name="source"/>, starting at byte <paramref name="offset"/>, into <paramref name="destination"/>.</summary>
    public static void Read(Tensor source, long offset, byte* destination, long count)
    {
        Interlocked.Add(ref _bytesRead, count);
        if (TensorFileExtents.TryGet(source, out MmapHandle? owner, out long fileStart))
        {
            owner.ReadAt(fileStart + offset, new Span<byte>(destination, checked((int)count)));
            return;
        }
        byte* src = (byte*)source.DataPointer + offset;
        AdviseWillNeed(source, src, count);
        Buffer.MemoryCopy(src, destination, count, count);
    }

    /// <summary>Whether the tensor was a view of a mapping that has since been released.</summary>
    public static bool IsMappingClosed(Tensor tensor) => FindMapping(tensor) is { IsDisposed: true };

    private static void AdviseWillNeed(Tensor source, byte* src, long count)
    {
        MmapHandle? mapping = FindMapping(source);
        if (mapping is null)
            return;
        long start = (long)(src - mapping.BasePointer);
        if (start < 0 || start > mapping.ByteLength - count)
            return;
        mapping.Advise(start, checked((int)count), MmapAdvice.WillNeed);
    }

    /// <summary>Whether the tensor was a view of an <see cref="MmapHandle"/> (a safetensors mapping) that has since been released.</summary>
    public static bool IsMappingClosed(Tensor tensor) => FindMapping(tensor) is { IsDisposed: true };

    internal static MmapHandle? FindMapping(Tensor tensor)
    {
        object? owner = tensor.KeepAliveOwner;
        // A view roots its parent tensor, which roots the mapping, so follow the chain to the mapping itself.
        for (int depth = 0; depth < 8 && owner is Tensor parent; depth++)
            owner = parent.KeepAliveOwner;
        return owner as MmapHandle;
    }
}
