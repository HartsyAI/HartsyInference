using HartsyInference.Core.Tensors;

namespace HartsyInference.Core.Memory.Host;

/// <summary>Finds the file ranges borrowed tensors view and advises their pages away once nothing on the host reads them.</summary>
public static unsafe class MappedFilePages
{
    /// <summary>The file ranges <paramref name="tensors"/> view, merged per mapping where they touch or overlap; owned tensors and views of
    /// anything but a file mapping are skipped. No tensor's host sync runs, so a device-resident weight is not pulled back.</summary>
    public static IReadOnlyList<MappedFileRange> Of(IEnumerable<Tensor> tensors)
    {
        ArgumentNullException.ThrowIfNull(tensors);
        Dictionary<MmapHandle, List<(long Offset, long Length)>> byMapping = new(ReferenceEqualityComparer.Instance);
        foreach (Tensor tensor in tensors)
        {
            if (tensor.OwnsMemory || MappedTensorReads.FindMapping(tensor) is not { IsDisposed: false } mapping)
                continue;
            // ComputeByteCount assumes the borrowed view is contiguous; every GGUF and safetensors weight view is.
            // A strided view would overstate its extent — the bounds check below keeps that inside the mapping, never outside it.
            long length = tensor.DType.ComputeByteCount(tensor.ElementCount);
            long offset = tensor.BorrowedAddress - (nint)mapping.BasePointer;
            if (length <= 0 || offset < 0 || offset > mapping.ByteLength - length)
                continue;
            if (!byMapping.TryGetValue(mapping, out List<(long, long)>? list))
                byMapping[mapping] = list = [];
            list.Add((offset, length));
        }
        List<MappedFileRange> merged = [];
        foreach ((MmapHandle mapping, List<(long Offset, long Length)> list) in byMapping)
        {
            list.Sort(static (a, b) => a.Offset.CompareTo(b.Offset));
            int first = merged.Count;
            foreach ((long offset, long length) in list)
            {
                // Merged before the inward page rounding, which would otherwise keep every page two adjacent tensors share.
                if (merged.Count > first && merged[^1] is { } last && offset <= last.Offset + last.Length)
                    merged[^1] = last with { Length = Math.Max(last.Offset + last.Length, offset + length) - last.Offset };
                else
                    merged.Add(new MappedFileRange(mapping, offset, length));
            }
        }
        return merged;
    }

    /// <summary>Advises the pages of each range away (<see cref="MmapHandle.DropPages"/>) and returns the bytes advised: 0 off Linux.</summary>
    public static long Drop(IReadOnlyList<MappedFileRange> ranges)
    {
        ArgumentNullException.ThrowIfNull(ranges);
        long dropped = 0;
        foreach (MappedFileRange range in ranges)
            if (!range.Mapping.IsDisposed) dropped += range.Mapping.DropPages(range.Offset, range.Length);
        return dropped;
    }
}
