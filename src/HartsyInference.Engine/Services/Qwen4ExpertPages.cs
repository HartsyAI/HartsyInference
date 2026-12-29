using HartsyInference.Core.Backends.Cpu.Moe;
using HartsyInference.Core.Backends.Experts;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Moe;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Planning.Memory;

namespace HartsyInference.Engine.Services;

/// <summary>Orders an idle mapped Qwen4 page scan without reading, copying or locking any checkpoint data.</summary>
internal static class Qwen4ExpertPages
{
    /// <summary>The previous file-order scan bound, including any deferred pages.</summary>
    internal const long ScanLimit = 8L << 30;

    /// <summary>A priority hint within one working window. No extra host storage or guaranteed residency.</summary>
    internal static long PriorityLimit(long window, MemoryPolicy? loaded, MemoryPolicy? requested) =>
        Math.Min(window, Math.Min(loaded?.ExpertCacheRamBytes ?? long.MaxValue, requested?.ExpertCacheRamBytes ?? long.MaxValue));

    /// <summary>Keep file order when no routed history exists. Never touch pages if the cache is in use.</summary>
    internal static IReadOnlyList<MappedFileRange> Order(IReadOnlyList<MappedFileRange> ranges,
        IReadOnlyList<MoeExpertOffload> offloads, long limit, out long deferredBytes, CancellationToken cancel)
    {
        deferredBytes = 0;
        if (ranges.Count == 0 || offloads is not [{ Host: PackedExpertHostRunner } offload]) return ranges;
        IReadOnlyList<(ExpertKey Key, double Rank)>? ranks = offload.CacheBase.IdleNonresidentRanks();
        if (ranks is null || cancel.IsCancellationRequested) return [];
        if (ranks.Count == 0 || limit < Environment.SystemPageSize) return ranges;

        // Qwen4's resolver only wraps the three borrowed projections. Never populate the device bank here.
        IEnumerable<Tensor> HotWeights()
        {
            long remaining = limit;
            foreach ((ExpertKey key, _) in ranks)
            {
                if (cancel.IsCancellationRequested || remaining == 0) yield break;
                ExpertWeights weights = offload.Resolve(key);
                if (weights.Bytes > remaining) yield break;
                remaining -= weights.Bytes;
                foreach (Tensor tensor in weights.Tensors) yield return tensor;
            }
        }

        IReadOnlyList<MappedFileRange> hot = MappedFilePages.Of(HotWeights());
        if (hot.Count == 0) return ranges;
        return Defer(ranges, hot, limit, ScanLimit, out deferredBytes);
    }

    /// <summary>Partition the original scan into ordinary and last-resort pages, visiting each whole page at most once.</summary>
    internal static IReadOnlyList<MappedFileRange> Defer(IReadOnlyList<MappedFileRange> ranges,
        IReadOnlyList<MappedFileRange> hot, long limit, long scanLimit, out long deferredBytes)
    {
        // Of() merges adjacent tensors in offset order. The hot subset can visit the shards in a different order.
        Dictionary<MmapHandle, Queue<MappedFileRange>> byFile = new(ReferenceEqualityComparer.Instance);
        foreach (MappedFileRange part in hot)
        {
            if (!byFile.TryGetValue(part.Mapping, out Queue<MappedFileRange>? parts))
                byFile[part.Mapping] = parts = new();
            parts.Enqueue(part);
        }

        long page = Environment.SystemPageSize;
        long remaining = scanLimit / page * page;
        long budget = limit / page * page;
        deferredBytes = 0;
        List<MappedFileRange> ordinary = [], last = [];
        foreach (MappedFileRange range in ranges)
        {
            // Inward at the edges of the merged expert region. Outward around a hot projection inside it.
            long first = checked(range.Offset + page - 1) / page * page;
            long end = checked(range.Offset + range.Length) / page * page;
            if (end <= first) continue;
            end = first + Math.Min(end - first, remaining);
            remaining -= end - first;
            if (byFile.TryGetValue(range.Mapping, out Queue<MappedFileRange>? parts))
            {
                while (deferredBytes < budget && parts.TryPeek(out MappedFileRange part) && part.Offset < end)
                {
                    parts.Dequeue();
                    long start = Math.Max(first, part.Offset / page * page);
                    long stop = Math.Min(end, checked(part.Offset + part.Length + page - 1) / page * page);
                    if (stop <= start) continue;
                    if (start > first) ordinary.Add(new(range.Mapping, first, start - first));
                    long length = Math.Min(stop - start, budget - deferredBytes);
                    last.Add(new(range.Mapping, start, length));
                    deferredBytes += length;
                    first = start + length;
                }
            }
            if (first < end) ordinary.Add(new(range.Mapping, first, end - first));
            if (remaining == 0) break;
        }
        ordinary.AddRange(last);
        return ordinary;
    }
}
