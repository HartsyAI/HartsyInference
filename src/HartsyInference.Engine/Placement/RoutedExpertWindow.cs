using HartsyInference.Core.Moe;
using HartsyInference.LLM.Transformer;

namespace HartsyInference.Engine.Placement;

/// <summary>All projections within a GGUF layer have equally sized slices across its experts.
/// A grouped call can upload every distinct miss together while the resident cache remains pinned.</summary>
internal readonly record struct RoutedExpertWindow(long TotalBytes, long LargestExpertLayer, long Count, long TopK)
{
    /// <summary>Uncompressed shapes used by CUDA's grouped fallback, independent of packed weight size.</summary>
    internal long LargestStackElements { get; init; }
    internal long Hidden { get; init; }

    /// <summary>Three 16-bit cuBLAS projection workspaces, permuted input and F32 output per routed pair.
    /// The ordinary FFN prefill estimate already covers the gate, up and activation rows.</summary>
    internal long GroupedWorkspace(int tokens)
    {
        if (tokens <= MoeFeedForward.IndexedMaxTokens || LargestStackElements == 0 || Count <= 0 || TopK <= 0) return 0;
        checked
        {
            long projection = (LargestStackElements - 1) / Count + 1;
            long pairs = tokens * TopK;
            return 3 * projection * sizeof(ushort) + pairs * (Hidden * (sizeof(float) + sizeof(ushort)) + sizeof(int));
        }
    }

    /// <summary>At most one layer's distinct routed experts are read in one pass. Every token can pick a different set.</summary>
    internal long RoutedBytes(int tokens)
    {
        if (LargestExpertLayer == 0 || tokens <= 0) return 0;
        if (Count <= 0 || TopK <= 0 || TopK >= Count) return LargestExpertLayer;
        long distinct = Math.Min(Count, checked(TopK * tokens));
        return Math.Min(LargestExpertLayer, checked(BytesPerExpert * distinct));
    }

    /// <summary>Grouped prefill uploads distinct misses together outside the resident cache. Small CPU misses run in place.</summary>
    internal long UploadBytes(int tokens, bool cpuExperts, long cacheBytes = 0)
    {
        if (tokens <= 0 || cpuExperts && tokens < MoeExpertOffload.DefaultStreamRowThreshold) return 0;
        // Before the grouped path is eligible the loop projects one missed expert at a time.
        long window = tokens <= MoeFeedForward.IndexedMaxTokens ? BytesPerExpert : RoutedBytes(tokens);
        return Math.Min(Math.Max(0, TotalBytes - cacheBytes), window);
    }

    private long BytesPerExpert => Count > 0 && LargestExpertLayer > 0 ? (LargestExpertLayer - 1) / Count + 1 : LargestExpertLayer;
}

/// <summary>Only the part of a miss that exceeds a phase's slack increases the peak.
/// The resident cache can be full at either phase, but its experts do not need a temporary upload.</summary>
internal readonly record struct ExpertUploads(long Prefill, long PrefillSlack = 0, long Decode = 0, long DecodeSlack = 0)
{
    internal long Peak(long missing) => Math.Max(0,
        Math.Max(Math.Min(Prefill, missing) - PrefillSlack, Math.Min(Decode, missing) - DecodeSlack));

    /// <summary>Largest cache that fits both phases. If an entire layer can fit in a phase's
    /// remaining room even after filling the cache, that phase does not constrain its size.</summary>
    internal long CacheRoom(long room, long experts)
    {
        long available = room;
        if (room < experts - PrefillSlack) available = Math.Min(available, room - (Prefill - PrefillSlack));
        if (room < experts - DecodeSlack) available = Math.Min(available, room - (Decode - DecodeSlack));
        return available;
    }
}
