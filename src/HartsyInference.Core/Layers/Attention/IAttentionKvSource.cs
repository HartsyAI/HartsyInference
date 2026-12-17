using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Core.Layers.Attention;

/// <summary>The key/value store an attention call appends to and attends over; a cache implements it, and the layer holds no
/// state of its own.</summary>
public interface IAttentionKvSource
{
    /// <summary>Appends head-major K/V <c>[1, kvHeads, tNew, D]</c> to <paramref name="layer"/>; does not advance any committed length.</summary>
    void AppendKv(IBackend backend, int layer, Tensor k, Tensor v);

    /// <summary>The cache-owned K of <paramref name="layer"/>, <c>[1, kvHeads, &gt;= valid, D]</c>; the caller never disposes it.</summary>
    Tensor KeyBuffer(int layer);

    /// <summary>The cache-owned V of <paramref name="layer"/>, <c>[1, kvHeads, &gt;= valid, D]</c>; the caller never disposes it.</summary>
    Tensor ValueBuffer(int layer);

    /// <summary>Whether appended K/V is stored. A source that answers false (a single read that will never be continued) is skipped by
    /// <see cref="AttentionLayer.AttendOverKvHeadMajor"/>: the layer attends over the call's own keys and values and nothing is copied
    /// into a cache, so a read of n tokens holds no n-row K/V per layer. A layer that reads a donor layer's K/V (no keys of its own)
    /// needs a source that retains them.</summary>
    bool RetainsKv => true;
}
