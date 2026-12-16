using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;

namespace HartsyInference.LLM.Transformer;

/// <summary>A window onto <c>count</c> consecutive layers of another cache, starting at layer <c>offset</c>: layer <c>i</c> of the view is layer <c>offset + i</c> of the cache. A stack that visits
/// the same layers more than once (<see cref="TransformerConfig.LoopCount"/>) gives each visit its own window, so every visit keeps its own keys and values while the layers run unchanged.</summary>
/// <remarks>Borrows <paramref name="inner"/>: nothing here owns, advances, truncates or resets it. The committed length is the cache's, so a visit that does not advance sees the same
/// positions as every other visit of the call; the caller advances the cache once, after the last visit.</remarks>
internal sealed class LayerWindowKvCache : IKvCache
{
    private readonly IKvCache _inner;
    private readonly int _offset;

    internal LayerWindowKvCache(IKvCache inner, int offset, int count)
    {
        ArgumentNullException.ThrowIfNull(inner);
        if (offset < 0 || count < 1 || offset + count > inner.NumLayers)
            throw new ArgumentOutOfRangeException(nameof(offset), offset, $"A window of {count} layers at {offset} does not fit a cache of {inner.NumLayers} layers.");
        _inner = inner;
        _offset = offset;
        NumLayers = count;
    }

    /// <inheritdoc/>
    public int NumLayers { get; }

    /// <inheritdoc/>
    public int CurrentLength => _inner.CurrentLength;

    /// <inheritdoc/>
    public void AppendStep(IBackend backend, int layer, Tensor newK, Tensor newV) => _inner.AppendStep(backend, Map(layer), newK, newV);

    /// <inheritdoc/>
    public Tensor KeyPrefix(int layer) => _inner.KeyPrefix(Map(layer));

    /// <inheritdoc/>
    public Tensor ValuePrefix(int layer) => _inner.ValuePrefix(Map(layer));

    /// <summary>A window never advances the cache it borrows.</summary>
    public void AdvanceLength(int by)
    {
    }

    /// <inheritdoc/>
    public int Capacity => _inner.Capacity;

    /// <inheritdoc/>
    public int MaxRollback => 0;

    /// <inheritdoc/>
    public void Truncate(int newLength) => throw new NotSupportedException("A layer window borrows its cache; truncate the cache.");

    /// <inheritdoc/>
    public void Reset() => throw new NotSupportedException("A layer window borrows its cache; reset the cache.");

    /// <summary>Releases nothing: the cache belongs to the caller.</summary>
    public void Dispose()
    {
    }

    private int Map(int layer)
    {
        if ((uint)layer >= (uint)NumLayers) throw new ArgumentOutOfRangeException(nameof(layer), layer, $"The window holds {NumLayers} layers.");
        return _offset + layer;
    }
}
