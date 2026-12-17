using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Core.Layers.Attention;

/// <summary>A per-layer key/value window of fixed capacity for one-token-per-step streaming attention: step <c>t</c> writes slot
/// <c>t mod capacity</c>, so after the window fills each step overwrites the oldest entry and nothing is ever shifted.</summary>
/// <remarks>
/// <para>The slots are not in time order once the window wraps. That is exact for attention whose keys carry their position
/// already (rotary encoding applied before the write, or no positions at all), because softmax does not depend on key order.
/// Anything that depends on a key's age reads it from <see cref="Distance"/>; <see cref="DistanceWeightedValues"/> does.</para>
/// <para>A window of the current step and <c>p</c> past steps takes capacity <c>p + 1</c>. One step writes every layer, then
/// <see cref="Advance"/> moves all layers on together.</para>
/// </remarks>
public sealed class RingKvCache : IAttentionKvSource, IDisposable
{
    private readonly Tensor[] _keys;
    private readonly Tensor[] _values;
    private readonly bool[] _resident;
    private long _steps;
    private bool _disposed;

    /// <summary>Allocates <paramref name="layers"/> key and value buffers of <c>[1, kvHeads, capacity, headDim]</c>.</summary>
    /// <param name="layers">Layers that each keep their own window.</param>
    /// <param name="kvHeads">Key/value heads per layer.</param>
    /// <param name="capacity">Keys attended per step: the current one and <c>capacity − 1</c> past ones.</param>
    /// <param name="headDim">Elements per head.</param>
    /// <param name="dtype">Storage type, F32 when null: what every backend's append writes.</param>
    public RingKvCache(int layers, int kvHeads, int capacity, int headDim, DType? dtype = null)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(layers);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(kvHeads);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(capacity);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(headDim);
        Capacity = capacity;
        KvHeads = kvHeads;
        HeadDim = headDim;
        _keys = new Tensor[layers];
        _values = new Tensor[layers];
        _resident = new bool[layers];
        TensorShape shape = new(1, kvHeads, capacity, headDim);
        for (int i = 0; i < layers; i++)
        {
            _keys[i] = new Tensor(shape, dtype ?? DType.F32);
            _values[i] = new Tensor(shape, dtype ?? DType.F32);
        }
    }

    /// <summary>Keys attended per step once the window is full.</summary>
    public int Capacity { get; }

    /// <summary>Key/value heads per layer.</summary>
    public int KvHeads { get; }

    /// <summary>Elements per head.</summary>
    public int HeadDim { get; }

    /// <summary>Layers in the cache.</summary>
    public int Layers => _keys.Length;

    /// <summary>Steps completed by <see cref="Advance"/>; the step being written now has this index.</summary>
    public long Steps
    {
        get
        {
            ThrowIfDisposed();
            return _steps;
        }
    }

    /// <summary>The slot the current step writes.</summary>
    public int WriteSlot => (int)(Steps % Capacity);

    /// <summary>Slots attended by the current step, its own key included: <c>min(steps + 1, capacity)</c>. They are always slots
    /// <c>0 … AttendLength − 1</c>, because the window fills from slot 0 before it wraps.</summary>
    public int AttendLength => (int)Math.Min(Steps + 1, Capacity);

    /// <summary>How many steps before the current one slot <paramref name="slot"/> was written: 0 for the current key, up to
    /// <c>capacity − 1</c> for the oldest. Only meaningful below <see cref="AttendLength"/>.</summary>
    public int Distance(int slot)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(slot);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(slot, Capacity);
        return (WriteSlot - slot + Capacity) % Capacity;
    }

    /// <summary>Writes this step's head-major key and value <c>[1, kvHeads, 1, headDim]</c> of <paramref name="layer"/> into
    /// <see cref="WriteSlot"/>, over whatever the slot held.</summary>
    public void AppendKv(IBackend backend, int layer, Tensor k, Tensor v)
    {
        ThrowIfDisposed();
        ArgumentNullException.ThrowIfNull(backend);
        TensorShape expected = new(1, KvHeads, 1, HeadDim);
        if (!k.Shape.Equals(expected) || !v.Shape.Equals(expected))
            throw new ArgumentException($"A ring step writes one {expected} key and value; got {k.Shape} and {v.Shape}.");
        if (!_resident[layer])
        {
            // The first writer places the buffers on its device; slots past AttendLength are never read, so they stay uninitialised.
            backend.ResidentAllocateKv(_keys[layer]);
            backend.ResidentAllocateKv(_values[layer]);
            _resident[layer] = true;
        }
        int slot = WriteSlot;
        backend.KvCacheAppend(_keys[layer], k, slot);
        backend.KvCacheAppend(_values[layer], v, slot);
    }

    /// <summary>The cache-owned keys of <paramref name="layer"/>; the caller never disposes them.</summary>
    public Tensor KeyBuffer(int layer)
    {
        ThrowIfDisposed();
        return _keys[layer];
    }

    /// <summary>The cache-owned values of <paramref name="layer"/>; the caller never disposes them.</summary>
    public Tensor ValueBuffer(int layer)
    {
        ThrowIfDisposed();
        return _values[layer];
    }

    /// <summary>Attends one query <c>[1, heads, 1, headDim]</c> over the window of <paramref name="layer"/>, which must already
    /// hold this step's key. The query is consumed. With <paramref name="weighting"/> each value row is first scaled by its
    /// key's distance weight, which is attention with the weights applied to the probabilities after the softmax and no
    /// renormalisation; the sink logits, when given, join the denominator only.</summary>
    public Tensor Attend(IBackend backend, AttentionLayer attention, int layer, Tensor query, Tensor? sinks = null,
        DistanceWeightedValues? weighting = null)
    {
        ThrowIfDisposed();
        ArgumentNullException.ThrowIfNull(attention);
        if (query.Shape.Rank != 4 || query.Shape[2] != 1)
        {
            query.Dispose();
            throw new ArgumentException($"A ring window attends one query row per step; got {query.Shape}.", nameof(query));
        }
        Tensor values = _values[layer];
        Tensor? weighted = null;
        bool handedOver = false;
        try
        {
            if (weighting is not null)
            {
                weighted = new Tensor(values.Shape, values.DType);
                weighting.Apply(backend, values, WriteSlot, weighted);
                values = weighted;
            }
            AttentionCacheView view = new(AttendLength, QueryOffset: 0, Causal: false, Sinks: sinks);
            handedOver = true;
            return attention.AttendCachedHeadMajor(backend, query, _keys[layer], values, view);
        }
        finally
        {
            weighted?.Dispose();
            if (!handedOver) query.Dispose();
        }
    }

    /// <summary>Ends the step for every layer: the next write goes to the following slot.</summary>
    public void Advance()
    {
        ThrowIfDisposed();
        _steps++;
    }

    /// <summary>Starts over at step 0; the stored rows are left as they are and are never read again before they are written.</summary>
    public void Reset()
    {
        ThrowIfDisposed();
        _steps = 0;
    }

    /// <summary>Frees every layer's buffers.</summary>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        foreach (Tensor t in _keys) t.Dispose();
        foreach (Tensor t in _values) t.Dispose();
    }

    private void ThrowIfDisposed() => ObjectDisposedException.ThrowIf(_disposed, this);
}
