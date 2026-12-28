using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;

namespace HartsyInference.LLM.Transformer;

/// <summary>Fixed-capacity device KV cache: each layer holds a single pre-allocated buffer that new K/V are written into <b>in place</b>, so appends here are O(tNew) and VRAM is bounded by maxSeq up front — unlike the <see cref="KvCache"/>, which grows via <c>Concat</c>, reallocating + copying the whole prefix every token (O(n²) total).</summary>
/// <remarks>
/// <para>This is the single-sequence step toward block-paged KV + continuous batching: it removes the O(n²) growth and fixes the footprint. Multi-sequence block paging builds on this.</para>
/// <para>The full cap is allocated up front on purpose. Growing the buffer in chunks instead was built and measured on 2026-08-17: it cost ~4 GB of peak VRAM and ~20% of the decode stage, because the device mempool runs at a keep-everything release threshold and so retains every intermediate buffer size. Use <see cref="PagedKvCache"/> if a bounded footprint is needed — uniform page sizes are what that pool rewards.</para>
/// </remarks>
public sealed class FixedKvCache : IKvCache, IDisposable
{
    private readonly Tensor?[] _k;
    private readonly Tensor?[] _v;
    private readonly int[] _headDimPerLayer;
    private readonly int[] _capacity;
    private readonly DType _dtype;
    private int _currentLength;
    /// <summary>Per-layer device residency: each layer's K/V allocate on the backend that first APPENDS to that layer,
    /// which puts every layer's KV on its stage's device under multi-device layer-split placement with no placement API
    /// at all, and stops shared-KV-slot layers (Gemma-4) from ever going device-resident since nothing appends to them.
    /// Null until then; <see cref="CopyWithCapacity"/> copies each layer on the backend recorded here.</summary>
    private readonly IBackend?[] _layerBackend;
    private int _disposed;

    public int NumLayers => _k.Length;
    public int BatchSize { get; }
    public int NumKvHeads { get; }
    public int HeadDim { get; }
    /// <summary>The logical cap an append may never cross; with grow-on-demand it is NOT what is allocated.</summary>
    public int MaxSequenceLength { get; }

    public int CurrentLength { get { ThrowIfDisposed(); return _currentLength; } }

    /// <inheritdoc cref="ISequenceState.Capacity"/>
    public int Capacity => MaxSequenceLength;

    /// <summary>The element type the K/V buffers are stored in.</summary>
    public DType StorageDType => _dtype;

    /// <summary>Every committed token can be rolled back: <see cref="Truncate"/> only moves the cursor.</summary>
    public int MaxRollback => CurrentLength;

    /// <summary>Tokens layer <paramref name="layer"/> currently has room for; equals <see cref="MaxSequenceLength"/> unless the cache grows on demand.</summary>
    public int LayerCapacity(int layer) { ThrowIfDisposed(); return _capacity[layer]; }

    /// <summary>Allocates per-layer fixed buffers sized for <paramref name="maxSequenceLength"/> tokens, all layers sharing one <paramref name="headDim"/> (every architecture except Gemma-4).</summary>
    public FixedKvCache(int numLayers, int batch, int numKvHeads, int headDim, int maxSequenceLength,
        DType? kvDtype = null)
        : this(numLayers, batch, numKvHeads, UniformHeadDims(numLayers, headDim), maxSequenceLength, kvDtype) { }

    /// <summary>Allocates per-layer fixed buffers with a PER-LAYER head dimension (Gemma-4: local/SWA layers are narrower than global layers); <paramref name="headDimPerLayer"/> must have <paramref name="numLayers"/> entries — a layer that shares another layer's KV cache slot (see <see cref="TransformerConfig.HasOwnKv"/>) still gets an entry here sized to its OWN head dim, even though nothing ever appends to it.</summary>
    /// <param name="kvDtype">Storage dtype for the K/V buffers; default F32. F16 halves the cache's VRAM footprint (K/V straight out of the projection stay F32 — <see cref="IBackend.KvCacheAppend"/> converts on write, <see cref="IBackend.FlashAttention"/> upconverts back to F32 on read, so only storage is narrower). Opt-in: the CUDA kernels support it (v1: monolithic FlashAttention only, split-K/graph-decode fall back automatically), but isn't the default until it's soaked.</param>
    public FixedKvCache(int numLayers, int batch, int numKvHeads, int[] headDimPerLayer, int maxSequenceLength,
        DType? kvDtype = null)
    {
        DType dtype = kvDtype ?? DType.F32;
        if (numLayers <= 0) throw new ArgumentOutOfRangeException(nameof(numLayers));
        if (batch != 1) throw new NotSupportedException("FixedKvCache supports batch=1.");
        if (numKvHeads <= 0) throw new ArgumentOutOfRangeException(nameof(numKvHeads));
        if (headDimPerLayer.Length != numLayers) throw new ArgumentException($"headDimPerLayer has {headDimPerLayer.Length} entries, expected {numLayers}.", nameof(headDimPerLayer));
        if (maxSequenceLength <= 0) throw new ArgumentOutOfRangeException(nameof(maxSequenceLength));
        if (dtype != DType.F32 && dtype != DType.F16)
            throw new ArgumentOutOfRangeException(nameof(kvDtype), $"FixedKvCache supports F32 or F16 storage; got {dtype}.");

        BatchSize = batch;
        NumKvHeads = numKvHeads;
        HeadDim = headDimPerLayer[0];   // best-effort single-value summary; per-layer callers use KeyPrefix/ValuePrefix shapes directly
        MaxSequenceLength = maxSequenceLength;
        _dtype = dtype;
        _headDimPerLayer = headDimPerLayer;
        _capacity = new int[numLayers];
        _k = new Tensor?[numLayers];
        _v = new Tensor?[numLayers];
        _layerBackend = new IBackend?[numLayers];
        try
        {
            for (int i = 0; i < numLayers; i++)
            {
                int hd = headDimPerLayer[i];
                if (hd <= 0) throw new ArgumentOutOfRangeException(nameof(headDimPerLayer), $"layer {i} head dim must be positive.");
                _capacity[i] = maxSequenceLength;
                TensorShape shape = new(1, numKvHeads, maxSequenceLength, hd);
                _k[i] = new Tensor(shape, dtype);
                _v[i] = new Tensor(shape, dtype);
            }
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    private static int[] UniformHeadDims(int numLayers, int headDim)
    {
        int[] a = new int[numLayers];
        Array.Fill(a, headDim);
        return a;
    }

    public void AppendStep(IBackend backend, int layer, Tensor newK, Tensor newV)
    {
        ThrowIfDisposed();
        if (_k[layer] is null) throw new InvalidOperationException($"FixedKvCache layer {layer} was released.");
        int tNew = (int)newK.Shape[2];
        if (_currentLength + tNew > MaxSequenceLength)
            throw new InvalidOperationException($"FixedKvCache overflow: current={_currentLength}, adding={tNew}, max={MaxSequenceLength}.");
        // First append TO THIS LAYER: place its K/V buffers directly on the appending backend's device (no
        // per-buffer H2D of the zeroed host allocation). Per-layer rather than all-at-once so a layer-split
        // placement lands each layer's KV on its own stage's device, and never-appended layers (shared KV slots)
        // never go resident. Backends without a device treat this as a no-op and fall back to lazy upload. The
        // tail beyond the valid length is never read, so the buffers are left uninitialized.
        if (_layerBackend[layer] is null)
        {
            _layerBackend[layer] = backend;
            backend.ResidentAllocateKv(_k[layer]!);
            backend.ResidentAllocateKv(_v[layer]!);
        }
        backend.KvCacheAppend(_k[layer]!, newK, _currentLength);
        backend.KvCacheAppend(_v[layer]!, newV, _currentLength);
    }


    /// <summary>The layer's K buffer <c>[1, num_kv_heads, capacity, head_dim]</c>; valid keys are the first <see cref="CurrentLength"/> (+ the just-appended step). FlashAttention is told the valid length.</summary>
    public Tensor KeyPrefix(int layer) { ThrowIfDisposed(); return Buffer(_k, layer); }

    public Tensor ValuePrefix(int layer) { ThrowIfDisposed(); return Buffer(_v, layer); }

    private static Tensor Buffer(Tensor?[] buffers, int layer) => buffers[layer]
        ?? throw new InvalidOperationException($"FixedKvCache layer {layer} has no buffer yet — grow-on-demand allocates it on the first AppendStep.");

    /// <summary>Disposes layer <paramref name="layer"/>'s buffers now. The layer cannot be read or appended to afterwards, and a copy of the cache skips it.
    /// The other layers and <see cref="CurrentLength"/> are untouched, and <see cref="Dispose"/> still frees whatever is left.</summary>
    public void ReleaseLayer(int layer)
    {
        ThrowIfDisposed();
        _k[layer]?.Dispose();
        _v[layer]?.Dispose();
        _k[layer] = null;
        _v[layer] = null;
        _layerBackend[layer] = null;
    }

    public void AdvanceLength(int by)
    {
        ThrowIfDisposed();
        if (by < 0) throw new ArgumentOutOfRangeException(nameof(by));
        _currentLength += by;
    }

    /// <summary>Rolls back to <paramref name="newLength"/> (speculative-decode rejection); no physical erasure needed since every read already scopes itself to <see cref="CurrentLength"/> via the caller-supplied valid-length, so a subsequent <see cref="AppendStep"/> simply overwrites whatever was beyond it.</summary>
    public void Truncate(int newLength)
    {
        ThrowIfDisposed();
        if (newLength < 0 || newLength > _currentLength) throw new ArgumentOutOfRangeException(nameof(newLength));
        _currentLength = newLength;
    }

    public void Reset() { ThrowIfDisposed(); _currentLength = 0; }

    /// <summary>A new cache with room for <paramref name="capacity"/> tokens holding a device copy of this cache's
    /// committed tokens, each layer copied on the backend it lives on; this cache is left unchanged and still owned
    /// by the caller.</summary>
    /// <remarks>Only the committed rows move — a cache sized for a long reply but holding a short one copies the
    /// short one. Layers nothing has appended to (shared-KV slots) stay unallocated, as in the source.</remarks>
    public FixedKvCache CopyWithCapacity(int capacity)
    {
        ThrowIfDisposed();
        if (capacity < _currentLength)
            throw new ArgumentOutOfRangeException(nameof(capacity), capacity, $"Must hold {_currentLength} tokens.");
        FixedKvCache copy = new(NumLayers, BatchSize, NumKvHeads, _headDimPerLayer, capacity, _dtype);
        try
        {
            for (int layer = 0; layer < NumLayers; layer++)
            {
                if (_currentLength == 0 || _layerBackend[layer] is not { } backend)
                {
                    continue;
                }
                copy._layerBackend[layer] = backend;
                backend.ScatterSeqHeadMajor(copy._k[layer]!, _k[layer]!, 0, _currentLength);
                backend.ScatterSeqHeadMajor(copy._v[layer]!, _v[layer]!, 0, _currentLength);
            }
            copy._currentLength = _currentLength;
            return copy;
        }
        catch
        {
            copy.Dispose();
            throw;
        }
    }

    /// <summary>Replaces this cache's contents with <paramref name="source"/>'s committed tokens, in place (beam-search
    /// reordering), each layer copied on the backend the source layer lives on. Both caches must share a shape.</summary>
    public void CopyFrom(FixedKvCache source)
    {
        ThrowIfDisposed();
        ArgumentNullException.ThrowIfNull(source);
        source.ThrowIfDisposed();
        if (ReferenceEquals(source, this)) return;
        if (source.NumLayers != NumLayers || source.MaxSequenceLength != MaxSequenceLength || source._dtype != _dtype)
            throw new ArgumentException("The source cache has a different shape.", nameof(source));
        for (int layer = 0; layer < NumLayers; layer++)
        {
            if (source._currentLength == 0 || source._layerBackend[layer] is not { } backend) continue;
            _layerBackend[layer] = backend;
            backend.ScatterSeqHeadMajor(_k[layer]!, source._k[layer]!, 0, source._currentLength);
            backend.ScatterSeqHeadMajor(_v[layer]!, source._v[layer]!, 0, source._currentLength);
        }
        _currentLength = source._currentLength;
    }

    private void ThrowIfDisposed()
    {
        if (_disposed != 0) throw new ObjectDisposedException(nameof(FixedKvCache));
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        foreach (Tensor? t in _k) t?.Dispose();
        foreach (Tensor? t in _v) t?.Dispose();
    }
}
