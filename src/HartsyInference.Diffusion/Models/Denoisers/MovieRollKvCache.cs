using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Layout;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Diffusion.Models.Denoisers;

/// <summary>MovieRoll's streaming KV cache (<c>KVCacheManager</c> in the reference): one merged K and V per double-stream block, plus the latent
/// frame range of every chunk appended to it. Each layer's K and V are <c>[1, tokens, heads, headDim]</c>, with <c>tokens = frames·H·W</c>.
/// Chunks are appended and never popped, except by <see cref="TrimToSink"/> (HieraKV's sink-recent blocks) and by <see cref="ReplaceLayer"/> and
/// <see cref="SoftClear"/> (KV recompute).
///
/// <para>The cache owns the tensors it stores. Each stored tensor is pinned with <see cref="IBackend.PinActivation"/>, so the per-step activation
/// sweep leaves it on the device, and it is unpinned before it is disposed. Inputs to <see cref="Update"/> and <see cref="ReplaceLayer"/> are
/// copied, so the caller keeps its own. <see cref="Get"/> returns the stored tensors without copying: they stay valid until that layer changes.</para>
///
/// <para>This is not built on <see cref="FrameKvCache"/>. That cache keeps one fixed slot per frame and attends over slots 0 through the current frame.
/// This cache keeps variable-size chunks with their frame ranges as one contiguous token history, and its sink trim drops the middle chunks,
/// which a slot-per-frame layout does not express.</para>
///
/// <para>Each <see cref="Update"/> re-concatenates the whole stored history, as the reference's <c>torch.cat</c> does. That copy grows with the
/// chunk count, which <see cref="ShouldRecompute"/> bounds.</para>
/// </summary>
public sealed class MovieRollKvCache : IDisposable
{
    private readonly IBackend _backend;
    private readonly Dictionary<string, Entry> _layers = new(StringComparer.Ordinal);
    private int _tokensPerFrame;
    private int _height, _width;
    private readonly long _byteBudget;
    private string? _firstLayer;
    private bool _disposed;

    private sealed class Entry
    {
        public Tensor? Keys;
        public Tensor? Values;
        /// <summary>F16 storage only: one narrowed K and one V per cached chunk, aligned with <see cref="Frames"/>; <see cref="Keys"/> and <see cref="Values"/> stay null.</summary>
        public readonly List<Tensor> KeyChunks = [];
        public readonly List<Tensor> ValueChunks = [];
        public readonly List<(int Start, int End)> Frames = [];
    }

    /// <summary>The largest finite F16 value; a stored K or V is clamped to ±this before the cast, so a value past the F16 range saturates instead of becoming
    /// infinity (the F16 KV caches of the text models and FastFrames saturate the same way).</summary>
    public const float F16Max = 65504f;

    private readonly DType _storage;

    /// <summary>The element type the cache stores K and V in: <see cref="DType.F32"/> (the default) or <see cref="DType.F16"/>. F16 halves the cache; the stored
    /// values are the F32 ones rounded to F16 (a 2^-11 relative error), saturated at ±65504. Reads go through <see cref="GetHistory"/>.</summary>
    public DType StorageDType => _storage;

    /// <summary>A cache whose stored tensors live on <paramref name="backend"/>; it is held for the pins and unpins. With this constructor it has no byte budget.</summary>
    public MovieRollKvCache(IBackend backend) : this(backend, long.MaxValue)
    {
    }

    /// <summary>A cache that refuses any write that would hold more than <paramref name="byteBudget"/> bytes of K and V in total. The check runs
    /// before the write, so a refused write leaves the cache as it was.</summary>
    public MovieRollKvCache(IBackend backend, long byteBudget) : this(backend, byteBudget, DType.F32)
    {
    }

    /// <summary>A cache that stores K and V in <paramref name="storage"/> (F32 or F16); the budget counts the stored bytes.</summary>
    public MovieRollKvCache(IBackend backend, long byteBudget, DType storage)
    {
        _backend = backend ?? throw new ArgumentNullException(nameof(backend));
        if (byteBudget <= 0) throw new ArgumentOutOfRangeException(nameof(byteBudget), byteBudget, "The byte budget must be positive.");
        if (storage != DType.F32 && storage != DType.F16)
            throw new ArgumentOutOfRangeException(nameof(storage), storage, "The cache stores F32 or F16.");
        _byteBudget = byteBudget;
        _storage = storage;
    }

    private bool Narrow => _storage == DType.F16;

    /// <summary>K and V bytes held across all layers.</summary>
    public long BytesHeld
    {
        get
        {
            long total = 0;
            foreach (Entry entry in _layers.Values) total += HeldBytes(entry);
            return total;
        }
    }

    /// <summary>The F32 K and V bytes one latent frame adds to a cache of <paramref name="blocks"/> layers at this latent grid and hidden width.
    /// At 480p (1,560 tokens per frame) with 54 blocks and hidden 2,048 this is about 1.4 GB per frame.</summary>
    public static long BytesPerFrame(int blocks, int height, int width, int hidden) =>
        BytesPerFrame(blocks, height, width, hidden, DType.F32);

    /// <summary>The K and V bytes one latent frame adds to a cache of <paramref name="blocks"/> layers stored in <paramref name="storage"/> (F32 or F16).</summary>
    public static long BytesPerFrame(int blocks, int height, int width, int hidden, DType storage) =>
        (long)blocks * height * width * hidden * 2 * (storage == DType.F16 ? sizeof(ushort) : sizeof(float));

    /// <summary>The K and V bytes one latent frame adds to one layer of this cache, in its storage type.</summary>
    public long BytesPerFrameLayer(int height, int width, int hidden) => BytesPerFrame(1, height, width, hidden, _storage);

    /// <summary>Refuses, without changing anything, a write that would hold more than the budget on its own. Call it before a layer is cleared, so a
    /// refusal leaves the cache as it was.</summary>
    public void RequireFits(long bytes)
    {
        if (_byteBudget != long.MaxValue && bytes > _byteBudget)
            throw new InvalidOperationException($"The write would hold {bytes} bytes of K and V; the budget is {_byteBudget}. Nothing was changed.");
    }

    private static long BytesOf(Tensor? tensor) => tensor is null ? 0L : tensor.DType.ComputeByteCount(tensor.ElementCount);

    private static long HeldBytes(Entry entry)
    {
        long total = BytesOf(entry.Keys) + BytesOf(entry.Values);
        foreach (Tensor chunk in entry.KeyChunks) total += BytesOf(chunk);
        foreach (Tensor chunk in entry.ValueChunks) total += BytesOf(chunk);
        return total;
    }

    /// <summary>The bytes <paramref name="source"/> takes once stored: its own for F32 storage, two bytes an element for F16.</summary>
    private long StoredBytes(Tensor source) => Narrow ? source.ElementCount * sizeof(ushort) : BytesOf(source);

    private void RequireBudget(long addBytes, long removeBytes)
    {
        if (_byteBudget == long.MaxValue) return;
        long after = BytesHeld - removeBytes + addBytes;
        if (after > _byteBudget)
            throw new InvalidOperationException($"The cache would hold {after} bytes of K and V; its budget is {_byteBudget}. Nothing was written.");
    }

    /// <summary>Like <see cref="ReplaceLayer"/>, but takes over <paramref name="keys"/> and <paramref name="values"/> instead of copying them. The cache
    /// pins and releases them, so the caller must not dispose them after success. On a refused call nothing is taken over.</summary>
    public void AdoptLayer(string layer, Tensor keys, Tensor values, IReadOnlyList<(int Start, int End)> frames)
    {
        RequireInit();
        ArgumentNullException.ThrowIfNull(frames);
        Entry entry = Layer(layer);
        RequireKeyValuePair(keys, values);
        ValidateFrameRanges(frames, keys, "adopted");
        if (Narrow)
        {
            RequireBudget(StoredBytes(keys) + StoredBytes(values), HeldBytes(entry));
            ReplaceWithNarrowed(entry, keys, values, frames);
            // Taken over, as in the F32 path: the narrowed copies are the cache's, the F32 originals are released here.
            keys.Dispose();
            values.Dispose();
            return;
        }
        RequireBudget(BytesOf(keys) + BytesOf(values), BytesOf(entry.Keys) + BytesOf(entry.Values));

        _backend.PinActivation(keys);
        try
        {
            _backend.PinActivation(values);
        }
        catch
        {
            _backend.UnpinActivation(keys);
            throw;
        }
        Release(entry.Keys);
        Release(entry.Values);
        entry.Keys = keys;
        entry.Values = values;
        entry.Frames.Clear();
        entry.Frames.AddRange(frames);
    }

    /// <summary>Whether <see cref="Init"/> has run (and <see cref="Clear"/> has not).</summary>
    public bool IsInit { get; private set; }

    /// <summary>The latent grid the cache was initialised for: every chunk carries <c>Height × Width</c> tokens per frame.</summary>
    public int Height { get { RequireInit(); return _height; } }

    /// <summary>The latent grid width the cache was initialised for.</summary>
    public int Width { get { RequireInit(); return _width; } }

    /// <summary>The first layer's name: the layer whose chunk count drives <see cref="ShouldRecompute"/>.</summary>
    public string? FirstLayer => _firstLayer;

    /// <summary>Starts the cache for <paramref name="layers"/> with a token grid of <paramref name="height"/>·<paramref name="width"/> per frame.
    /// Everything is validated before the cache changes, so a failed call leaves the previous state in place.</summary>
    public void Init(IEnumerable<string> layers, int height, int width)
    {
        ThrowIfDisposed();
        ArgumentNullException.ThrowIfNull(layers);
        if (height <= 0 || width <= 0)
            throw new ArgumentOutOfRangeException(nameof(height), $"The token grid must be positive; got {height}x{width}.");
        List<string> names = layers.ToList();
        if (names.Count == 0) throw new ArgumentException("A KV cache needs at least one layer.", nameof(layers));
        if (names.Any(string.IsNullOrEmpty)) throw new ArgumentException("Layer names must be non-empty.", nameof(layers));
        if (names.Distinct(StringComparer.Ordinal).Count() != names.Count)
            throw new ArgumentException("Layer names must be unique.", nameof(layers));

        ClearLayers();
        foreach (string name in names) _layers.Add(name, new Entry());
        _firstLayer = names[0];
        _tokensPerFrame = height * width;
        _height = height;
        _width = width;
        IsInit = true;
    }

    /// <summary>Appends one chunk to a layer: <paramref name="keys"/> and <paramref name="values"/> cover latent frames <c>[start, end)</c>, so their
    /// token count must be <c>(end − start)·H·W</c>, and their dtype, batch, head and head-dim extents must match the chunks already stored.
    /// If either copy fails, the layer keeps its previous state.</summary>
    public void Update(string layer, Tensor keys, Tensor values, int start, int end)
    {
        RequireInit();
        Entry entry = Layer(layer);
        RequireKeyValuePair(keys, values);
        if (start < 0 || end <= start)
            throw new ArgumentOutOfRangeException(nameof(end), $"The frame range [{start}, {end}) must be non-empty and start at 0 or later.");
        if (entry.Frames.Count > 0 && start < entry.Frames[entry.Frames.Count - 1].End)
            throw new ArgumentOutOfRangeException(nameof(start), start, $"Chunk [{start}, {end}) starts before the last cached chunk ends at {entry.Frames[entry.Frames.Count - 1].End}; chunks append in frame order.");
        long expectedTokens = (long)(end - start) * _tokensPerFrame;
        if (keys.Shape[1] != expectedTokens)
            throw new ArgumentException($"Chunk [{start}, {end}) carries {keys.Shape[1]} tokens; {expectedTokens} are expected ({end - start} frames of {_tokensPerFrame}).", nameof(keys));
        RequireCompatible(entry, keys, layer);

        if (Narrow)
        {
            // No concatenation: each chunk is its own narrowed tensor, so an update copies the chunk alone and the history is not read.
            RequireBudget(StoredBytes(keys) + StoredBytes(values), 0);
            Tensor narrowKeys = ToStorage(keys);
            Tensor narrowValues;
            try
            {
                narrowValues = ToStorage(values);
            }
            catch
            {
                Release(narrowKeys);
                throw;
            }
            entry.KeyChunks.Add(narrowKeys);
            entry.ValueChunks.Add(narrowValues);
            entry.Frames.Add((start, end));
            return;
        }

        RequireBudget(BytesOf(keys) + BytesOf(values), 0);
        Tensor newKeys = Concat(entry.Keys, keys);
        Tensor newValues;
        try
        {
            newValues = Concat(entry.Values, values);
        }
        catch
        {
            newKeys.Dispose();
            throw;
        }
        Release(entry.Keys);
        Release(entry.Values);
        entry.Keys = newKeys;
        entry.Values = newValues;
        entry.Frames.Add((start, end));
    }

    /// <summary>HieraKV's sink-recent layers: keeps the first <paramref name="sinkChunks"/> chunks of <paramref name="layer"/> and drops the rest, so the
    /// next chunk attends to the sink only. A layer with no more chunks than that is left alone. Keeping zero chunks leaves the layer empty, as
    /// <see cref="SoftClear"/> does.</summary>
    public void TrimToSink(string layer, int sinkChunks)
    {
        RequireInit();
        if (sinkChunks < 0) throw new ArgumentOutOfRangeException(nameof(sinkChunks));
        Entry entry = Layer(layer);
        if (entry.Frames.Count <= sinkChunks) return;
        if (Narrow)
        {
            for (int i = sinkChunks; i < entry.KeyChunks.Count; i++)
            {
                Release(entry.KeyChunks[i]);
                Release(entry.ValueChunks[i]);
            }
            entry.KeyChunks.RemoveRange(sinkChunks, entry.KeyChunks.Count - sinkChunks);
            entry.ValueChunks.RemoveRange(sinkChunks, entry.ValueChunks.Count - sinkChunks);
            entry.Frames.RemoveRange(sinkChunks, entry.Frames.Count - sinkChunks);
            return;
        }
        int keepTokens = 0;
        for (int i = 0; i < sinkChunks; i++) keepTokens += (entry.Frames[i].End - entry.Frames[i].Start) * _tokensPerFrame;
        entry.Frames.RemoveRange(sinkChunks, entry.Frames.Count - sinkChunks);
        if (keepTokens == 0)
        {
            Release(entry.Keys);
            Release(entry.Values);
            entry.Keys = null;
            entry.Values = null;
            return;
        }
        Tensor newKeys = Prefix(entry.Keys!, keepTokens);
        Tensor newValues;
        try
        {
            newValues = Prefix(entry.Values!, keepTokens);
        }
        catch
        {
            newKeys.Dispose();
            throw;
        }
        Release(entry.Keys);
        Release(entry.Values);
        entry.Keys = newKeys;
        entry.Values = newValues;
    }

    /// <summary>Replaces a layer's stored K, V and frame ranges (KV recompute rebuilds them). The arrays are copied. Every range must be non-empty
    /// and start at 0 or later, and the ranges must hold exactly the tokens of the arrays. Nothing is replaced when a check fails.</summary>
    public void ReplaceLayer(string layer, Tensor keys, Tensor values, IReadOnlyList<(int Start, int End)> frames)
    {
        RequireInit();
        ArgumentNullException.ThrowIfNull(frames);
        Entry entry = Layer(layer);
        RequireKeyValuePair(keys, values);
        ValidateFrameRanges(frames, keys, "replaced");

        if (Narrow)
        {
            RequireBudget(StoredBytes(keys) + StoredBytes(values), HeldBytes(entry));
            ReplaceWithNarrowed(entry, keys, values, frames);
            return;
        }
        RequireBudget(BytesOf(keys) + BytesOf(values), BytesOf(entry.Keys) + BytesOf(entry.Values));
        Tensor newKeys = Clone(keys);
        Tensor newValues;
        try
        {
            newValues = Clone(values);
        }
        catch
        {
            newKeys.Dispose();
            throw;
        }
        Release(entry.Keys);
        Release(entry.Values);
        entry.Keys = newKeys;
        entry.Values = newValues;
        entry.Frames.Clear();
        entry.Frames.AddRange(frames);
    }

    /// <summary>The frame ranges of a layer are non-empty and start at 0 or later, and together hold exactly the tokens of <paramref name="keys"/>.</summary>
    private void ValidateFrameRanges(IReadOnlyList<(int Start, int End)> frames, Tensor keys, string role)
    {
        if (frames.Count == 0) throw new ArgumentException($"A {role} layer needs at least one frame range.", nameof(frames));
        long expectedTokens = 0;
        foreach ((int start, int end) in frames)
        {
            if (start < 0 || end <= start)
                throw new ArgumentOutOfRangeException(nameof(frames), $"The frame range [{start}, {end}) must be non-empty and start at 0 or later.");
            expectedTokens += (long)(end - start) * _tokensPerFrame;
        }
        if (keys.Shape[1] != expectedTokens)
            throw new ArgumentException($"The frames carry {expectedTokens} tokens; the arrays hold {keys.Shape[1]}.", nameof(keys));
    }

    /// <summary>The stored K and V of a layer, or null when the layer holds no chunk. Not copied: valid until that layer changes.</summary>
    public (Tensor Keys, Tensor Values)? Get(string layer)
    {
        RequireInit();
        if (Narrow) throw new InvalidOperationException("An F16 cache stores its chunks narrowed and apart; read them with GetHistory.");
        Entry entry = Layer(layer);
        return entry.Keys is null || entry.Values is null ? null : (entry.Keys, entry.Values);
    }

    /// <summary>A layer's stored history as the block reads it: one F32 tensor pair for F32 storage (what <see cref="Get"/> returns), or the F16 chunks in
    /// frame order, which the block widens straight into the joined keys and values. Null when the layer holds no chunk. Not copied: valid until that layer changes.</summary>
    public KvHistory? GetHistory(string layer)
    {
        RequireInit();
        Entry entry = Layer(layer);
        if (Narrow)
        {
            if (entry.KeyChunks.Count == 0) return null;
            return new KvHistory(null, null, entry.KeyChunks, entry.ValueChunks, entry.Frames.Sum(f => (long)(f.End - f.Start) * _tokensPerFrame));
        }
        return entry.Keys is null || entry.Values is null ? null : new KvHistory(entry.Keys, entry.Values, null, null, entry.Keys.Shape[1]);
    }

    /// <summary>The frame ranges of a layer's chunks, in order.</summary>
    public IReadOnlyList<(int Start, int End)> FrameRanges(string layer)
    {
        RequireInit();
        return Layer(layer).Frames.AsReadOnly();
    }

    /// <summary>The latent frame count of each cached chunk of a layer, in order (the cond chunk sizes of the next forward).</summary>
    public IReadOnlyList<int> CachedChunkSizes(string layer)
    {
        RequireInit();
        return Layer(layer).Frames.Select(f => f.End - f.Start).ToArray();
    }

    /// <summary>Whether the first layer holds at least <paramref name="threshold"/> chunks: the KV recompute trigger.</summary>
    public bool ShouldRecompute(int threshold)
    {
        ThrowIfDisposed();
        if (threshold <= 0) throw new ArgumentOutOfRangeException(nameof(threshold), "The recompute threshold must be positive.");
        if (!IsInit || _firstLayer is null) return false;
        return _layers[_firstLayer].Frames.Count >= threshold;
    }

    /// <summary>Drops every layer's stored tensors and frame ranges, keeping the layers and the token grid (KV recompute starts from here).</summary>
    public void SoftClear()
    {
        RequireInit();
        foreach (Entry entry in _layers.Values)
        {
            Release(entry.Keys);
            Release(entry.Values);
            ReleaseChunks(entry);
            entry.Keys = null;
            entry.Values = null;
            entry.Frames.Clear();
        }
    }

    /// <summary>Ends the cache: unpins and disposes every stored tensor and forgets the layers, so <see cref="Init"/> can run again.</summary>
    public void Clear()
    {
        ThrowIfDisposed();
        ClearLayers();
        IsInit = false;
        _firstLayer = null;
        _tokensPerFrame = 0;
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed) return;
        ClearLayers();
        IsInit = false;
        _firstLayer = null;
        _disposed = true;
    }

    private void ClearLayers()
    {
        foreach (Entry entry in _layers.Values)
        {
            Release(entry.Keys);
            Release(entry.Values);
            ReleaseChunks(entry);
        }
        _layers.Clear();
    }

    private Entry Layer(string layer)
    {
        if (!_layers.TryGetValue(layer, out Entry? entry))
            throw new KeyNotFoundException($"The KV cache has no layer '{layer}'.");
        return entry;
    }

    private void RequireInit()
    {
        ThrowIfDisposed();
        if (!IsInit) throw new InvalidOperationException("The KV cache is not initialized; call Init first.");
    }

    private void ThrowIfDisposed()
    {
        if (_disposed) throw new ObjectDisposedException(nameof(MovieRollKvCache));
    }

    /// <summary>Checks rank, batch, dtype and shape of one K/V pair (the values must match the keys exactly).</summary>
    private static void RequireKeyValuePair(Tensor keys, Tensor values)
    {
        if (keys.Shape.Rank != 4 || keys.Shape[0] != 1)
            throw new ArgumentException($"KV arrays are [1, tokens, heads, headDim]; got {keys.Shape}.", nameof(keys));
        if (keys.Shape != values.Shape)
            throw new ArgumentException($"Keys {keys.Shape} and values {values.Shape} must match.", nameof(values));
        if (keys.DType != values.DType)
            throw new ArgumentException($"Keys are {keys.DType} and values are {values.DType}; they must match.", nameof(values));
    }

    /// <summary>A new chunk must match the stored chunks' dtype, batch, heads and head dimension.</summary>
    private void RequireCompatible(Entry entry, Tensor keys, string layer)
    {
        if (Narrow && keys.DType != DType.F32)
            throw new ArgumentException($"An F16 cache narrows F32 keys and values; got {keys.DType}.", nameof(keys));
        Tensor? stored = entry.Keys ?? (entry.KeyChunks.Count > 0 ? entry.KeyChunks[0] : null);
        if (stored is null) return;
        DType expected = Narrow ? DType.F32 : stored.DType;
        if (expected != keys.DType || stored.Shape[0] != keys.Shape[0]
            || stored.Shape[2] != keys.Shape[2] || stored.Shape[3] != keys.Shape[3])
            throw new ArgumentException($"KV mismatch for {layer}: stored {stored.Shape} {stored.DType}, new {keys.Shape} {keys.DType}.", nameof(keys));
    }

    /// <summary>Unpins and disposes a stored tensor; null is ignored.</summary>
    private void Release(Tensor? stored)
    {
        if (stored is null) return;
        _backend.UnpinActivation(stored);
        stored.Dispose();
    }

    private void ReleaseChunks(Entry entry)
    {
        foreach (Tensor chunk in entry.KeyChunks) Release(chunk);
        foreach (Tensor chunk in entry.ValueChunks) Release(chunk);
        entry.KeyChunks.Clear();
        entry.ValueChunks.Clear();
    }

    /// <summary>A pinned F16 copy of the F32 <paramref name="source"/>, owned by the cache. The values are clamped to ±<see cref="F16Max"/> first, on the
    /// device, so one past the F16 range saturates instead of becoming infinity; nothing is read back.</summary>
    private Tensor ToStorage(Tensor source)
    {
        using Tensor clamped = new(source.Shape, DType.F32);
        _backend.Clamp(clamped, source, -F16Max, F16Max);
        Tensor narrow = new(source.Shape, DType.F16);
        try
        {
            _backend.CastToF16(narrow, clamped);
            _backend.PinActivation(narrow);
        }
        catch
        {
            narrow.Dispose();
            throw;
        }
        return narrow;
    }

    /// <summary>Replaces a layer's chunks with F16 copies of <paramref name="keys"/> and <paramref name="values"/>, split at the frame ranges (one chunk
    /// each). The old chunks are released only once every new one exists, so a failure leaves the layer as it was.</summary>
    private void ReplaceWithNarrowed(Entry entry, Tensor keys, Tensor values, IReadOnlyList<(int Start, int End)> frames)
    {
        List<Tensor> narrowKeys = [], narrowValues = [];
        try
        {
            long offset = 0;
            foreach ((int start, int end) in frames)
            {
                long tokens = (long)(end - start) * _tokensPerFrame;
                narrowKeys.Add(NarrowSlice(keys, offset, tokens));
                narrowValues.Add(NarrowSlice(values, offset, tokens));
                offset += tokens;
            }
        }
        catch
        {
            foreach (Tensor chunk in narrowKeys) Release(chunk);
            foreach (Tensor chunk in narrowValues) Release(chunk);
            throw;
        }
        Release(entry.Keys);
        Release(entry.Values);
        entry.Keys = null;
        entry.Values = null;
        ReleaseChunks(entry);
        entry.KeyChunks.AddRange(narrowKeys);
        entry.ValueChunks.AddRange(narrowValues);
        entry.Frames.Clear();
        entry.Frames.AddRange(frames);
    }

    private Tensor NarrowSlice(Tensor source, long offset, long tokens)
    {
        if (offset == 0 && tokens == source.Shape[1]) return ToStorage(source);
        using Tensor slice = new(new TensorShape([1L, tokens, source.Shape[2], source.Shape[3]]), DType.F32);
        StridedCopies.SliceAxis(_backend, slice, source, 1, offset, tokens);
        return ToStorage(slice);
    }

    /// <summary>A pinned copy of <paramref name="source"/>, owned by the cache.</summary>
    private Tensor Clone(Tensor source)
    {
        Tensor copy = new(source.Shape, source.DType);
        StridedCopies.SliceAxis(_backend, copy, source, 1, 0, source.Shape[1]);
        _backend.PinActivation(copy);
        return copy;
    }

    /// <summary>The first <paramref name="tokens"/> tokens of <paramref name="source"/> as a new pinned tensor. <paramref name="source"/> is not released:
    /// the caller releases it once the replacement is in place.</summary>
    private Tensor Prefix(Tensor source, int tokens)
    {
        Tensor output = new(new TensorShape([1L, tokens, source.Shape[2], source.Shape[3]]), source.DType);
        StridedCopies.SliceAxis(_backend, output, source, 1, 0, tokens);
        _backend.PinActivation(output);
        return output;
    }

    /// <summary>A new pinned tensor holding <paramref name="stored"/> followed by <paramref name="chunk"/>, or a copy of <paramref name="chunk"/>
    /// when nothing is stored. Neither input is released: the caller swaps the layer once both halves succeed.</summary>
    private Tensor Concat(Tensor? stored, Tensor chunk)
    {
        if (stored is null) return Clone(chunk);
        int tokens = (int)(stored.Shape[1] + chunk.Shape[1]);
        Tensor output = new(new TensorShape([1L, tokens, chunk.Shape[2], chunk.Shape[3]]), chunk.DType);
        _backend.Concat(output, new[] { stored, chunk }, dim: 1);
        _backend.PinActivation(output);
        return output;
    }
}

/// <summary>A layer's cached history as <see cref="MovieRollKvCache.GetHistory"/> hands it to a block: whole F32 <paramref name="Keys"/> and
/// <paramref name="Values"/>, or the F16 <paramref name="KeyChunks"/> and <paramref name="ValueChunks"/> in frame order (each <c>[1, tokens, heads, headDim]</c>).
/// <paramref name="Tokens"/> is the history's token count.</summary>
public readonly record struct KvHistory(Tensor? Keys, Tensor? Values, IReadOnlyList<Tensor>? KeyChunks, IReadOnlyList<Tensor>? ValueChunks, long Tokens);
