using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Layout;
using HartsyInference.Core.Layers.Attention;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Diffusion.Models.Denoisers.DiTBlocks;

/// <summary>The per-layer self-attention keys and values of an autoregressive video model that denoises one latent frame at a
/// time, kept frame by frame: a slot holds the frame's already normalized and rotated K and V as the attention layer produced
/// them. A frame's pass stores its own slot (<see cref="RewriteFor"/>) and attends over slots 0 through the frame, so the same
/// code serves the first frame, a later frame and a re-pass at timestep 0. A model that replaces a finished frame's entries (a
/// refinement network) writes the slot again with <see cref="Set"/>.</summary>
/// <remarks><para>A resident cache keeps each layer's keys and values in one buffer of <c>maxFrames · S</c> rows, allocated on the
/// layer's first write and pinned as an activation so it survives the per-step activation sweep. A write fills the frame's rows in
/// place, and the attention reads the leading rows in place (<see cref="IKvPrefixRewrite"/>), so no step copies the history. The
/// buffers may be narrower than what is written (<c>storage</c>): the attention's backend reads F32 keys and values as F16 anyway,
/// and storing them that way moves the cast from every read to the one write. The last pair written to a layer is then kept as it
/// came, so <see cref="Keys"/> and <see cref="Values"/> give a refinement network the values it gave before.</para>
/// <para>An offloaded cache keeps each slot as its own host segment (<see cref="KvSegmentStore"/>), in the dtype it was written in;
/// a block's read stages the slots back to the device and joins them.</para></remarks>
public sealed class FrameKvCache : IDisposable
{
    private readonly IBackend _backend;
    private readonly KvSegmentStore? _store;
    private readonly LayerRows[]? _rows;
    private DType? _storage;
    private int _tokens = -1;
    private int _width = -1;
    private int _disposed;

    /// <summary>A cache of <paramref name="layers"/> layers with room for <paramref name="maxFrames"/> frame slots each. With
    /// <paramref name="offload"/>, each slot leaves the device as it is written: the device holds only the slots a block's join stages (see
    /// <see cref="KvSegmentStore.Join(int, int, int)"/>), and the values are the same, so the output is the same. A resident cache stores
    /// in <paramref name="storage"/> (null: the dtype of its first write); an offloaded one takes none.</summary>
    public FrameKvCache(IBackend backend, int layers, int maxFrames, bool offload = false, DType? storage = null)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentOutOfRangeException.ThrowIfLessThan(layers, 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(maxFrames, 1);
        if (offload && storage is not null)
            throw new ArgumentException("An offloaded cache keeps each slot in the dtype it is written in.", nameof(storage));
        if (storage is { } s && s != DType.F32 && s != DType.F16 && s != DType.BF16)
            throw new ArgumentException($"A frame cache stores F32, F16 or BF16; got {s}.", nameof(storage));
        _backend = backend;
        MaxFrames = maxFrames;
        Offloaded = offload;
        _storage = storage;
        if (offload)
        {
            _store = new KvSegmentStore(backend, layers, tokenAxis: 0);
        }
        else
        {
            _rows = new LayerRows[layers];
            for (int i = 0; i < layers; i++)
                _rows[i] = new LayerRows(maxFrames);
        }
        Layers = layers;
    }

    /// <summary>True when written slots move to host memory and each join stages them back to the device.</summary>
    public bool Offloaded { get; }

    /// <summary>Layers the cache spans.</summary>
    public int Layers { get; }

    /// <summary>Frame slots per layer.</summary>
    public int MaxFrames { get; }

    /// <summary>The dtype a resident cache stores its keys and values in; null before its first write when none was given, and for an
    /// offloaded cache.</summary>
    public DType? Storage => _storage;

    /// <summary>Bytes a full cache takes: keys and values of <paramref name="tokensPerFrame"/> × <paramref name="hidden"/> for every
    /// frame of every layer.</summary>
    public static long EstimateBytes(int layers, int frames, int tokensPerFrame, int hidden, DType dtype) =>
        KvSegmentStore.EstimateBytes(layers, (long)frames * tokensPerFrame, hidden, dtype);

    /// <summary>Bytes a resident cache keeps beside its buffers when <paramref name="storage"/> is narrower than the written
    /// <paramref name="written"/>: every layer's last written pair, as written. Zero when the two agree.</summary>
    public static long LastPairBytes(int layers, int tokensPerFrame, int hidden, DType written, DType storage) =>
        written == storage ? 0 : KvSegmentStore.EstimateBytes(layers, tokensPerFrame, hidden, written);

    /// <summary>True when slot <paramref name="frame"/> of <paramref name="layer"/> holds a key and a value.</summary>
    public bool Has(int layer, int frame)
    {
        RequireFrame(frame);
        if (_store is not null)
            return _store.Has(layer, frame);
        return (uint)layer < (uint)Layers && _rows![layer].Written[frame];
    }

    /// <summary>The key stored for <paramref name="layer"/> and <paramref name="frame"/>; borrowed until the layer is written again,
    /// never disposed by the caller.</summary>
    public Tensor Keys(int layer, int frame) => _store?.Keys(layer, frame) ?? Read(layer, frame).Keys;

    /// <summary>The value stored for <paramref name="layer"/> and <paramref name="frame"/>; borrowed as <see cref="Keys"/>.</summary>
    public Tensor Values(int layer, int frame) => _store?.Values(layer, frame) ?? Read(layer, frame).Values;

    /// <summary>Writes slot <paramref name="frame"/> of <paramref name="layer"/>, taking ownership of both tensors (also when it
    /// throws) and replacing the entries it held.</summary>
    /// <exception cref="ArgumentException">The two tensors differ in shape or dtype, or are not token-major <c>[S, C]</c>.</exception>
    public void Set(int layer, int frame, Tensor keys, Tensor values)
    {
        ArgumentNullException.ThrowIfNull(keys);
        ArgumentNullException.ThrowIfNull(values);
        if (frame < 0 || frame >= MaxFrames || keys.Shape.Rank != 2)
        {
            TensorShape shape = keys.Shape;
            keys.Dispose();
            values.Dispose();
            RequireFrame(frame);
            throw new ArgumentException($"A slot is token-major [S, C]; got {shape}.");
        }
        if (_store is not null)
        {
            _store.Set(layer, frame, keys, values);
            _store.MoveSlotToHost(layer, frame);
            return;
        }
        Write(layer, frame, keys, values);
    }

    /// <summary>Joins slots 0 through <paramref name="lastFrame"/> of <paramref name="layer"/> along the token axis into fresh
    /// tensors the caller owns, in the dtype the cache stores. The slots are not changed.</summary>
    /// <exception cref="InvalidOperationException">A slot in the range is empty.</exception>
    public (Tensor Keys, Tensor Values) JoinPrefix(int layer, int lastFrame)
    {
        if (_store is not null)
            return _store.Join(layer, 0, lastFrame + 1);
        LayerRows rows = Rows(layer);
        RequireWritten(layer, rows, lastFrame);
        long count = (long)(lastFrame + 1) * _tokens;
        Tensor keys = CopyRows(rows.Keys!, 0, count);
        try
        {
            return (keys, CopyRows(rows.Values!, 0, count));
        }
        catch
        {
            keys.Dispose();
            throw;
        }
    }

    /// <summary>The attention rewrite of one block's pass over frame <paramref name="frame"/>: it stores the live keys and values
    /// as the frame's slot and has the attention read slots 0 through the frame.</summary>
    public IKvRewrite RewriteFor(int layer, int frame)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(layer);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(layer, Layers);
        ArgumentOutOfRangeException.ThrowIfNegative(frame);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(frame, MaxFrames);
        return _store is not null ? new JoinedRewrite(this, layer, frame) : new PrefixRewrite(this, layer, frame);
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
            return;
        _store?.Dispose();
        if (_rows is null)
            return;
        foreach (LayerRows rows in _rows)
            rows.Release(_backend);
    }

    private void RequireFrame(int frame)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(frame);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(frame, MaxFrames);
    }

    private LayerRows Rows(int layer)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        ArgumentOutOfRangeException.ThrowIfNegative(layer);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(layer, Layers);
        return _rows![layer];
    }

    private static void RequireWritten(int layer, LayerRows rows, int lastFrame)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(lastFrame);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(lastFrame, rows.Written.Length);
        for (int f = 0; f <= lastFrame; f++)
            if (!rows.Written[f])
                throw new InvalidOperationException($"Layer {layer} has no keys and values stored in slot {f}.");
    }

    /// <summary>Writes a slot of a resident cache: the rows of the layer's buffers, cast to the storage dtype, in place. Takes over
    /// both tensors; when the storage is narrower they are kept as the layer's last pair, else disposed.</summary>
    private void Write(int layer, int frame, Tensor keys, Tensor values)
    {
        bool kept = false;
        try
        {
            LayerRows rows = Rows(layer);
            Validate(keys, values);
            DType storage = _storage ??= keys.DType;
            if (keys.DType != storage && keys.DType != DType.F32)
                throw new ArgumentException($"The cache stores {storage}; a slot arrives in F32 or {storage}, not {keys.DType}.", nameof(keys));
            _tokens = (int)keys.Shape[0];
            _width = (int)keys.Shape[1];
            rows.Allocate(_backend, (long)MaxFrames * _tokens, _width, storage);
            long at = (long)frame * _tokens;
            WriteRows(rows.Keys!, keys, at);
            WriteRows(rows.Values!, values, at);
            rows.Written[frame] = true;
            rows.DropRead();
            if (keys.DType != storage)
            {
                rows.KeepLast(_backend, frame, keys, values);
                kept = true;
            }
            else
            {
                rows.DropLast(_backend);
            }
        }
        finally
        {
            if (!kept)
            {
                keys.Dispose();
                values.Dispose();
            }
        }
    }

    private void Validate(Tensor keys, Tensor values)
    {
        if (ReferenceEquals(keys, values))
            throw new ArgumentException("Keys and values are the same tensor; each is owned and freed on its own.", nameof(values));
        if (keys.Shape != values.Shape || keys.DType != values.DType)
            throw new ArgumentException($"Keys {keys.Shape} {keys.DType} and values {values.Shape} {values.DType} must match.", nameof(values));
        if (_width >= 0 && (keys.Shape[0] != _tokens || keys.Shape[1] != _width))
            throw new ArgumentException($"The slots are [{_tokens}, {_width}]; this one is {keys.Shape}.", nameof(keys));
    }

    /// <summary>Copies <paramref name="slot"/> into rows <c>[at, at + S)</c> of <paramref name="buffer"/>, cast to the buffer's dtype
    /// first when it differs.</summary>
    private void WriteRows(Tensor buffer, Tensor slot, long at)
    {
        if (slot.DType == buffer.DType)
        {
            StridedCopies.ScatterAxis(_backend, buffer, slot, axis: 0, at);
            return;
        }
        using Tensor narrow = new(slot.Shape, buffer.DType);
        if (buffer.DType == DType.F16)
            _backend.CastToF16(narrow, slot);
        else
            _backend.CastToBf16(narrow, slot);
        StridedCopies.ScatterAxis(_backend, buffer, narrow, axis: 0, at);
    }

    private Tensor CopyRows(Tensor buffer, long first, long count)
    {
        Tensor rows = new(new TensorShape(count, buffer.Shape[1]), buffer.DType);
        try
        {
            StridedCopies.SliceAxis(_backend, rows, buffer, axis: 0, first, count);
        }
        catch
        {
            rows.Dispose();
            throw;
        }
        return rows;
    }

    /// <summary>A slot of a resident cache: the layer's last pair as written when it is this slot's, else a copy of the slot's rows,
    /// one per slot read, all kept until the layer is written again (so reading several slots in turn leaves each one valid).</summary>
    private (Tensor Keys, Tensor Values) Read(int layer, int frame)
    {
        RequireFrame(frame);
        LayerRows rows = Rows(layer);
        if (!rows.Written[frame])
            throw new InvalidOperationException($"Layer {layer} has no keys and values stored in slot {frame}.");
        if (rows.LastFrame == frame)
            return (rows.LastKeys!, rows.LastValues!);
        if (rows.ReadKeys[frame] is null)
        {
            long at = (long)frame * _tokens;
            Tensor keys = CopyRows(rows.Keys!, at, _tokens);
            Tensor values;
            try
            {
                values = CopyRows(rows.Values!, at, _tokens);
            }
            catch
            {
                keys.Dispose();
                throw;
            }
            rows.KeepRead(frame, keys, values);
        }
        return (rows.ReadKeys[frame]!, rows.ReadValues[frame]!);
    }

    /// <summary>The prefix the attention of layer <paramref name="layer"/> reads for frame <paramref name="frame"/>: the buffers and
    /// rows 0 through the frame's last. The next frame's pass reads one frame more, which the attention may have its backend prepare.</summary>
    private KvPrefix Prefix(int layer, int frame)
    {
        LayerRows rows = Rows(layer);
        RequireWritten(layer, rows, frame);
        int next = frame + 1 < MaxFrames ? checked((frame + 2) * _tokens) : 0;
        return new KvPrefix(rows.Keys!, rows.Values!, checked((frame + 1) * _tokens), next);
    }

    /// <summary>One layer's buffers of a resident cache, its written slots, its last pair as written and a slot copy handed to a reader.</summary>
    private sealed class LayerRows(int frames)
    {
        public bool[] Written { get; } = new bool[frames];

        public Tensor? Keys { get; private set; }

        public Tensor? Values { get; private set; }

        public int LastFrame { get; private set; } = -1;

        public Tensor? LastKeys { get; private set; }

        public Tensor? LastValues { get; private set; }

        public Tensor?[] ReadKeys { get; } = new Tensor?[frames];

        public Tensor?[] ReadValues { get; } = new Tensor?[frames];

        /// <summary>Allocates and pins the buffers on the first write. The fill covers the whole buffer, so a device backend binds fresh
        /// memory instead of uploading host bytes before the first partial write.</summary>
        public void Allocate(IBackend backend, long rows, int width, DType dtype)
        {
            if (Keys is not null)
                return;
            Tensor keys = NewBuffer(backend, rows, width, dtype);
            Tensor values;
            try
            {
                values = NewBuffer(backend, rows, width, dtype);
            }
            catch
            {
                Free(backend, keys);
                throw;
            }
            (Keys, Values) = (keys, values);
        }

        private static Tensor NewBuffer(IBackend backend, long rows, int width, DType dtype)
        {
            Tensor buffer = new(new TensorShape(rows, width), dtype);
            try
            {
                using Tensor zero = new(new TensorShape(1), dtype);
                zero.AsSpan<byte>().Clear();
                StridedCopies.FillFrom(backend, buffer, zero);
                backend.PinActivation(buffer);
            }
            catch
            {
                buffer.Dispose();
                throw;
            }
            return buffer;
        }

        /// <summary>Keeps the pair as the layer's last, pinned like the buffers; a pair it already holds is kept, not freed.</summary>
        public void KeepLast(IBackend backend, int frame, Tensor keys, Tensor values)
        {
            Tensor? oldKeys = LastKeys, oldValues = LastValues;
            if (!ReferenceEquals(oldKeys, keys)) backend.PinActivation(keys);
            if (!ReferenceEquals(oldValues, values)) backend.PinActivation(values);
            (LastFrame, LastKeys, LastValues) = (frame, keys, values);
            if (oldKeys is not null && !ReferenceEquals(oldKeys, keys) && !ReferenceEquals(oldKeys, values)) Free(backend, oldKeys);
            if (oldValues is not null && !ReferenceEquals(oldValues, keys) && !ReferenceEquals(oldValues, values)) Free(backend, oldValues);
        }

        public void DropLast(IBackend backend)
        {
            if (LastKeys is not null) Free(backend, LastKeys);
            if (LastValues is not null) Free(backend, LastValues);
            (LastFrame, LastKeys, LastValues) = (-1, null, null);
        }

        public void KeepRead(int frame, Tensor keys, Tensor values) => (ReadKeys[frame], ReadValues[frame]) = (keys, values);

        /// <summary>Frees the copies handed to readers (a write that took one as its slot frees it too; a second dispose does nothing).</summary>
        public void DropRead()
        {
            for (int f = 0; f < ReadKeys.Length; f++)
            {
                ReadKeys[f]?.Dispose();
                ReadValues[f]?.Dispose();
                (ReadKeys[f], ReadValues[f]) = (null, null);
            }
        }

        public void Release(IBackend backend)
        {
            DropLast(backend);
            DropRead();
            if (Keys is not null) Free(backend, Keys);
            if (Values is not null) Free(backend, Values);
            (Keys, Values) = (null, null);
            Array.Clear(Written);
        }

        private static void Free(IBackend backend, Tensor buffer)
        {
            backend.UnpinActivation(buffer);
            buffer.Dispose();
        }
    }

    /// <summary>The resident cache's rewrite: the slot is written in place and the attention reads the leading rows.</summary>
    private sealed class PrefixRewrite(FrameKvCache cache, int layer, int frame) : IKvPrefixRewrite
    {
        public KvPrefix Append(IBackend backend, Tensor k, Tensor v)
        {
            using StageProfiler.Scope _ = StageProfiler.Begin(backend, WanStageLabels.FrameWise, WanStageLabels.KvAppend);
            cache.Set(layer, frame, k, v);
            return cache.Prefix(layer, frame);
        }

        /// <summary>For a caller that wants tensors of its own: the stored rows joined into fresh tensors.</summary>
        public (Tensor K, Tensor V) Rewrite(IBackend backend, Tensor k, Tensor v)
        {
            Append(backend, k, v);
            return cache.JoinPrefix(layer, frame);
        }
    }

    /// <summary>The offloaded cache's rewrite: the slot moves to the host and the attention reads a join of the staged slots.</summary>
    private sealed class JoinedRewrite(FrameKvCache cache, int layer, int frame) : IKvRewrite
    {
        public (Tensor K, Tensor V) Rewrite(IBackend backend, Tensor k, Tensor v)
        {
            using StageProfiler.Scope _ = StageProfiler.Begin(backend, WanStageLabels.FrameWise, WanStageLabels.KvAppend);
            cache.Set(layer, frame, k, v);
            return cache.JoinPrefix(layer, frame);
        }
    }
}
