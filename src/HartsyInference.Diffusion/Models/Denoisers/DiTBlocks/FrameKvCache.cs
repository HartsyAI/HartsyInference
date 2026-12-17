using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Layout;
using HartsyInference.Core.Layers.Attention;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Diffusion.Models.Denoisers.DiTBlocks;

/// <summary>The per-layer self-attention keys and values of an autoregressive video model that denoises one latent frame at a
/// time, kept frame by frame: a slot holds the frame's normalized K and V as its writer gives them, rotated or not (<see cref="RewriteFor"/>
/// stores them rotated). A frame's pass stores its own slot (<see cref="RewriteFor"/>) and attends over slots 0 through the frame, so the same
/// code serves the first frame, a later frame and a re-pass at timestep 0. A model that replaces a finished frame's entries (a
/// refinement network) writes the slot again with <see cref="Set"/>.</summary>
/// <remarks><para>A resident cache keeps each layer's keys and values in one buffer of <c>maxFrames · S</c> rows, allocated on the
/// layer's first write and pinned as an activation so it survives the per-step activation sweep. A write fills the frame's rows in
/// place, and the attention reads the leading rows in place (<see cref="IKvPrefixRewrite"/>), so no step copies the history. The
/// buffers may be narrower than what is written (<c>storage</c>): the attention's backend reads F32 keys and values as F16 anyway,
/// and storing them that way moves the cast from every read to the one write. The last pair written to a layer is then kept as it
/// came, so <see cref="Keys"/> and <see cref="Values"/> give a refinement network the values it gave before.</para>
/// <para>An offloaded cache keeps the same rows in host memory instead, page-locked where the backend allows, and two device buffers of
/// one layer's rows that the layers take in turn: a write fills the device rows and copies the frame's rows to the host, a read uploads
/// only the rows the buffer does not hold yet, and the next layer's rows are uploaded while this layer computes (see the offloaded
/// part of this class).</para></remarks>
public sealed partial class FrameKvCache : IDisposable
{
    private readonly IBackend _backend;
    private readonly LayerRows[]? _rows;
    private DType? _storage;
    private int _tokens = -1;
    private int _width = -1;
    private int _disposed;

    /// <summary>A cache of <paramref name="layers"/> layers with room for <paramref name="maxFrames"/> frame slots each. It stores in
    /// <paramref name="storage"/> (null: the dtype of its first write). With <paramref name="offload"/>, the rows live in host memory and
    /// the device holds two layers' rows at a time; the values are the same, so the output is the same. An offloaded cache page-locks up
    /// to <paramref name="pinnedBudgetBytes"/> of its host memory where the backend can (<see cref="IHostRowTransfer"/>).</summary>
    public FrameKvCache(IBackend backend, int layers, int maxFrames, bool offload = false, DType? storage = null, long pinnedBudgetBytes = 0)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentOutOfRangeException.ThrowIfLessThan(layers, 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(maxFrames, 1);
        ArgumentOutOfRangeException.ThrowIfNegative(pinnedBudgetBytes);
        if (storage is { } s && s != DType.F32 && s != DType.F16 && s != DType.BF16)
            throw new ArgumentException($"A frame cache stores F32, F16 or BF16; got {s}.", nameof(storage));
        _backend = backend;
        MaxFrames = maxFrames;
        Offloaded = offload;
        _storage = storage;
        Layers = layers;
        if (offload)
        {
            _transfer = BackendHostRowTransfer.For(backend);
            _pinnedBudget = pinnedBudgetBytes;
            _host = new HostLayer[layers];
            for (int i = 0; i < layers; i++)
                _host[i] = new HostLayer(maxFrames);
            _staging = [new StagingRows(), new StagingRows()];
        }
        else
        {
            _rows = new LayerRows[layers];
            for (int i = 0; i < layers; i++)
                _rows[i] = new LayerRows(maxFrames);
        }
    }

    /// <summary>True when the rows live in host memory and each layer's read stages them on the device.</summary>
    public bool Offloaded { get; }

    /// <summary>Layers the cache spans.</summary>
    public int Layers { get; }

    /// <summary>Frame slots per layer.</summary>
    public int MaxFrames { get; }

    /// <summary>The dtype the cache stores its keys and values in; null before its first write when none was given.</summary>
    public DType? Storage => _storage;

    /// <summary>Bytes a full cache takes: keys and values of <paramref name="tokensPerFrame"/> × <paramref name="hidden"/> for every
    /// frame of every layer.</summary>
    public static long EstimateBytes(int layers, int frames, int tokensPerFrame, int hidden, DType dtype) =>
        KvSegmentStore.EstimateBytes(layers, (long)frames * tokensPerFrame, hidden, dtype);

    /// <summary>Bytes a cache keeps beside its rows when <paramref name="storage"/> is narrower than the written <paramref name="written"/>:
    /// every layer's last written pair, as written. Zero when the two agree.</summary>
    public static long LastPairBytes(int layers, int tokensPerFrame, int hidden, DType written, DType storage) =>
        written == storage ? 0 : KvSegmentStore.EstimateBytes(layers, tokensPerFrame, hidden, written);

    /// <summary>True when slot <paramref name="frame"/> of <paramref name="layer"/> holds a key and a value.</summary>
    public bool Has(int layer, int frame)
    {
        RequireFrame(frame);
        if ((uint)layer >= (uint)Layers)
            return false;
        return _host is not null ? _host[layer].Written[frame] : _rows![layer].Written[frame];
    }

    /// <summary>The key stored for <paramref name="layer"/> and <paramref name="frame"/>; borrowed until the layer is written again,
    /// never disposed by the caller.</summary>
    public Tensor Keys(int layer, int frame) => _host is not null ? ReadOffloaded(layer, frame).Keys : Read(layer, frame).Keys;

    /// <summary>The value stored for <paramref name="layer"/> and <paramref name="frame"/>; borrowed as <see cref="Keys"/>.</summary>
    public Tensor Values(int layer, int frame) => _host is not null ? ReadOffloaded(layer, frame).Values : Read(layer, frame).Values;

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
        if (_host is not null)
        {
            WriteOffloaded(layer, frame, keys, values);
            return;
        }
        Write(layer, frame, keys, values);
    }

    /// <summary>Joins slots 0 through <paramref name="lastFrame"/> of <paramref name="layer"/> along the token axis into fresh
    /// tensors the caller owns, in the dtype the cache stores. The slots are not changed.</summary>
    /// <exception cref="InvalidOperationException">A slot in the range is empty.</exception>
    public (Tensor Keys, Tensor Values) JoinPrefix(int layer, int lastFrame)
    {
        if (_host is not null)
            return JoinOffloaded(layer, lastFrame);
        LayerRows rows = Rows(layer);
        RequireWritten(layer, rows.Written, lastFrame);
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

    /// <summary>Forgets <paramref name="count"/> frames from slot <paramref name="first"/> on, in every layer: the frames behind them move down to
    /// take their slots, and the slots that leaves free are empty. Only a resident cache slides.</summary>
    public void DropFrames(int first, int count)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(first);
        ArgumentOutOfRangeException.ThrowIfLessThan(count, 1);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(count, MaxFrames - first);
        if (_host is not null)
            throw new NotSupportedException("An offloaded frame cache does not slide.");
        for (int layer = 0; layer < Layers; layer++)
        {
            LayerRows rows = Rows(layer);
            if (rows.Keys is not null)
            {
                MoveFrames(rows.Keys, first + count, first);
                MoveFrames(rows.Values!, first + count, first);
            }
            rows.DropLast(_backend);
            rows.DropRead();
            Array.Copy(rows.Written, first + count, rows.Written, first, MaxFrames - first - count);
            Array.Clear(rows.Written, MaxFrames - count, count);
        }
    }

    // Copies every slot from `from` on down to `to`, through a copy of its own because the two ranges may overlap.
    private void MoveFrames(Tensor buffer, int from, int to)
    {
        if (from == MaxFrames) return;
        using Tensor moved = CopyRows(buffer, (long)from * _tokens, (long)(MaxFrames - from) * _tokens);
        StridedCopies.ScatterAxis(_backend, buffer, moved, axis: 0, (long)to * _tokens);
    }

    /// <summary>The attention rewrite of one block's pass over frame <paramref name="frame"/>: it stores the live keys and values
    /// as the frame's slot and has the attention read slots 0 through the frame in place.</summary>
    public IKvRewrite RewriteFor(int layer, int frame)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(layer);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(layer, Layers);
        ArgumentOutOfRangeException.ThrowIfNegative(frame);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(frame, MaxFrames);
        return new PrefixRewrite(this, layer, frame);
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
            return;
        if (_host is not null)
        {
            DisposeOffloaded();
            return;
        }
        foreach (LayerRows rows in _rows!)
            rows.Release(_backend);
    }

    private void RequireFrame(int frame)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(frame);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(frame, MaxFrames);
    }

    private void RequireLayer(int layer)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        ArgumentOutOfRangeException.ThrowIfNegative(layer);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(layer, Layers);
    }

    private LayerRows Rows(int layer)
    {
        RequireLayer(layer);
        return _rows![layer];
    }

    private static void RequireWritten(int layer, bool[] written, int lastFrame)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(lastFrame);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(lastFrame, written.Length);
        for (int f = 0; f <= lastFrame; f++)
            if (!written[f])
                throw new InvalidOperationException($"Layer {layer} has no keys and values stored in slot {f}.");
    }

    /// <summary>Checks a slot against the cache, records its extents on the first write and resolves the storage dtype.</summary>
    private DType Accept(Tensor keys, Tensor values)
    {
        Validate(keys, values);
        DType storage = _storage ??= keys.DType;
        if (keys.DType != storage && keys.DType != DType.F32)
            throw new ArgumentException($"The cache stores {storage}; a slot arrives in F32 or {storage}, not {keys.DType}.", nameof(keys));
        _tokens = (int)keys.Shape[0];
        _width = (int)keys.Shape[1];
        return storage;
    }

    /// <summary>Writes a slot of a resident cache: the rows of the layer's buffers, cast to the storage dtype, in place. Takes over
    /// both tensors; when the storage is narrower they are kept as the layer's last pair, else disposed.</summary>
    private void Write(int layer, int frame, Tensor keys, Tensor values)
    {
        bool kept = false;
        try
        {
            LayerRows rows = Rows(layer);
            DType storage = Accept(keys, values);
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
        using Tensor narrow = Narrow(slot, buffer.DType);
        StridedCopies.ScatterAxis(_backend, buffer, narrow, axis: 0, at);
    }

    /// <summary>An F32 slot cast to the narrower <paramref name="dtype"/> on the device; the caller owns it.</summary>
    private Tensor Narrow(Tensor slot, DType dtype)
    {
        Tensor narrow = new(slot.Shape, dtype);
        try
        {
            if (dtype == DType.F16)
                _backend.CastToF16(narrow, slot);
            else
                _backend.CastToBf16(narrow, slot);
        }
        catch
        {
            narrow.Dispose();
            throw;
        }
        return narrow;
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
    private KvPrefix Prefix(Tensor keys, Tensor values, int frame)
    {
        int next = frame + 1 < MaxFrames ? checked((frame + 2) * _tokens) : 0;
        return new KvPrefix(keys, values, checked((frame + 1) * _tokens), next);
    }

    /// <summary>A device buffer of <paramref name="rows"/> × <paramref name="width"/> pinned as an activation. The fill covers the whole
    /// buffer, so a device backend binds fresh memory instead of uploading host bytes before the first partial write.</summary>
    private static Tensor NewRowBuffer(IBackend backend, long rows, int width, DType dtype)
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

    private static void FreeRowBuffer(IBackend backend, Tensor buffer)
    {
        backend.UnpinActivation(buffer);
        buffer.Dispose();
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

        /// <summary>Allocates and pins the buffers on the first write.</summary>
        public void Allocate(IBackend backend, long rows, int width, DType dtype)
        {
            if (Keys is not null)
                return;
            Tensor keys = NewRowBuffer(backend, rows, width, dtype);
            Tensor values;
            try
            {
                values = NewRowBuffer(backend, rows, width, dtype);
            }
            catch
            {
                FreeRowBuffer(backend, keys);
                throw;
            }
            (Keys, Values) = (keys, values);
        }

        /// <summary>Keeps the pair as the layer's last, pinned like the buffers; a pair it already holds is kept, not freed.</summary>
        public void KeepLast(IBackend backend, int frame, Tensor keys, Tensor values)
        {
            Tensor? oldKeys = LastKeys, oldValues = LastValues;
            if (!ReferenceEquals(oldKeys, keys)) backend.PinActivation(keys);
            if (!ReferenceEquals(oldValues, values)) backend.PinActivation(values);
            (LastFrame, LastKeys, LastValues) = (frame, keys, values);
            if (oldKeys is not null && !ReferenceEquals(oldKeys, keys) && !ReferenceEquals(oldKeys, values)) FreeRowBuffer(backend, oldKeys);
            if (oldValues is not null && !ReferenceEquals(oldValues, keys) && !ReferenceEquals(oldValues, values)) FreeRowBuffer(backend, oldValues);
        }

        public void DropLast(IBackend backend)
        {
            if (LastKeys is not null) FreeRowBuffer(backend, LastKeys);
            if (LastValues is not null) FreeRowBuffer(backend, LastValues);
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
            if (Keys is not null) FreeRowBuffer(backend, Keys);
            if (Values is not null) FreeRowBuffer(backend, Values);
            (Keys, Values) = (null, null);
            Array.Clear(Written);
        }
    }

    /// <summary>The rewrite of one block's pass: the slot is written and the attention reads the leading rows of the layer's buffers in place.</summary>
    private sealed class PrefixRewrite(FrameKvCache cache, int layer, int frame) : IKvPrefixRewrite
    {
        public KvPrefix Append(IBackend backend, Tensor k, Tensor v)
        {
            using StageProfiler.Scope _ = StageProfiler.Begin(backend, WanStageLabels.FrameWise, WanStageLabels.KvAppend);
            if (cache._host is not null)
                return cache.AppendOffloaded(layer, frame, k, v);
            cache.Set(layer, frame, k, v);
            LayerRows rows = cache.Rows(layer);
            RequireWritten(layer, rows.Written, frame);
            return cache.Prefix(rows.Keys!, rows.Values!, frame);
        }

        /// <summary>For a caller that wants tensors of its own: the stored rows joined into fresh tensors.</summary>
        public (Tensor K, Tensor V) Rewrite(IBackend backend, Tensor k, Tensor v)
        {
            Append(backend, k, v);
            return cache.JoinPrefix(layer, frame);
        }
    }
}
