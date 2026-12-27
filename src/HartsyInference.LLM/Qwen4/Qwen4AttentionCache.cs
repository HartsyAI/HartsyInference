using System.Runtime.InteropServices;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Layout;
using HartsyInference.Core.Backends.Rotary;
using HartsyInference.Core.Rope;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer;

namespace HartsyInference.LLM.Qwen4;

/// <summary>
/// One full-attention layer's carried state on its backend: the rotated keys and the values, head-major <c>[1, kv heads, capacity, head dim]</c>
/// F32, appended in place and grown by doubling, the capacity always whole pages of the indexer's group size. While every query still sees every
/// earlier key (the sparse selection keeps all complete groups up to its budget), the layer's hidden rows wait on the device,
/// <c>[capacity, hidden]</c>; the first call that needs a selection makes the indexer live and computes every earlier row's indexer key from
/// them. The selection then runs either on the layer's backend (<see cref="MakeDeviceIndexerLive"/>: raw and pooled indexer keys kept on the
/// device, each call's keys appended there) or on the host (<see cref="MakeIndexerLive"/>, the reference: <see cref="Qwen4IndexerCache"/>).
/// With a reserved context the key, value and waiting buffers are allocated once at their planned size (the context, and at most
/// <see cref="Qwen4Config.PendingRowsBound"/> hidden rows), so the device holds what placement charged and never an old and a new buffer at
/// once; only a sequence past the reserve grows by doubling.
/// </summary>
internal sealed class Qwen4AttentionCache : IDisposable
{
    private const int InitialRows = 64;

    private readonly int _kvHeads, _headDim, _hidden, _compress, _budgetGroups, _reserveRows, _pendingReserveRows, _indexerDim, _rotaryHalf;
    private readonly float _eps;
    private readonly float[] _invFreq;
    private readonly byte[] _axes;
    private Tensor? _k, _v, _pendingHidden, _rawKeys, _pooledKeys;
    private readonly List<int> _pendingPositions = [];   // 3 axis positions per pending row when the rows carried M-RoPE positions
    private readonly List<int> _rowPositions = [];       // the same per keyed row of the device indexer, once any row carried them
    private int _disposed, _pooledGroups, _keyedRows;
    private bool _indexerLive;

    /// <param name="reserveRows">Rows the first allocation holds (the planned context); 0 starts small and doubles.</param>
    internal Qwen4AttentionCache(Qwen4Config cfg, Qwen4IndexerCache indexer, int reserveRows = 0)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(reserveRows);
        _kvHeads = cfg.NumKvHeads;
        _headDim = cfg.HeadDim;
        _hidden = cfg.HiddenSize;
        _compress = cfg.IndexerCompressRatio;
        _budgetGroups = cfg.IndexerBudget / cfg.IndexerCompressRatio;
        _reserveRows = reserveRows == 0 ? 0 : WholePages(reserveRows);
        _pendingReserveRows = Math.Min(reserveRows, Qwen4Config.PendingRowsBound(cfg.IndexerBudget, cfg.IndexerCompressRatio));
        _indexerDim = cfg.IndexerHeadDim;
        _eps = cfg.RmsNormEps;
        _rotaryHalf = cfg.RotaryDim / 2;
        _axes = Qwen4Rope.Axes(cfg.MropeSection, _rotaryHalf);
        _invFreq = new float[_rotaryHalf];
        for (int j = 0; j < _rotaryHalf; j++) _invFreq[j] = (float)(1.0 / Math.Pow(cfg.RopeTheta, 2.0 * j / cfg.RotaryDim));
        Indexer = indexer;
    }

    /// <summary>The host indexer; it holds every row once <see cref="IndexerLive"/> on the host route.</summary>
    internal Qwen4IndexerCache Indexer { get; }

    /// <summary>Key and value rows appended so far.</summary>
    internal int Count { get; private set; }

    /// <summary>Bumped whenever a buffer of this cache moves (it grew): work captured against the old addresses is stale.</summary>
    internal int Generation { get; private set; }

    /// <summary>True when one more row fits the key, value and (while the indexer waits) hidden buffers without moving them.</summary>
    internal bool FitsOneMore => _k is not null && Count + 1 <= _k.Shape[2]
        && (_indexerLive || _pendingHidden is not null && Count + 1 <= _pendingHidden.Shape[2]);

    /// <summary>Bytes the key, value, waiting hidden and device indexer buffers hold now.</summary>
    internal long AllocatedBytes => AllocatedBytesWhere(static _ => true);

    /// <summary>Bytes of the currently held buffers still resident on the target resource. No tensor data is read back.</summary>
    internal long AllocatedBytesWhere(Func<Tensor, bool> resident)
    {
        long Held(Tensor? t) => t is not null && resident(t) ? Bytes(t) : 0;
        return Held(_k) + Held(_v) + Held(_pendingHidden) + Held(_rawKeys) + Held(_pooledKeys);
    }

    /// <summary>True once a call needed the selection: an indexer holds every row and takes each call's rows directly.</summary>
    internal bool IndexerLive => _indexerLive;

    /// <summary>True once the selection runs on the layer's backend (<see cref="MakeDeviceIndexerLive"/>).</summary>
    internal bool DeviceIndexerLive => _indexerLive && _rawKeys is not null;

    /// <summary>The key cache; valid rows are the first <see cref="Count"/>.</summary>
    internal Tensor Keys => _k ?? throw new InvalidOperationException("Nothing was appended yet.");

    /// <summary>The value cache; valid rows are the first <see cref="Count"/>.</summary>
    internal Tensor Values => _v ?? throw new InvalidOperationException("Nothing was appended yet.");

    /// <summary>The device indexer's pooled keys, <c>[capacity groups, indexer head dim]</c>; the first <see cref="PooledGroups"/> rows are valid.</summary>
    internal Tensor PooledKeys => _pooledKeys ?? throw new InvalidOperationException("The device indexer is not live.");

    /// <summary>Complete groups the device indexer has pooled.</summary>
    internal int PooledGroups => _pooledGroups;

    /// <summary>True when a query at absolute position <paramref name="lastPosition"/> (and every earlier one) sees every key at or before it:
    /// the selection keeps all complete groups, so the visibility is the causal one. The indexer must not be live (it is once a call needed it).</summary>
    internal bool AllVisible(int lastPosition) => !_indexerLive && (lastPosition + 1) / _compress <= _budgetGroups;

    /// <summary>Appends <paramref name="k"/> (rotated keys, token-major <c>[1, rows, kv heads, head dim]</c>) and <paramref name="v"/>
    /// (<c>[rows, kv heads · head dim]</c>) at row <see cref="Count"/>; with <paramref name="hidden"/> (<c>[rows, hidden]</c>) the rows also
    /// wait for the indexer, with their M-RoPE <paramref name="positions"/> (axis-major <c>[3 · rows]</c>) when given.</summary>
    internal void Append(IBackend be, Tensor k, Tensor v, int rows, Tensor? hidden, int[]? positions)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        int needed = Count + rows;
        if (_k is null || needed > _k.Shape[2]) Grow(be, needed);
        // Token-major rows scattered head-major into the cache rows Count .. Count + rows - 1.
        StridedView dst = StridedView.Of(_k!.Shape).Slice(2, Count, rows);
        StridedView src = StridedView.Of(new TensorShape(1, rows, _kvHeads, _headDim)).Permute([0, 2, 1, 3]);
        be.CopyStrided(_k, k, new StridedCopySpec(dst, src));
        be.CopyStrided(_v!, v, new StridedCopySpec(dst, src));
        if (hidden is not null)
        {
            if (_indexerLive) throw new InvalidOperationException("The indexer is live: it takes the rows directly.");
            int pending = Count;
            if (_pendingHidden is null || pending + rows > _pendingHidden.Shape[2]) GrowPending(be, pending + rows);
            StridedView hDst = StridedView.Of(_pendingHidden!.Shape).Slice(2, pending, rows);
            be.CopyStrided(_pendingHidden, hidden, StridedCopySpec.Scatter(hDst));
            if (positions is not null) RecordPositions(_pendingPositions, pending, rows, positions);
        }
        Count = needed;
    }

    /// <summary><see cref="Append"/> for one decode row whose slot is the device position buffer's query offset
    /// (<see cref="IBackend.KvCacheAppendDev"/>), so the append is the same work whatever the step: what a captured step needs. The buffers
    /// must already hold the row (<see cref="EnsureRoomForOne"/>). Consumes <paramref name="k"/> (<c>[1, 1, kv heads, head dim]</c>),
    /// <paramref name="v"/> (<c>[1, kv heads · head dim]</c>) and <paramref name="hidden"/> (<c>[1, hidden]</c>, null once the indexer is live);
    /// <paramref name="positions"/> are the row's M-RoPE positions (<c>[3]</c>, a text row after an image), recorded for the indexer as
    /// <see cref="Append"/> records them, or null for its text index.</summary>
    internal void AppendAtDevicePosition(IBackend be, Tensor k, Tensor v, Tensor? hidden, ulong devicePos, int[]? positions = null)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        if (!FitsOneMore) throw new InvalidOperationException("The cache has no room for the row; call EnsureRoomForOne first.");
        // One token-major row is the head-major row: the same bytes under the cache's [1, heads, 1, head dim] layout.
        using (Tensor kh = k.IntoShape(new TensorShape(1, _kvHeads, 1, _headDim))) be.KvCacheAppendDev(_k!, kh, Count, devicePos);
        using (Tensor vh = v.IntoShape(new TensorShape(1, _kvHeads, 1, _headDim))) be.KvCacheAppendDev(_v!, vh, Count, devicePos);
        if (hidden is not null)
        {
            if (_indexerLive) throw new InvalidOperationException("The indexer is live: it takes the rows directly.");
            using Tensor hh = hidden.IntoShape(new TensorShape(1, 1, 1, _hidden));
            be.KvCacheAppendDev(_pendingHidden!, hh, Count, devicePos);
            if (positions is not null) RecordPositions(_pendingPositions, Count, 1, positions);
        }
        Count++;
    }

    /// <summary>Grows the buffers, before a step, so one more row fits without moving them during it.</summary>
    internal void EnsureRoomForOne(IBackend be)
    {
        if (_k is null || Count + 1 > _k.Shape[2]) Grow(be, Count + 1);
        if (!_indexerLive && (_pendingHidden is null || Count + 1 > _pendingHidden.Shape[2])) GrowPending(be, Count + 1);
        // The device indexer's buffers follow the key cache's capacity, so a captured step's pooled-key range stays where it was.
        if (DeviceIndexerLive && _rawKeys!.Shape[0] < _k!.Shape[2])
        {
            EnsureIndexerRoom(be, (int)_k.Shape[2]);
            Generation++;
        }
    }

    /// <summary>True when the device indexer recorded M-RoPE positions for some row (an image went through it): its groups then rotate at
    /// those, which <see cref="AppendIndexerKeyAtDevicePosition"/> does not read.</summary>
    internal bool HasRowPositions => _rowPositions.Count > 0;

    /// <summary><see cref="AppendIndexerKeys"/> for the one decode row <see cref="AppendAtDevicePosition"/> just appended, its row index read
    /// from the device position buffer <paramref name="devicePos"/>: the row's indexer key, then its group pooled (the mean, the key
    /// layernorm, the rotary at the group's first token: the table row <paramref name="groupRope"/> names) into pooled row
    /// <c>groupPos[0]</c>. A group pooled before its last row is overwritten when that row comes; only complete groups are ever selected.
    /// The same device work at every step, for a captured step. The buffers must hold the row (<see cref="EnsureRoomForOne"/>).</summary>
    internal void AppendIndexerKeyAtDevicePosition(IBackend be, Tensor hidden, Qwen4SelectionWeights weights, ulong devicePos, ulong groupPos,
        ulong groupRope, Tensor cosTable, Tensor sinTable)
    {
        if (!DeviceIndexerLive) throw new InvalidOperationException("The device indexer is not live.");
        if (Count - 1 != _keyedRows) throw new InvalidOperationException("Append the row's key and value, then its indexer key, one row at a time.");
        if (_rowPositions.Count > 0) throw new InvalidOperationException("The indexer holds M-RoPE positions; the device-position step does not read them.");
        if (_rawKeys!.Shape[0] < Count) throw new InvalidOperationException("The indexer has no room for the row; call EnsureRoomForOne first.");
        using Tensor key = new(new TensorShape(1, _indexerDim), DType.F32);
        be.Linear(key, hidden, weights.KeyProjection, null);
        using Tensor mean = new(new TensorShape(1, _indexerDim), DType.F32);
        be.IndexerAppendGroupMean(_rawKeys, key, mean, devicePos, _compress);
        using Tensor normed = new(new TensorShape(1, _indexerDim), DType.F32);
        be.RmsNorm(normed, mean, weights.KeyNorm, _eps);
        // The rotation writes the view in place, so the view is what holds the rotated row.
        using Tensor row = normed.IntoShape(new TensorShape(1, 1, 1, _indexerDim));
        be.Rotary(RotaryCall.DecodeStep(row, cosTable, sinTable, 2 * _rotaryHalf, interleaved: false, groupRope));
        be.ScatterRowAtDeviceIndex(_pooledKeys!, row, groupPos, 0);
        CommitReplayedIndexerRow();
    }

    /// <summary>The indexer bookkeeping of a row whose key a replayed step appended and pooled on the device.</summary>
    internal void CommitReplayedIndexerRow()
    {
        _keyedRows = Count;
        _pooledGroups = Count / _compress;
    }

    /// <summary>Records the row a replayed step appended on the device (its host bookkeeping did not run), with its M-RoPE
    /// <paramref name="positions"/> as <see cref="AppendAtDevicePosition"/> records them.</summary>
    internal void CommitReplayedRow(int[]? positions = null)
    {
        if (positions is not null && !_indexerLive) RecordPositions(_pendingPositions, Count, 1, positions);
        Count++;
    }

    /// <summary>Takes back the rows from <paramref name="count"/> on: a step whose device work never ran (a capture that failed), or a
    /// conversation that goes back to an earlier prefix. The buffers keep their contents; the device indexer's keyed rows and pooled groups
    /// are cut back with the count. The indexer must be live in the same way it was at <paramref name="count"/> (the caller checks), and a
    /// host indexer does not take rows back.</summary>
    internal void RollBackTo(int count)
    {
        if (count < 0 || count > Count) throw new ArgumentOutOfRangeException(nameof(count));
        if (_indexerLive && !DeviceIndexerLive && count < Count)
            throw new InvalidOperationException("A cache whose selection runs on the host indexer does not take rows back.");
        // Rows past the count are rewritten by the next append; a group cut short is pooled again when it completes.
        _keyedRows = Math.Min(_keyedRows, count);
        _pooledGroups = Math.Min(_pooledGroups, count / _compress);
        if (_rowPositions.Count > 3 * count) _rowPositions.RemoveRange(3 * count, _rowPositions.Count - 3 * count);
        if (_pendingPositions.Count > 3 * count) _pendingPositions.RemoveRange(3 * count, _pendingPositions.Count - 3 * count);
        Count = count;
    }

    /// <summary>Makes the host indexer live: feeds it every row appended so far (the pending hidden rows, read on the host once), so it
    /// continues as if it had taken each row as it came. Call before appending the call that needs the selection.</summary>
    internal void MakeIndexerLive()
    {
        if (_indexerLive) return;
        _indexerLive = true;
        if (Count == 0) return;
        ReadOnlySpan<float> rows = _pendingHidden!.AsReadOnlySpan<float>();
        // Only the keys: the selections of these rows were the causal ones and are not needed again. Rows past the recorded positions
        // came without any and take the indexer's text position.
        for (int t = 0; t < Count; t++)
        {
            ReadOnlySpan<int> pos = 3 * t < _pendingPositions.Count ? CollectionsMarshal.AsSpan(_pendingPositions).Slice(3 * t, 3) : default;
            Indexer.AppendKeyOnly(rows.Slice(t * _hidden, _hidden), pos);
        }
        _pendingHidden.Dispose();
        _pendingHidden = null;
        _pendingPositions.Clear();
    }

    /// <summary>Makes the indexer live on the layer's backend: the key projection of every waiting hidden row, its pooled groups, and from
    /// then on each call's keys through <see cref="AppendIndexerKeys"/>. Nothing is read on the host. Call before appending the call that
    /// needs the selection.</summary>
    internal void MakeDeviceIndexerLive(IBackend be, Qwen4SelectionWeights weights)
    {
        if (_indexerLive) return;
        _indexerLive = true;
        EnsureIndexerRoom(be, Math.Max(Count, 1));
        if (Count > 0)
        {
            // The waiting buffer holds whole rows past Count too; each output row of the projection reads only its own input row.
            long rows = _pendingHidden!.Shape[2];
            using Tensor hiddenRows = _pendingHidden.IntoShape(new TensorShape(rows, _hidden));
            using Tensor keys = new(new TensorShape(rows, _indexerDim), DType.F32);
            be.Linear(keys, hiddenRows, weights.KeyProjection, null);
            be.CopyStrided(_rawKeys!, keys, new StridedCopySpec(StridedView.Of(_rawKeys!.Shape).Slice(0, 0, Count),
                StridedView.Of(keys.Shape).Slice(0, 0, Count)));
            _rowPositions.AddRange(_pendingPositions);
            _keyedRows = Count;
            PoolGroups(be, weights, Count / _compress);
        }
        _pendingHidden?.Dispose();
        _pendingHidden = null;
        _pendingPositions.Clear();
    }

    /// <summary>The device indexer's keys of the last <paramref name="rows"/> rows appended (<paramref name="hidden"/>, <c>[rows, hidden]</c>),
    /// with their M-RoPE <paramref name="positions"/> when given; every group they complete is pooled.</summary>
    internal void AppendIndexerKeys(IBackend be, Tensor hidden, int rows, int[]? positions, Qwen4SelectionWeights weights)
    {
        if (!DeviceIndexerLive) throw new InvalidOperationException("The device indexer is not live.");
        int first = Count - rows;
        if (first != _keyedRows) throw new InvalidOperationException("Append the rows' keys and values, then their indexer keys, one call at a time.");
        EnsureIndexerRoom(be, Count);
        using (Tensor keys = new(new TensorShape(rows, _indexerDim), DType.F32))
        {
            be.Linear(keys, hidden, weights.KeyProjection, null);
            be.CopyStrided(_rawKeys!, keys, StridedCopySpec.Scatter(StridedView.Of(_rawKeys!.Shape).Slice(0, first, rows)));
        }
        if (positions is not null || _rowPositions.Count > 0) RecordPositions(_rowPositions, first, rows, positions);
        _keyedRows = Count;
        PoolGroups(be, weights, Count / _compress);
    }

    /// <summary>The first <paramref name="rows"/> rows of the key and value caches as compact <c>[1, kv heads, rows, head dim]</c> tensors.</summary>
    internal (Tensor K, Tensor V) Compact(IBackend be, int rows)
    {
        Tensor k = new(new TensorShape(1, _kvHeads, rows, _headDim), DType.F32);
        Tensor v = new(new TensorShape(1, _kvHeads, rows, _headDim), DType.F32);
        StridedCopySpec gather = StridedCopySpec.Gather(StridedView.Of(_k!.Shape).Slice(2, 0, rows));
        be.CopyStrided(k, _k, gather);
        be.CopyStrided(v, _v!, gather);
        return (k, v);
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        _k?.Dispose();
        _v?.Dispose();
        _pendingHidden?.Dispose();
        _rawKeys?.Dispose();
        _pooledKeys?.Dispose();
        _k = _v = _pendingHidden = _rawKeys = _pooledKeys = null;
    }

    /// <summary>Rows rounded up to whole indexer groups, so the key and value buffers are whole pages of the selection's page size.</summary>
    private int WholePages(int rows) => Qwen4Config.AttentionCacheRows(rows, _compress);

    internal bool ExpandedBeyondReserve => Capacity > _reserveRows;

    /// <summary>Grows the key and value buffers to hold <paramref name="rows"/> rows exactly (to whole pages), and the device indexer's keys
    /// to the key buffers' capacity, keeping every row held: a held conversation that outgrows the context its caches were sized for. An
    /// indexer smaller than the key buffers (an earlier growth that failed on it) grows even when the key buffers already fit. All or
    /// nothing: every new buffer is allocated before any row moves, so a failed allocation frees them all and leaves the cache as it was.
    /// The waiting hidden rows are bounded by <see cref="Qwen4Config.PendingRowsBound"/> whatever the context, so they do not move.</summary>
    internal void GrowTo(IBackend be, int rows)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        (int kvRows, bool growKv, bool growIndexer) = GrowthPlan(rows);
        if (!growKv && !growIndexer) return;
        Tensor? k = null, v = null, raw = null, pooled = null;
        try
        {
            if (growKv)
            {
                k = AllocateForGrowth(be, new TensorShape(1, _kvHeads, kvRows, _headDim));
                v = AllocateForGrowth(be, new TensorShape(1, _kvHeads, kvRows, _headDim));
            }
            if (growIndexer)
            {
                raw = AllocateForGrowth(be, new TensorShape(kvRows, _indexerDim));
                pooled = AllocateForGrowth(be, new TensorShape(kvRows / _compress, _indexerDim));
            }
            if (k is not null && v is not null) CopyKeyValues(be, k, v);
            if (raw is not null && pooled is not null) CopyIndexerKeys(be, raw, pooled);
            be.Sync();
        }
        catch
        {
            k?.Dispose();
            v?.Dispose();
            raw?.Dispose();
            pooled?.Dispose();
            throw;
        }
        if (k is not null && v is not null)
        {
            _k!.Dispose();
            _v!.Dispose();
            _k = k;
            _v = v;
        }
        if (raw is not null && pooled is not null)
        {
            _rawKeys!.Dispose();
            _pooledKeys!.Dispose();
            _rawKeys = raw;
            _pooledKeys = pooled;
        }
        Generation++;
    }

    /// <summary>What <see cref="GrowTo"/> does for <paramref name="rows"/>: the key buffers' rows after it, and which buffers it replaces.</summary>
    private (int KvRows, bool GrowKv, bool GrowIndexer) GrowthPlan(int rows)
    {
        if (_k is null) return (0, false, false);
        int target = WholePages(rows), kvRows = Math.Max(target, Capacity);
        return (kvRows, Capacity < target, DeviceIndexerLive && IndexerCapacity < kvRows);
    }

    /// <summary>The bytes <see cref="GrowTo"/> allocates for <paramref name="rows"/> and the bytes of the buffers it then frees (the
    /// difference is what the cache gains, and while its rows move both are held), and, for an indexer not yet live on the device, the
    /// bytes it takes at the grown key capacity when it goes live.</summary>
    internal (long Allocated, long Replaced, long Later) GrowthBytes(int rows)
    {
        (int kvRows, bool growKv, bool growIndexer) = GrowthPlan(rows);
        long allocated = 0, replaced = 0, later = 0;
        long indexer = Tensor.ComputeByteSize(new TensorShape(kvRows, _indexerDim), DType.F32)
            + Tensor.ComputeByteSize(new TensorShape(kvRows / _compress, _indexerDim), DType.F32);
        if (growKv)
        {
            allocated += 2 * Tensor.ComputeByteSize(new TensorShape(1, _kvHeads, kvRows, _headDim), DType.F32);
            replaced += KeyValueBytes;
            if (!DeviceIndexerLive) later = indexer;
        }
        if (growIndexer)
        {
            allocated += indexer;
            replaced += Bytes(_rawKeys) + Bytes(_pooledKeys);
        }
        return (allocated, replaced, later);
    }

    /// <summary>Rows the device indexer's raw keys hold now (0 when it is not live on the device).</summary>
    internal int IndexerCapacity => _rawKeys is null ? 0 : (int)_rawKeys.Shape[0];

    /// <summary>Bytes the key and value buffers hold now.</summary>
    internal long KeyValueBytes => Bytes(_k) + Bytes(_v);

    /// <summary>Rows the key and value buffers hold now (0 before the first append).</summary>
    internal int Capacity => _k is null ? 0 : (int)_k.Shape[2];

    /// <summary>Grows the key and value buffers to hold <paramref name="needed"/> rows: the reserve (64 rows without one) first,
    /// doubling after; <paramref name="exact"/> takes <paramref name="needed"/> itself.</summary>
    private void Grow(IBackend be, int needed, bool exact = false)
    {
        int first = _reserveRows > 0 ? _reserveRows : InitialRows;
        int capacity = WholePages(exact ? needed : Math.Max(needed, _k is null ? first : 2 * (int)_k.Shape[2]));
        Tensor? k = null, v = null;
        try
        {
            k = AllocateForGrowth(be, new TensorShape(1, _kvHeads, capacity, _headDim));
            v = AllocateForGrowth(be, new TensorShape(1, _kvHeads, capacity, _headDim));
            CopyKeyValues(be, k, v);
            if (_k is not null) be.Sync();
        }
        catch
        {
            // The cache keeps its buffers; the new ones are freed, not left registered on the device.
            k?.Dispose();
            v?.Dispose();
            throw;
        }
        _k?.Dispose();
        _v?.Dispose();
        _k = k;
        _v = v;
        Generation++;
    }

    /// <summary>Test hook: the 1-based allocation, counted across this cache's growths, that fails as a device allocation would; 0 never.</summary>
    internal int FailGrowAllocationAtForTest { get; set; }

    /// <summary>Test hook: every buffer a growth allocates is added here, so a test can see it freed after a failure.</summary>
    internal List<Tensor>? GrowAllocationsForTest { get; set; }

    private int _growAllocations;

    /// <summary>A new device-resident F32 buffer for a growth (<see cref="Grow"/>, <see cref="EnsureIndexerRoom"/>), freed if registering it
    /// fails.</summary>
    private Tensor AllocateForGrowth(IBackend be, TensorShape shape)
    {
        Tensor t = new(shape, DType.F32);
        try
        {
            GrowAllocationsForTest?.Add(t);
            if (FailGrowAllocationAtForTest > 0 && ++_growAllocations == FailGrowAllocationAtForTest)
                throw new InvalidOperationException("The device has no memory for the larger attention cache (test).");
            be.ResidentAllocateKv(t);
        }
        catch
        {
            t.Dispose();
            throw;
        }
        return t;
    }

    private static long Bytes(Tensor? t) => t is null ? 0 : Tensor.ComputeByteSize(t.Shape, t.DType);

    /// <summary>Queues the copy of the held key and value buffers into larger <paramref name="k"/> and <paramref name="v"/>: the whole old
    /// buffer moves (rows past Count are never read). The caller syncs before the old buffers are freed.</summary>
    private void CopyKeyValues(IBackend be, Tensor k, Tensor v)
    {
        if (_k is null || _v is null) return;
        be.KvCacheAppend(k, _k, 0);
        be.KvCacheAppend(v, _v, 0);
    }

    /// <summary>Queues the copy of the device indexer's keyed raw rows and pooled groups into larger <paramref name="raw"/> and
    /// <paramref name="pooled"/>. The caller syncs before the old buffers are freed.</summary>
    private void CopyIndexerKeys(IBackend be, Tensor raw, Tensor pooled)
    {
        if (_rawKeys is null || _pooledKeys is null) return;
        if (_keyedRows > 0)
        {
            be.CopyStrided(raw, _rawKeys, new StridedCopySpec(StridedView.Of(raw.Shape).Slice(0, 0, _keyedRows),
                StridedView.Of(_rawKeys.Shape).Slice(0, 0, _keyedRows)));
        }
        if (_pooledGroups > 0)
        {
            be.CopyStrided(pooled, _pooledKeys, new StridedCopySpec(StridedView.Of(pooled.Shape).Slice(0, 0, _pooledGroups),
                StridedView.Of(_pooledKeys.Shape).Slice(0, 0, _pooledGroups)));
        }
    }

    /// <summary>Grows the waiting hidden rows to hold <paramref name="needed"/>: the reserve (64 rows without one) first, doubling after.
    /// They never pass <see cref="Qwen4Config.PendingRowsBound"/>: a call that would is the one that makes the indexer live.</summary>
    private void GrowPending(IBackend be, int needed)
    {
        int first = _pendingReserveRows > 0 ? _pendingReserveRows : InitialRows;
        int rows = Math.Max(needed, _pendingHidden is null ? first : 2 * (int)_pendingHidden.Shape[2]);
        Tensor grown = new(new TensorShape(1, 1, rows, _hidden), DType.F32);
        be.ResidentAllocateKv(grown);
        int pending = Count;
        if (_pendingHidden is not null && pending > 0)
        {
            StridedCopySpec copy = new(StridedView.Of(grown.Shape).Slice(2, 0, pending), StridedView.Of(_pendingHidden.Shape).Slice(2, 0, pending));
            be.CopyStrided(grown, _pendingHidden, copy);
            be.Sync();
        }
        _pendingHidden?.Dispose();
        _pendingHidden = grown;
        Generation++;
    }

    /// <summary>Grows the device indexer's raw keys (<c>[rows, head dim]</c>) and pooled keys (one row per group) to hold
    /// <paramref name="needed"/> rows, at least the key cache's capacity, doubling; <paramref name="exact"/> takes the key cache's capacity
    /// (at least <paramref name="needed"/>) itself, as a growth to a planned context does. The rows already held move with them.</summary>
    private void EnsureIndexerRoom(IBackend be, int needed, bool exact = false)
    {
        if (_rawKeys is not null && needed <= _rawKeys.Shape[0]) return;
        int kCapacity = _k is null ? 0 : (int)_k.Shape[2];
        int capacity = WholePages(exact ? Math.Max(needed, kCapacity)
            : Math.Max(needed, Math.Max(kCapacity, _rawKeys is null ? 0 : 2 * (int)_rawKeys.Shape[0])));
        Tensor? raw = null, pooled = null;
        try
        {
            raw = AllocateForGrowth(be, new TensorShape(capacity, _indexerDim));
            pooled = AllocateForGrowth(be, new TensorShape(capacity / _compress, _indexerDim));
            CopyIndexerKeys(be, raw, pooled);
            if (_rawKeys is not null) be.Sync();
        }
        catch
        {
            raw?.Dispose();
            pooled?.Dispose();
            throw;
        }
        _rawKeys?.Dispose();
        _pooledKeys?.Dispose();
        _rawKeys = raw;
        _pooledKeys = pooled;
    }

    /// <summary>Pools every complete group from <see cref="PooledGroups"/> up to <paramref name="groups"/>: the mean of its raw keys (summed in
    /// order, as the host indexer does), the key layernorm, then the rotary at the group's first token.</summary>
    private void PoolGroups(IBackend be, Qwen4SelectionWeights weights, int groups)
    {
        int g0 = _pooledGroups, ng = groups - g0, G = _compress, Di = _indexerDim;
        if (ng <= 0) return;
        using Tensor sum = new(new TensorShape(ng, Di), DType.F32);
        StridedView all = StridedView.Of(_rawKeys!.Shape);
        StridedView packed = StridedView.Of(sum.Shape);
        be.CopyStrided(sum, _rawKeys, new StridedCopySpec(packed, all.Slice(0, (long)g0 * G, ng, G)));
        for (int o = 1; o < G; o++) be.AccumulateStrided(sum, _rawKeys, new StridedCopySpec(packed, all.Slice(0, (long)g0 * G + o, ng, G)));
        using Tensor mean = new(sum.Shape, DType.F32);
        be.Scale(mean, sum, 1f / G);
        using Tensor normed = new(sum.Shape, DType.F32);
        be.RmsNorm(normed, mean, weights.KeyNorm, _eps);
        (float[] cos, float[] sin) = GroupRope(g0, ng);
        using Tensor rows = normed.IntoShape(new TensorShape(1, ng, Di));
        using (Tensor cosHost = HostMath.Tensor(cos, ng, 2 * _rotaryHalf))
        using (Tensor sinHost = HostMath.Tensor(sin, ng, 2 * _rotaryHalf))
            be.Rotary(RotaryCall.TokenMajor(rows, cosHost, sinHost, RotaryPairing.RotateHalf, RopeTableLayout.RotateHalf, 2 * _rotaryHalf));
        be.CopyStrided(_pooledKeys!, rows, StridedCopySpec.Scatter(StridedView.Of(_pooledKeys!.Shape).Slice(0, g0, ng)));
        _pooledGroups = groups;
    }

    /// <summary>The rotate-half cos and sin rows (<c>[groups, rotary dim]</c>) of groups <paramref name="g0"/>.. at each group's first token:
    /// its recorded M-RoPE positions, or its text index.</summary>
    private (float[] Cos, float[] Sin) GroupRope(int g0, int groups)
    {
        int half = _rotaryHalf, width = 2 * half;
        float[] cos = new float[groups * width], sin = new float[groups * width];
        for (int g = 0; g < groups; g++)
        {
            int token = (g0 + g) * _compress;
            for (int j = 0; j < half; j++)
            {
                int position = 3 * token + 2 < _rowPositions.Count ? _rowPositions[3 * token + _axes[j]] : token;
                float angle = position * _invFreq[j];
                cos[g * width + j] = cos[g * width + j + half] = MathF.Cos(angle);
                sin[g * width + j] = sin[g * width + j + half] = MathF.Sin(angle);
            }
        }
        return (cos, sin);
    }

    /// <summary>Records the axis positions of rows <paramref name="first"/>.. (<paramref name="rows"/> of them, axis-major in
    /// <paramref name="positions"/>, or their text index when null) in <paramref name="list"/>, earlier unrecorded rows at their text index.</summary>
    private static void RecordPositions(List<int> list, int first, int rows, int[]? positions)
    {
        for (int r = list.Count / 3; r < first; r++) list.AddRange([r, r, r]);
        for (int t = 0; t < rows; t++)
        {
            if (positions is null) list.AddRange([first + t, first + t, first + t]);
            else list.AddRange([positions[t], positions[rows + t], positions[2 * rows + t]]);
        }
    }
}
