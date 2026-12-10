using System.Runtime.InteropServices;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Layout;
using HartsyInference.Core.Tensors;

namespace HartsyInference.LLM.Qwen4;

/// <summary>
/// One full-attention layer's carried state on its backend: the rotated keys and the values, head-major <c>[1, kv heads, capacity, head dim]</c>
/// F32, appended in place and grown by doubling. While every query still sees every earlier key (the sparse selection keeps all complete
/// groups up to its budget), the layer's hidden rows wait on the device, <c>[capacity, hidden]</c>; the first call that needs a selection
/// hands them to the host indexer (<see cref="Qwen4IndexerCache"/>), which computes every row from them exactly as it always has, and from
/// then on the indexer is fed each call's rows directly. With a reserved context both buffers are allocated once at their planned size
/// (the context, and at most <see cref="Qwen4Config.PendingRowsBound"/> hidden rows), so the device holds what placement charged and never
/// an old and a new buffer at once; only a sequence past the reserve grows by doubling.
/// </summary>
internal sealed class Qwen4AttentionCache : IDisposable
{
    private const int InitialRows = 64;

    private readonly int _kvHeads, _headDim, _hidden, _compress, _budgetGroups, _reserveRows, _pendingReserveRows;
    private Tensor? _k, _v, _pendingHidden;
    private readonly List<int> _pendingPositions = [];   // 3 axis positions per pending row when the rows carried M-RoPE positions
    private int _disposed;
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
        _reserveRows = reserveRows;
        _pendingReserveRows = Math.Min(reserveRows, Qwen4Config.PendingRowsBound(cfg.IndexerBudget, cfg.IndexerCompressRatio));
        Indexer = indexer;
    }

    /// <summary>The host indexer; it holds every row once <see cref="IndexerLive"/>.</summary>
    internal Qwen4IndexerCache Indexer { get; }

    /// <summary>Key and value rows appended so far.</summary>
    internal int Count { get; private set; }

    /// <summary>Bumped whenever a buffer of this cache moves (it grew): work captured against the old addresses is stale.</summary>
    internal int Generation { get; private set; }

    /// <summary>True when one more row fits the key, value and (while the indexer waits) hidden buffers without moving them.</summary>
    internal bool FitsOneMore => _k is not null && Count + 1 <= _k.Shape[2]
        && (_indexerLive || _pendingHidden is not null && Count + 1 <= _pendingHidden.Shape[2]);

    /// <summary>Bytes the key, value and waiting hidden buffers hold now.</summary>
    internal long AllocatedBytes => Bytes(_k) + Bytes(_v) + Bytes(_pendingHidden);

    /// <summary>True once a call needed the selection: the host indexer holds every row and takes each call's rows directly.</summary>
    internal bool IndexerLive => _indexerLive;

    /// <summary>The key cache; valid rows are the first <see cref="Count"/>.</summary>
    internal Tensor Keys => _k ?? throw new InvalidOperationException("Nothing was appended yet.");

    /// <summary>The value cache; valid rows are the first <see cref="Count"/>.</summary>
    internal Tensor Values => _v ?? throw new InvalidOperationException("Nothing was appended yet.");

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
            if (positions is not null)
            {
                // Earlier rows that came without positions sit at their text position, the one the indexer gives a row without any.
                for (int r = _pendingPositions.Count / 3; r < pending; r++)
                {
                    _pendingPositions.Add(r);
                    _pendingPositions.Add(r);
                    _pendingPositions.Add(r);
                }
                for (int t = 0; t < rows; t++) _pendingPositions.AddRange([positions[t], positions[rows + t], positions[2 * rows + t]]);
            }
        }
        Count = needed;
    }

    /// <summary><see cref="Append"/> for one decode row whose slot is the device position buffer's query offset
    /// (<see cref="IBackend.KvCacheAppendDev"/>), so the append is the same work whatever the step: what a captured step needs. The buffers
    /// must already hold the row (<see cref="EnsureRoomForOne"/>). Consumes <paramref name="k"/> (<c>[1, 1, kv heads, head dim]</c>),
    /// <paramref name="v"/> (<c>[1, kv heads · head dim]</c>) and <paramref name="hidden"/> (<c>[1, hidden]</c>, null once the indexer is live).</summary>
    internal void AppendAtDevicePosition(IBackend be, Tensor k, Tensor v, Tensor? hidden, ulong devicePos)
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
        }
        Count++;
    }

    /// <summary>Grows the buffers, before a step, so one more row fits without moving them during it.</summary>
    internal void EnsureRoomForOne(IBackend be)
    {
        if (_k is null || Count + 1 > _k.Shape[2]) Grow(be, Count + 1);
        if (!_indexerLive && (_pendingHidden is null || Count + 1 > _pendingHidden.Shape[2])) GrowPending(be, Count + 1);
    }

    /// <summary>Records the row a replayed step appended on the device (its host bookkeeping did not run).</summary>
    internal void CommitReplayedRow() => Count++;

    /// <summary>Takes back rows counted by a step whose device work never ran (a capture that failed); the buffers did not change.</summary>
    internal void RollBackTo(int count)
    {
        if (count < 0 || count > Count) throw new ArgumentOutOfRangeException(nameof(count));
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
        _k = _v = _pendingHidden = null;
    }

    /// <summary>Grows the key and value buffers to hold <paramref name="needed"/> rows: the reserve (64 rows without one) first,
    /// doubling after.</summary>
    private void Grow(IBackend be, int needed)
    {
        int first = _reserveRows > 0 ? _reserveRows : InitialRows;
        int capacity = Math.Max(needed, _k is null ? first : 2 * (int)_k.Shape[2]);
        Tensor k = new(new TensorShape(1, _kvHeads, capacity, _headDim), DType.F32);
        Tensor v = new(new TensorShape(1, _kvHeads, capacity, _headDim), DType.F32);
        be.ResidentAllocateKv(k);
        be.ResidentAllocateKv(v);
        if (_k is not null && _v is not null)
        {
            // The whole old buffer moves (rows past Count are never read); the copy must finish before the old buffers are freed.
            be.KvCacheAppend(k, _k, 0);
            be.KvCacheAppend(v, _v, 0);
            be.Sync();
            _k.Dispose();
            _v.Dispose();
        }
        _k = k;
        _v = v;
        Generation++;
    }

    private static long Bytes(Tensor? t) => t is null ? 0 : Tensor.ComputeByteSize(t.Shape, t.DType);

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
}
