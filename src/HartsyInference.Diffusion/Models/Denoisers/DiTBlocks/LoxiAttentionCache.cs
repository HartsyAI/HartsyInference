using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Layout;
using HartsyInference.Core.Backends.Rotary;
using HartsyInference.Core.Layers.Attention;
using HartsyInference.Core.Rope;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Diffusion.Models.Denoisers.DiTBlocks;

/// <summary>One Loxi block's raw, normalized keys and values for a single clip, used on one thread.</summary>
internal sealed class LoxiAttentionCache : IDisposable
{
    private const int Steps = 4;
    private const int History = 4;
    private readonly IBackend _backend;
    private readonly int _tokens;
    private readonly int _heads;
    private readonly int _headDim;
    private readonly KvSegmentStore _store;
    private int _start;
    private int _step;
    private long _revision;
    private bool _disposed;

    /// <summary>Each step keeps R and G0. Each pair of steps shares the later step's last four generated frames.</summary>
    internal LoxiAttentionCache(IBackend backend, int tokensPerFrame, int heads, int headDim)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(tokensPerFrame, 1);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(tokensPerFrame, int.MaxValue / 8);
        ArgumentOutOfRangeException.ThrowIfLessThan(heads, 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(headDim, 2);
        if (headDim % 2 != 0)
            throw new ArgumentException("Loxi rotates adjacent pairs.", nameof(headDim));
        _backend = backend;
        _tokens = tokensPerFrame;
        _heads = heads;
        _headDim = headDim;
        _store = new KvSegmentStore(backend, 1 + Steps / 2, tokenAxis: 0);
    }

    /// <summary>Persistent K/V bytes, excluding the active attention operands.</summary>
    internal long Bytes => _store.Bytes;

    /// <summary>Persistent K/V after complete chunks across all layers. Each step has two anchor
    /// frames. Each pair of steps shares one capped history. Excludes active attention tensors.</summary>
    internal static long RetainedBytes(WanVideoConfig config, int tokensPerFrame, int chunks, DType precision)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(tokensPerFrame, 1);
        ArgumentOutOfRangeException.ThrowIfNegative(chunks);
        if (precision != DType.F32 && precision != DType.F16)
            throw new ArgumentException("Loxi history requires F32 or F16.", nameof(precision));
        int pairs = chunks == 0 ? 0 : Steps * 2 + Steps / 2 * Math.Min(History, chunks);
        return checked(2L * pairs * tokensPerFrame * config.InnerDim * config.NumLayers * precision.SizeInBytes);
    }

    /// <summary>Bind one zero-based step at latent start 0, 2, 3, ... to borrowed full-window key tables.</summary>
    internal Window ForStep(int start, int step, Tensor keyCos, Tensor keySin, CancellationToken cancel = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (start != _start || step != _step)
            throw new InvalidOperationException($"Expected latent start {_start}, step {_step}. Got {start}, {step}.");
        CheckCancellation(cancel);
        int rows = (start == 0 ? 5 : Math.Min(start, 5) + 3) * _tokens;
        TensorShape expected = new(rows, _headDim);
        if (keyCos.Shape != expected || keySin.Shape != expected || keyCos.DType != DType.F32 || keySin.DType != DType.F32)
            throw new ArgumentException($"Expected F32 key tables of shape {expected}.");
        return new Window(this, _revision, keyCos, keySin, cancel);
    }

    /// <summary>Release the current clip, including any partial chunk, and invalidate outstanding rewrites.</summary>
    internal void Reset()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        for (int i = 0; i < _store.Layers; i++)
            _store.Clear(i);
        _start = _step = 0;
        _revision++;
    }

    private void CheckCancellation(CancellationToken cancel)
    {
        if (!cancel.IsCancellationRequested) return;
        Reset();
        cancel.ThrowIfCancellationRequested();
    }

    private (Tensor K, Tensor V) Apply(IBackend backend, Tensor k, Tensor v, long revision, Tensor cos, Tensor sin, CancellationToken cancel)
    {
        Tensor? keys = null;
        Tensor? values = null;
        try
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            cancel.ThrowIfCancellationRequested();
            if (revision != _revision || !ReferenceEquals(backend, _backend))
                throw new InvalidOperationException("Stale Loxi window or different backend.");
            TensorShape live = new((_start == 0 ? 5 : 2) * _tokens, (long)_heads * _headDim);
            if (k.Shape != live || v.Shape != live || k.DType != v.DType || ReferenceEquals(k, v)
                || (k.DType != DType.F32 && k.DType != DType.F16))
                throw new ArgumentException($"Expected distinct, matching F32 or F16 K/V tensors of shape {live}.");

            int bank = 1 + _step / 2;
            if (_start == 0)
            {
                Save(0, k, v, 0, 2);
                keys = k;
                values = v;
            }
            else
            {
                if (k.DType != _store.Keys(0, _step).DType)
                    throw new ArgumentException("K/V precision changed within a clip.");
                keys = Gather(bank, k, true);
                values = Gather(bank, v, false);
            }
            // Only steps 2 and 4 survive the reference's copy back to the preceding step. D is always transient.
            if ((_step & 1) != 0)
            {
                if (_store.Count(bank) == History)
                    _store.RemoveRange(bank, 0, 1);
                Save(bank, k, v, _start == 0 ? 2 : 0, 1);
            }
            backend.Rotary(RotaryCall.Rows(keys, cos, sin, keys.Shape[0], _heads, _headDim,
                RotaryPairing.Interleaved, RopeTableLayout.InterleavedPair));
            cancel.ThrowIfCancellationRequested();
            if (++_step == Steps)
            {
                _step = 0;
                _start = _start == 0 ? 2 : checked(_start + 1);
            }
            _revision++;
            return (keys, values);
        }
        catch
        {
            keys?.Dispose();
            values?.Dispose();
            if (!_disposed && revision == _revision)
                Reset();
            throw;
        }
        finally
        {
            if (!ReferenceEquals(keys, k)) k.Dispose();
            if (!ReferenceEquals(values, v)) v.Dispose();
        }
    }

    private Tensor Gather(int bank, Tensor live, bool keys)
    {
        int history = _store.Count(bank);
        Tensor joined = new(new TensorShape((4 + history) * _tokens, live.Shape[1]), live.DType);
        try
        {
            Tensor anchors = keys ? _store.Keys(0, _step) : _store.Values(0, _step);
            // A full write first avoids uploading an uninitialized host buffer before the partial device writes.
            StridedCopies.FillFrom(_backend, joined, anchors);
            StridedCopies.ScatterAxis(_backend, joined, anchors, 0, 0);
            for (int i = 0; i < history; i++)
            {
                Tensor frame = keys ? _store.Keys(bank, i) : _store.Values(bank, i);
                StridedCopies.ScatterAxis(_backend, joined, frame, 0, (2 + i) * _tokens);
            }
            StridedCopies.ScatterAxis(_backend, joined, live, 0, (2 + history) * _tokens);
            return joined;
        }
        catch
        {
            joined.Dispose();
            throw;
        }
    }

    private void Save(int bank, Tensor k, Tensor v, int first, int count)
    {
        TensorShape shape = new(count * _tokens, k.Shape[1]);
        Tensor keys = new(shape, k.DType);
        Tensor? values = null;
        try
        {
            values = new Tensor(shape, v.DType);
            StridedCopies.SliceAxis(_backend, keys, k, 0, first * _tokens, count * _tokens);
            StridedCopies.SliceAxis(_backend, values, v, 0, first * _tokens, count * _tokens);
        }
        catch
        {
            keys.Dispose();
            values?.Dispose();
            throw;
        }
        _store.Append(bank, keys, values);
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        _disposed = true;
        _store.Dispose();
    }

    /// <summary>Wan rotates Q normally. This one-shot rewrite takes unrotated K and rotates after gathering the window.</summary>
    internal sealed class Window(LoxiAttentionCache cache, long revision, Tensor cos, Tensor sin, CancellationToken cancel) : IWanKeyWindow
    {
        /// <summary>Check the block's query layout before running the projections.</summary>
        public void Validate(int heads, int headDim, int tokens)
        {
            ObjectDisposedException.ThrowIf(cache._disposed, cache);
            if (revision != cache._revision || heads != cache._heads || headDim != cache._headDim
                || tokens != (cache._start == 0 ? 5 : 2) * cache._tokens)
                throw new InvalidOperationException("Loxi window does not match this block or pass.");
            cache.CheckCancellation(cancel);
        }

        /// <inheritdoc/>
        public (Tensor K, Tensor V) Rewrite(IBackend backend, Tensor k, Tensor v) =>
            cache.Apply(backend, k, v, revision, cos, sin, cancel);
    }
}
