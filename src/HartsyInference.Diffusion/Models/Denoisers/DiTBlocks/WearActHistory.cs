using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Layout;
using HartsyInference.Core.Backends.Rotary;
using HartsyInference.Core.Layers.Attention;
using HartsyInference.Core.Rope;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Schedulers;

namespace HartsyInference.Diffusion.Models.Denoisers.DiTBlocks;

/// <summary>One WearAct layer. Keep unrotated garment keys, the first clean block and the last four
/// latent frames. Every denoise pass reads the same history with window-relative positions.</summary>
internal sealed class WearActHistory : IDisposable
{
    private readonly IBackend _backend;
    private readonly KvSegmentStore _store;
    private readonly int _height, _width, _tokens, _heads, _references, _frames;
    private readonly WanRope _rope;
    private int _next;
    private long _revision;
    private bool _disposed;

    internal WearActHistory(IBackend backend, WanRope rope, int height, int width, int heads, int references, int frames)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(height, 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(width, 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(heads, 1);
        _ = new WearActBlock(frames, references, 0);
        _height = height;
        _width = width;
        _tokens = checked(height * width);
        _heads = heads;
        _references = references;
        _frames = frames;
        _backend = backend;
        _rope = rope;
        _store = new KvSegmentStore(backend, 1, tokenAxis: 0);
    }

    internal long Bytes => _store.Bytes;

    /// <summary>Prime once, with all references in one self-attention call.</summary>
    internal Window Prime(CancellationToken cancel = default) => Open(0, _references, true, false, cancel);

    /// <summary>Append the clean, time-zero result. Like priming, this attends only to the input.</summary>
    internal Window Commit(int index, CancellationToken cancel = default) => ForBlock(index, true, false, cancel);

    internal Window Denoise(int index, bool source, CancellationToken cancel = default) => ForBlock(index, false, source, cancel);

    private Window ForBlock(int index, bool write, bool source, CancellationToken cancel)
    {
        WearActBlock block = new(_frames, _references, index);
        return Open(block.CacheStart, block.LatentFrames, write, source, cancel);
    }

    private Window Open(int start, int frames, bool write, bool source, CancellationToken cancel)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        CheckCancellation(cancel);
        if (start != _next)
            throw new InvalidOperationException($"Expected latent frame {_next}, got {start}.");
        int prefix = write ? 0 : checked((int)(_store.Tokens(0) / _tokens));
        int[] positions = new int[prefix + frames * (source ? 2 : 1)];
        for (int i = 0; i < positions.Length; i++)
            positions[i] = i < prefix ? i : prefix + (i - prefix) % frames;
        return new Window(this, positions, prefix, write, _revision, cancel);
    }

    internal void Reset()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        _store.Clear(0);
        _next = 0;
        _revision++;
    }

    private void CheckCancellation(CancellationToken cancel)
    {
        if (!cancel.IsCancellationRequested) return;
        Reset();
        cancel.ThrowIfCancellationRequested();
    }

    /// <summary>A one-use view. Dispose after the Wan block returns. The history owns all committed projections.</summary>
    internal sealed class Window : IWanKeyWindow, IDisposable
    {
        private readonly WearActHistory _owner;
        private readonly long _revision;
        private readonly bool _write;
        private readonly CancellationToken _cancel;
        private readonly int _rows;
        private readonly Tensor _keyCos, _keySin;
        private bool _disposed;

        internal Tensor Cos { get; }
        internal Tensor Sin { get; }

        internal Window(WearActHistory owner, int[] positions, int prefix, bool write, long revision, CancellationToken cancel)
        {
            _owner = owner;
            _revision = revision;
            _write = write;
            _cancel = cancel;
            _rows = checked((positions.Length - prefix) * owner._tokens);
            (_keyCos, _keySin) = owner._rope.BuildCosSin(positions, owner._height, owner._width);
            try
            {
                (Cos, Sin) = prefix == 0 ? (_keyCos, _keySin)
                    : owner._rope.BuildCosSin(positions.AsSpan(prefix), owner._height, owner._width);
            }
            catch
            {
                _keyCos.Dispose();
                _keySin.Dispose();
                throw;
            }
        }

        public void Validate(int heads, int headDim, int tokens)
        {
            ObjectDisposedException.ThrowIf(_disposed || _owner._disposed, this);
            if (_revision != _owner._revision || heads != _owner._heads || headDim != _owner._rope.HeadDim || tokens != _rows)
                throw new InvalidOperationException("Stale or incompatible WearAct attention window.");
            _owner.CheckCancellation(_cancel);
        }

        public (Tensor K, Tensor V) Rewrite(IBackend backend, Tensor k, Tensor v)
        {
            Tensor? keys = null;
            Tensor? values = null;
            bool transferred = false;
            try
            {
                int dim = _owner._rope.HeadDim;
                Validate(_owner._heads, dim, _rows);
                if (!ReferenceEquals(backend, _owner._backend))
                    throw new InvalidOperationException("WearAct history belongs to a different backend.");
                TensorShape shape = new(_rows, (long)_owner._heads * dim);
                if (k.Shape != shape || v.Shape != shape || k.DType != v.DType || ReferenceEquals(k, v)
                    || (k.DType != DType.F32 && k.DType != DType.F16))
                    throw new ArgumentException($"Expected distinct F32 or F16 key and value projections of shape {shape}.");
                KvSegmentStore store = _owner._store;
                if (store.Count(0) > 0 && store.Keys(0, 0).DType != k.DType)
                    throw new ArgumentException("WearAct projection precision changed within a clip.");

                keys = Gather(k, true);
                values = Gather(v, false);
                backend.Rotary(RotaryCall.Rows(keys, _keyCos, _keySin, keys.Shape[0], _owner._heads, dim,
                    RotaryPairing.Interleaved, RopeTableLayout.InterleavedPair));
                _cancel.ThrowIfCancellationRequested();
                if (_write)
                {
                    transferred = true;
                    store.Append(0, k, v);
                    // The reference discards older blocks on read. Drop them immediately to bound device memory.
                    if (store.Count(0) > 4) store.RemoveRange(0, 2, 1);
                    _owner._next = checked(_owner._next + _rows / _owner._tokens);
                }
                _owner._revision++;
                return (keys, values);
            }
            catch
            {
                keys?.Dispose();
                values?.Dispose();
                if (!_owner._disposed && _owner._revision == _revision && !_disposed) _owner.Reset();
                throw;
            }
            finally
            {
                if (!transferred)
                {
                    k.Dispose();
                    v.Dispose();
                }
            }
        }

        private Tensor Gather(Tensor current, bool key)
        {
            KvSegmentStore store = _owner._store;
            Tensor result = new(new TensorShape(_keyCos.Shape[0], current.Shape[1]), current.DType);
            try
            {
                int offset = 0;
                if (!_write)
                {
                    StridedCopies.FillFrom(_owner._backend, result, current);
                    for (int i = 0; i < store.Count(0); i++)
                    {
                        Tensor prior = key ? store.Keys(0, i) : store.Values(0, i);
                        StridedCopies.ScatterAxis(_owner._backend, result, prior, 0, offset);
                        offset += (int)prior.Shape[0];
                    }
                }
                StridedCopies.ScatterAxis(_owner._backend, result, current, 0, offset);
                return result;
            }
            catch
            {
                result.Dispose();
                throw;
            }
        }

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            if (!ReferenceEquals(Cos, _keyCos))
            {
                Cos.Dispose();
                Sin.Dispose();
            }
            _keyCos.Dispose();
            _keySin.Dispose();
        }
    }

    public void Dispose()
    {
        _disposed = true;
        _store.Dispose();
    }
}
