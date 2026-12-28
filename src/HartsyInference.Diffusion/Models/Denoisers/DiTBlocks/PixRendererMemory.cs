using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Layout;
using HartsyInference.Core.Layers.Attention;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Diffusion.Models.Denoisers.DiTBlocks;

/// <summary>One streaming clip's rotated K/V, shared by the structure, clean and denoising passes.</summary>
internal sealed class PixRendererMemory : IKvRewrite, IDisposable
{
    private const int Block = 3;
    private const int Capacity = 31;
    private readonly IBackend _backend;
    private readonly KvSegmentStore _store;
    private readonly int _tokens;
    private readonly int _dim;
    private readonly int _recent;
    private readonly int _stride;
    private readonly bool _offload;
    private readonly int[] _slot = new int[Capacity];
    private int _count;
    private int _layer;
    private int _next;
    private int _frames;
    private Segment _phase;
    private bool _failed;
    private bool _disposed;

    /// <summary>Use host-backed half precision for retained history on memory-constrained devices.</summary>
    internal PixRendererMemory(IBackend backend, int layers, int tokens, int dim, bool fast, bool offload)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(tokens);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(dim);
        if ((long)tokens * dim > int.MaxValue / Capacity)
            throw new ArgumentOutOfRangeException(nameof(tokens));
        _backend = backend;
        _store = new KvSegmentStore(backend, layers, tokenAxis: 0);
        _tokens = tokens;
        _dim = dim;
        _recent = fast ? 4 : 9;
        _stride = fast ? 1 : Block;
        _offload = offload;
    }

    /// <summary>Open a segment. Every layer must consume it once in order before the next call.</summary>
    internal void Begin(Segment phase, int frames)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_failed || _phase != Segment.None && _layer != _store.Layers)
            throw new InvalidOperationException("An incomplete pass invalidated the stream.");
        if (frames is < 1 or > Block || _next + frames > 41)
            throw new ArgumentOutOfRangeException(nameof(frames));
        bool allowed = phase switch
        {
            Segment.Reference => _phase == Segment.None && frames == 1,
            Segment.Structure => _phase == Segment.Reference || _phase == Segment.Clean && _frames == Block,
            Segment.Noisy => (_phase == Segment.Structure || _phase == Segment.Noisy) && frames == _frames,
            Segment.Clean => _phase == Segment.Noisy && frames == _frames,
            _ => false,
        };
        if (!allowed)
            throw new InvalidOperationException($"Invalid PixRenderer transition from {_phase} to {phase}.");
        _phase = phase;
        _layer = 0;
        _frames = frames;
        _count = 1;
        _slot[0] = 0;
        if (phase == Segment.Reference)
            return;
        if (phase != Segment.Structure)
        {
            AddPairs(0, Math.Min(_next, Block));
            AddPairs(Math.Max(Block, _next - _recent), _next);
        }
        for (int i = 0; i < frames; i++)
        {
            _slot[_count++] = Place(_next + i, false);
            if (phase != Segment.Structure)
                _slot[_count++] = Place(_next + i, true);
        }
        _slot.AsSpan(0, _count).Sort();
    }

    /// <inheritdoc/>
    public (Tensor K, Tensor V) Rewrite(IBackend backend, Tensor k, Tensor v)
    {
        Tensor? keys = null;
        try
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (_failed || _phase == Segment.None || _layer >= _store.Layers)
                throw new InvalidOperationException("No pending PixRenderer attention layer.");
            if (!ReferenceEquals(backend, _backend) || k.DType != DType.F32 || v.DType != k.DType ||
                k.Shape != new TensorShape(_frames * _tokens, _dim) || k.Shape != v.Shape)
                throw new ArgumentException("Expected F32 K/V rows for the current segment and backend.");

            Span<int> live = stackalloc int[Block];
            for (int i = 0; i < _frames; i++)
            {
                live[i] = _phase == Segment.Reference ? 0 : Place(_next + i, _phase != Segment.Structure);
                if (_phase != Segment.Noisy)
                    Save(k, v, i, live[i]);
            }
            keys = Gather(k, live[.._frames], true);
            Tensor values = Gather(v, live[.._frames], false);
            if (++_layer == _store.Layers && _phase == Segment.Clean)
                _next += _frames;
            return (keys, values);
        }
        catch
        {
            _failed = true;
            keys?.Dispose();
            throw;
        }
        finally
        {
            k.Dispose();
            v.Dispose();
        }
    }

    private int Place(int frame, bool video)
    {
        int kept = frame < Block ? frame : Block + (frame - Block) % (_recent + Block);
        return 1 + 2 * kept - kept % _stride + (video ? _stride : 0);
    }

    private void AddPairs(int first, int end)
    {
        for (int i = first; i < end; i++)
        {
            _slot[_count++] = Place(i, false);
            _slot[_count++] = Place(i, true);
        }
    }

    private void Save(Tensor k, Tensor v, int index, int slot)
    {
        Tensor keys = Extract(k, index);
        Tensor values;
        try
        {
            values = Extract(v, index);
        }
        catch
        {
            keys.Dispose();
            throw;
        }
        _store.Set(_layer, slot, keys, values);
        if (_offload)
            _store.MoveSlotToHost(_layer, slot);
    }

    private Tensor Extract(Tensor source, int index)
    {
        Tensor frame = new(new TensorShape(_tokens, _dim), DType.F32);
        try
        {
            _backend.SliceRows(frame, source, index * _tokens);
            if (!_offload)
                return frame;
            Tensor half = new(frame.Shape, DType.F16);
            try
            {
                _backend.CastToF16(half, frame);
                frame.Dispose();
                return half;
            }
            catch
            {
                half.Dispose();
                throw;
            }
        }
        catch
        {
            frame.Dispose();
            throw;
        }
    }

    private Tensor Gather(Tensor live, ReadOnlySpan<int> locations, bool keys)
    {
        Tensor joined = new(new TensorShape(_count * _tokens, _dim), DType.F32);
        try
        {
            if (_offload)
                StageHistory(joined, locations, keys);
            else
                StridedCopies.FillFrom(_backend, joined, live);
            using Tensor frame = new(new TensorShape(_tokens, _dim), DType.F32);
            for (int i = 0; i < _count; i++)
            {
                int slot = _slot[i];
                int index = locations.IndexOf(slot);
                Tensor source = frame;
                if (index >= 0)
                    _backend.SliceRows(frame, live, index * _tokens);
                else if (_offload)
                    continue;
                else
                    source = keys ? _store.Keys(_layer, slot) : _store.Values(_layer, slot);
                StridedCopies.ScatterAxis(_backend, joined, source, 0, i * _tokens);
            }
            return joined;
        }
        catch
        {
            joined.Dispose();
            throw;
        }
    }

    private void StageHistory(Tensor joined, ReadOnlySpan<int> locations, bool keys)
    {
        using Tensor packed = new(joined.Shape, DType.F16);
        Span<Half> data = packed.AsSpan<Half>();
        int size = _tokens * _dim;
        for (int i = 0; i < _count; i++)
        {
            int slot = _slot[i];
            Span<Half> destination = data.Slice(i * size, size);
            if (locations.Contains(slot))
                destination.Clear();
            else
            {
                Tensor cached = keys ? _store.Keys(_layer, slot) : _store.Values(_layer, slot);
                cached.AsReadOnlySpan<Half>().CopyTo(destination);
            }
        }
        _backend.CastToF32(joined, packed);
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        _disposed = true;
        _store.Dispose();
    }

    /// <summary>Ordered passes through a clip, starting with a single reference.</summary>
    internal enum Segment { None, Reference, Structure, Noisy, Clean }
}
