using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Layout;
using HartsyInference.Core.Layers.Attention;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Layers;

/// <summary>Batch-one causal audio attention over an incoming block and a bounded prefix of rotated keys and values.</summary>
internal sealed class StreamingEncoderAttention(int layers, int heads, int width, int maxRows, int history) : IDisposable
{
    private readonly Tensor?[] _buffers = new Tensor?[2 * layers];
    private readonly TensorShape _capacity = new(1, heads, history + maxRows, width);
    private Tensor? _scratch;
    private int _valid;

    /// <summary>Commit only after every layer has written this block.</summary>
    public void Advance(int rows) => _valid = Math.Min(history, _valid) + rows;

    /// <summary>Invalidate the entire prefix. The next append overwrites the first block in every layer.</summary>
    public void Reset() => _valid = 0;

    /// <summary>Project and rotate just the incoming rows. The caller owns the normalized input and the result.</summary>
    public Tensor Forward(IBackend backend, AttentionLayer attention, Tensor input, int layer, in AttentionCallContext context)
    {
        int rows = checked((int)input.Shape[1]);
        if (rows < 1 || rows > maxRows) throw new ArgumentOutOfRangeException(nameof(input));
        int prefix = Math.Min(history, _valid);
        (Tensor q, Tensor k, Tensor v) = attention.ProjectSelf(backend, input, releaseInput: false);
        using (q)
        using (k)
        using (v)
        {
            attention.RotateQk(backend, q, k, context);
            using Tensor query = new(new TensorShape(1, heads, rows, width), DType.F32);
            backend.Permute0213(query, q, rows, heads, width);
            Tensor keys = Append(backend, 2 * layer, k, prefix, rows);
            Tensor values = Append(backend, 2 * layer + 1, v, prefix, rows);
            // The backend's window counts the current row. Each query sees at most 'history' older rows.
            AttentionCacheView view = new(prefix + rows, prefix, Causal: true, SlidingWindow: history + 1);
            Tensor attended = attention.AttendCachedHeadMajor(backend, query, keys, values, view, consume: OperandOwnership.None);
            return attention.ProjectOutput(backend, attention.MergeHeads(backend, attended, input.Shape));
        }
    }

    private Tensor Append(IBackend backend, int slot, Tensor incoming, int prefix, int rows)
    {
        Tensor buffer = _buffers[slot] ??= new Tensor(_capacity, DType.F32);
        if (_valid > prefix)
        {
            // Slide through one shared spare. Reading and writing overlapping regions in a device copy is unsafe.
            _scratch ??= new Tensor(_capacity, DType.F32);
            StridedView full = StridedView.Of(_capacity);
            backend.CopyStrided(_scratch, buffer, new StridedCopySpec(full.Slice(2, 0, prefix), full.Slice(2, _valid - prefix, prefix)));
            (_scratch, buffer) = (buffer, _scratch);
            _buffers[slot] = buffer;
        }
        using Tensor chunk = new(new TensorShape(1, heads, rows, width), DType.F32);
        backend.Permute0213(chunk, incoming, rows, heads, width);
        backend.KvCacheAppend(buffer, chunk, prefix);
        return buffer;
    }

    public void Dispose()
    {
        foreach (Tensor? buffer in _buffers) buffer?.Dispose();
        _scratch?.Dispose();
    }
}
