using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Gating;
using HartsyInference.Core.Layers.Attention;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Layers;

/// <summary>The weights of one <see cref="PreNormEncoderStack"/> block, all F32: the attention and feed-forward norms
/// (<c>[dim]</c>), the bias-free query, key, value and output projections (<c>[dim, dim]</c>), and the SwiGLU's gate and up
/// (<c>[ffn, dim]</c>) and down (<c>[dim, ffn]</c>) projections.</summary>
public sealed record PreNormBlockWeights(
    Tensor AttentionNorm, Tensor Query, Tensor Key, Tensor Value, Tensor Output,
    Tensor FeedForwardNorm, Tensor Gate, Tensor Up, Tensor Down);

/// <summary>Bidirectional transformer encoder of pre-norm blocks, no position code of its own: per block
/// <c>h = x + attn(RMSNorm(x))</c>, <c>y = h + down(silu(gate(RMSNorm(h))) · up(RMSNorm(h)))</c>, then a final RMSNorm. The Llama block
/// without causality or RoPE, for encoders whose tokens already carry their positions.</summary>
/// <remarks>Self-attention is <see cref="AttentionLayer"/> over equal query and key/value heads at the default <c>1/√headDim</c> scale;
/// the input is one sequence <c>[1, n, dim]</c> that holds only real tokens (drop padding before the call). The caller owns the weight
/// tensors passed in; the stack owns the fused gate/up copy it builds per block.</remarks>
public sealed unsafe class PreNormEncoderStack : IDisposable
{
    private readonly int _dim;
    private readonly int _ffn;
    private readonly float _eps;
    private readonly PreNormBlockWeights[] _blocks;
    private readonly AttentionLayer[] _attention;
    private readonly Tensor[] _gateUp;
    private readonly Tensor _finalNorm;

    /// <summary>Builds the stack. <paramref name="heads"/> must divide <paramref name="dim"/>.</summary>
    public PreNormEncoderStack(int dim, int heads, int ffn, float eps, IReadOnlyList<PreNormBlockWeights> blocks, Tensor finalNorm)
    {
        ArgumentNullException.ThrowIfNull(blocks);
        ArgumentNullException.ThrowIfNull(finalNorm);
        if (heads <= 0 || dim % heads != 0)
        {
            throw new ArgumentException($"{heads} heads do not divide a width of {dim}.", nameof(heads));
        }
        _dim = dim;
        _ffn = ffn;
        _eps = eps;
        _finalNorm = finalNorm;
        _blocks = [.. blocks];
        _attention = new AttentionLayer[_blocks.Length];
        _gateUp = new Tensor[_blocks.Length];
        try
        {
            for (int i = 0; i < _blocks.Length; i++)
            {
                PreNormBlockWeights b = _blocks[i];
                _attention[i] = new AttentionLayer(
                    new AttentionLayerConfig { Heads = heads, KvHeads = heads, HeadDim = dim / heads, OutDim = dim, ComputeDType = DType.F32 },
                    new AttentionLayerWeights { Query = b.Query, Key = b.Key, Value = b.Value, Output = b.Output });
                _gateUp[i] = Fuse(b.Gate, b.Up, ffn, dim);
            }
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    /// <summary>The number of blocks.</summary>
    public int Depth => _blocks.Length;

    /// <summary>Every weight the stack reads, for a backend to keep resident.</summary>
    public IEnumerable<Tensor> EnumerateWeights()
    {
        yield return _finalNorm;
        for (int i = 0; i < _blocks.Length; i++)
        {
            PreNormBlockWeights b = _blocks[i];
            yield return b.AttentionNorm;
            yield return b.FeedForwardNorm;
            yield return b.Down;
            yield return _gateUp[i];
            foreach (Tensor t in _attention[i].EnumerateWeights())
            {
                yield return t;
            }
        }
    }

    /// <summary>All blocks and the final norm over <paramref name="x"/> (<c>[1, n, dim]</c>, kept by the caller); the caller owns the result.</summary>
    public Tensor Forward(IBackend backend, Tensor x)
    {
        using Tensor blocks = ForwardBlocks(backend, x, _blocks.Length);
        Tensor result = new(blocks.Shape, DType.F32);
        backend.RmsNorm(result, blocks, _finalNorm, _eps);
        return result;
    }

    /// <summary>The first <paramref name="count"/> blocks, no final norm; the caller owns the result and keeps <paramref name="x"/>.</summary>
    public Tensor ForwardBlocks(IBackend backend, Tensor x, int count)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(x);
        if (count < 0 || count > _blocks.Length)
        {
            throw new ArgumentOutOfRangeException(nameof(count), count, $"The stack has {_blocks.Length} blocks.");
        }
        if (x.Shape.Rank != 3 || x.Shape[0] != 1 || x.Shape[2] != _dim || x.DType != DType.F32)
        {
            throw new ArgumentException($"The input must be an F32 [1, n, {_dim}] tensor, got {x.DType} {x.Shape}.", nameof(x));
        }
        Tensor current = x;
        try
        {
            for (int i = 0; i < count; i++)
            {
                Tensor next = Block(backend, current, i);
                if (!ReferenceEquals(current, x))
                {
                    current.Dispose();
                }
                current = next;
            }
        }
        catch
        {
            if (!ReferenceEquals(current, x))
            {
                current.Dispose();
            }
            throw;
        }
        if (ReferenceEquals(current, x))
        {
            Tensor copy = new(x.Shape, DType.F32);
            x.AsReadOnlySpan<float>().CopyTo(copy.AsSpan<float>());
            return copy;
        }
        return current;
    }

    private Tensor Block(IBackend backend, Tensor x, int index)
    {
        PreNormBlockWeights w = _blocks[index];
        int n = (int)x.Shape[1];
        Tensor hidden;
        using (Tensor normed = new(x.Shape, DType.F32))
        {
            backend.RmsNorm(normed, x, w.AttentionNorm, _eps);
            using Tensor attended = _attention[index].Forward(backend, normed, normed, default);
            hidden = new Tensor(x.Shape, DType.F32);
            backend.Add(hidden, x, attended);
        }
        using (hidden)
        {
            using Tensor normed = new(x.Shape, DType.F32);
            backend.RmsNorm(normed, hidden, w.FeedForwardNorm, _eps);
            using Tensor gateUp = new(new TensorShape(1, n, 2 * _ffn), DType.F32);
            backend.Linear(gateUp, normed, _gateUp[index], null);
            using Tensor activated = new(new TensorShape(1, n, _ffn), DType.F32);
            backend.Glu(activated, gateUp, GluSpec.SwiGlu);
            using Tensor down = new(x.Shape, DType.F32);
            backend.Linear(down, activated, w.Down, null);
            Tensor result = new(x.Shape, DType.F32);
            backend.Add(result, hidden, down);
            return result;
        }
    }

    private static Tensor Fuse(Tensor gate, Tensor up, int ffn, int dim)
    {
        foreach (Tensor t in new[] { gate, up })
        {
            if (t.DType != DType.F32 || t.Shape.Rank != 2 || t.Shape[0] != ffn || t.Shape[1] != dim)
            {
                throw new ArgumentException($"A gate or up projection must be F32 [{ffn}, {dim}], got {t.DType} {t.Shape}.");
            }
        }
        Tensor fused = new(new TensorShape(2 * ffn, dim), DType.F32);
        int half = checked(ffn * dim);
        Span<float> dst = fused.AsSpan<float>();
        gate.AsReadOnlySpan<float>().CopyTo(dst);
        up.AsReadOnlySpan<float>().CopyTo(dst[half..]);
        return fused;
    }

    /// <inheritdoc />
    public void Dispose()
    {
        foreach (Tensor? t in _gateUp)
        {
            t?.Dispose();
        }
    }
}
