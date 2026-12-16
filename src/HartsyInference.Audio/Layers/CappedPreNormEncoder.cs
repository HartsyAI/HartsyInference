using HartsyInference.Audio.Models.Whisper;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Attention;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Layers;

/// <summary>A pre-LayerNorm transformer encoder with capped attention logits and an attention pooler, the CoCa tower
/// shape: per layer <c>x += O·Attn(LN(x))</c> with logits <c>cap·tanh(s/cap)</c>, then <c>x += Down·GELU(Up·LN(x))</c>
/// (exact erf GELU); then <c>LN</c>, one learned query per pooling head attending over the tokens' key and value
/// projections, an output projection of the head-major concatenation, and a final <c>LN</c>. Every dense layer has a
/// bias. The query scale is expected folded into the query weights (scale 1), as JAX exports store it; the pooling
/// query is used unscaled.</summary>
/// <remarks>Self-attention runs on the flash route (the backend's online-softmax kernel with the cap), the one-query
/// pooler on the dense route. The tensors stay owned by the caller.</remarks>
internal sealed class CappedPreNormEncoder
{
    private readonly int _width, _heads, _headDim, _hidden, _poolHeads, _poolHeadDim;
    private readonly float _eps, _logitCap;
    private readonly Layer[] _layers;
    private readonly Pooler _pooler;

    /// <summary>Weights of one layer: LayerNorm scale and bias (<c>[W]</c>), Q/K/V/O (<c>[W, W]</c>, out by in) with
    /// biases, the second LayerNorm, and the MLP's up (<c>[F, W]</c>) and down (<c>[W, F]</c>) with biases.</summary>
    internal readonly record struct Layer(Tensor AttentionNormScale, Tensor AttentionNormBias, Tensor Query,
        Tensor QueryBias, Tensor Key, Tensor KeyBias, Tensor Value, Tensor ValueBias, Tensor Output, Tensor OutputBias,
        Tensor FeedForwardNormScale, Tensor FeedForwardNormBias, Tensor Up, Tensor UpBias, Tensor Down, Tensor DownBias)
    {
        public IEnumerable<Tensor> Weights() =>
        [
            AttentionNormScale, AttentionNormBias, Query, QueryBias, Key, KeyBias, Value, ValueBias, Output,
            OutputBias, FeedForwardNormScale, FeedForwardNormBias, Up, UpBias, Down, DownBias,
        ];
    }

    /// <summary>Weights of the pooler: the LayerNorm before it, key and value projections (<c>[P·D, W]</c>) with
    /// biases, the learned query (<c>[1, P, 1, D]</c>), the output projection (<c>[W, P·D]</c>) with bias, and the
    /// final LayerNorm.</summary>
    internal readonly record struct Pooler(Tensor NormScale, Tensor NormBias, Tensor Key, Tensor KeyBias, Tensor Value,
        Tensor ValueBias, Tensor Query, Tensor Output, Tensor OutputBias, Tensor FinalNormScale, Tensor FinalNormBias)
    {
        public IEnumerable<Tensor> Weights() =>
            [NormScale, NormBias, Key, KeyBias, Value, ValueBias, Query, Output, OutputBias, FinalNormScale,
                FinalNormBias];
    }

    internal CappedPreNormEncoder(int width, int heads, int headDim, int hidden, float eps, float logitCap,
        int poolHeads, int poolHeadDim, IReadOnlyList<Layer> layers, Pooler pooler)
    {
        ArgumentNullException.ThrowIfNull(layers);
        if (heads * headDim != width)
        {
            throw new ArgumentException($"{heads} heads of {headDim} do not make the width {width}.");
        }
        _width = width;
        _heads = heads;
        _headDim = headDim;
        _hidden = hidden;
        _eps = eps;
        _logitCap = logitCap;
        _poolHeads = poolHeads;
        _poolHeadDim = poolHeadDim;
        _layers = [.. layers];
        _pooler = pooler;
        foreach (Layer layer in _layers)
        {
            Check(layer.Query, width, width);
            Check(layer.Key, width, width);
            Check(layer.Value, width, width);
            Check(layer.Output, width, width);
            Check(layer.Up, hidden, width);
            Check(layer.Down, width, hidden);
        }
        Check(pooler.Key, poolHeads * poolHeadDim, width);
        Check(pooler.Value, poolHeads * poolHeadDim, width);
        Check(pooler.Output, width, poolHeads * poolHeadDim);
        if (pooler.Query.ElementCount != (long)poolHeads * poolHeadDim)
        {
            throw new ArgumentException($"The pooling query holds {pooler.Query.ElementCount} values, not "
                + $"{poolHeads}×{poolHeadDim}.", nameof(pooler));
        }
    }

    /// <summary>The number of layers.</summary>
    public int LayerCount => _layers.Length;

    /// <summary>Every weight the backend reads, for preloading.</summary>
    public IEnumerable<Tensor> EnumerateWeights() =>
        _layers.SelectMany(l => l.Weights()).Concat(_pooler.Weights());

    /// <summary>Runs every layer on <paramref name="x"/> (<c>[n, W]</c>, F32) in place, then pools it to the
    /// <c>[1, W]</c> output.</summary>
    public Tensor Encode(IBackend backend, Tensor x)
    {
        int n = checked((int)x.Shape[0]);
        using Tensor normed = new(new TensorShape(n, _width), DType.F32);
        using Tensor projected = new(new TensorShape(n, _width), DType.F32);
        using Tensor hidden = new(new TensorShape(n, _hidden), DType.F32);
        foreach (Layer layer in _layers)
        {
            backend.LayerNorm(normed, x, layer.AttentionNormScale, layer.AttentionNormBias, _eps);
            using (Tensor context = SelfAttention(backend, normed, layer, n))
            {
                backend.Linear(projected, context, layer.Output, layer.OutputBias);
            }
            backend.Add(x, x, projected);
            backend.LayerNorm(normed, x, layer.FeedForwardNormScale, layer.FeedForwardNormBias, _eps);
            backend.Linear(hidden, normed, layer.Up, layer.UpBias);
            backend.GeluErf(hidden, hidden);
            backend.Linear(projected, hidden, layer.Down, layer.DownBias);
            backend.Add(x, x, projected);
        }
        backend.LayerNorm(normed, x, _pooler.NormScale, _pooler.NormBias, _eps);
        using Tensor pooled = Pool(backend, normed, n);
        using Tensor embedding = new(new TensorShape(1, _width), DType.F32);
        backend.Linear(embedding, pooled, _pooler.Output, _pooler.OutputBias);
        Tensor result = new(new TensorShape(1, _width), DType.F32);
        backend.LayerNorm(result, embedding, _pooler.FinalNormScale, _pooler.FinalNormBias, _eps);
        return result;
    }

    private Tensor SelfAttention(IBackend backend, Tensor normed, Layer layer, int n)
    {
        TensorShape flat = new(n, _width);
        TensorShape heads = new(1, _heads, n, _headDim);
        using Tensor q = new(flat, DType.F32);
        using Tensor k = new(flat, DType.F32);
        using Tensor v = new(flat, DType.F32);
        backend.Linear(q, normed, layer.Query, layer.QueryBias);
        backend.Linear(k, normed, layer.Key, layer.KeyBias);
        backend.Linear(v, normed, layer.Value, layer.ValueBias);
        using Tensor qMh = new(heads, DType.F32);
        using Tensor kMh = new(heads, DType.F32);
        using Tensor vMh = new(heads, DType.F32);
        WhisperOps.ReshapeToMultiHead4D(qMh, q, 1, n, _heads, _headDim);
        WhisperOps.ReshapeToMultiHead4D(kMh, k, 1, n, _heads, _headDim);
        WhisperOps.ReshapeToMultiHead4D(vMh, v, 1, n, _heads, _headDim);
        using Tensor attended = new(heads, DType.F32);
        AttentionCall call = AttentionCall.FromFlashAttention(attended, qMh, kMh, vMh, n, causal: false, qOffset: 0,
            scale: 1f, softcap: _logitCap, sink: null, slidingWindow: 0, alibiSlopes: null);
        backend.Attention(in call);
        Tensor context = new(flat, DType.F32);
        WhisperOps.ReshapeFromMultiHead4D(context, attended, 1, n, _heads, _headDim);
        return context;
    }

    private Tensor Pool(IBackend backend, Tensor normed, int n)
    {
        int poolWidth = _poolHeads * _poolHeadDim;
        TensorShape heads = new(1, _poolHeads, n, _poolHeadDim);
        using Tensor k = new(new TensorShape(n, poolWidth), DType.F32);
        using Tensor v = new(new TensorShape(n, poolWidth), DType.F32);
        backend.Linear(k, normed, _pooler.Key, _pooler.KeyBias);
        backend.Linear(v, normed, _pooler.Value, _pooler.ValueBias);
        using Tensor kMh = new(heads, DType.F32);
        using Tensor vMh = new(heads, DType.F32);
        WhisperOps.ReshapeToMultiHead4D(kMh, k, 1, n, _poolHeads, _poolHeadDim);
        WhisperOps.ReshapeToMultiHead4D(vMh, v, 1, n, _poolHeads, _poolHeadDim);
        using Tensor query = _pooler.Query.Reshape(new TensorShape(1, _poolHeads, 1, _poolHeadDim));
        // [1, heads, 1, D] head-major is already the head-major flattening the output projection reads.
        Tensor pooled = new(new TensorShape(1, _poolHeads, 1, _poolHeadDim), DType.F32);
        AttentionCall call = AttentionCall.FromScaledDotProductAttention(pooled, query, kMh, vMh, null, 1f, false);
        backend.Attention(in call);
        return pooled.IntoShape(new TensorShape(1, poolWidth));
    }

    private static void Check(Tensor weight, long rows, long columns)
    {
        if (weight.Shape.Rank != 2 || weight.Shape[0] != rows || weight.Shape[1] != columns)
        {
            throw new ArgumentException($"Weight of shape {weight.Shape} is not [{rows}, {columns}].");
        }
    }
}
