using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Rotary;
using HartsyInference.Core.Layers.Attention;
using HartsyInference.Core.Rope;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Layers;

/// <summary>A residual attention sublayer with RMS norms before and after it, <c>x + postNorm(O · attend(preNorm(x)))</c>, for
/// one-token-per-step streaming over a <see cref="RingKvCache"/> window: bias-free projections, half-split RoPE on queries
/// and keys, and optional sink logits. Self-attention writes the step's key and value from <c>x</c>; cross-attention reads
/// keys and values that <see cref="AppendSource"/> wrote from a source sequence, which is not normalised.</summary>
/// <remarks>The tensors stay owned by the caller.</remarks>
internal sealed class SandwichNormAttention
{
    private readonly Weights _w;
    private readonly int _heads, _headDim;
    private readonly float _eps;
    private readonly AttentionLayer _attention;

    /// <summary>Takes the layer's weights, <paramref name="heads"/> heads of <paramref name="headDim"/> (scale 1/√headDim) and
    /// the norms' epsilon.</summary>
    public SandwichNormAttention(Weights weights, int heads, int headDim, float eps)
    {
        _w = weights;
        _heads = heads;
        _headDim = headDim;
        _eps = eps;
        _attention = AttentionLayer.Shared(heads, headDim);
    }

    /// <summary>The norm scales (<c>[W]</c>), Q/K/V (<c>[H·D, W]</c>, out by in), O (<c>[W, H·D]</c>) and the per-head sink logits
    /// (<c>[H]</c> F32, or null for none).</summary>
    internal readonly record struct Weights(Tensor PreNorm, Tensor PostNorm, Tensor? Query, Tensor? Key, Tensor? Value, Tensor Output,
        Tensor? Sinks, Tensor? PackedQkv = null);

    /// <summary>The weights the backend reads.</summary>
    public IEnumerable<Tensor> Tensors
    {
        get
        {
            yield return _w.PreNorm;
            yield return _w.PostNorm;
            if (_w.PackedQkv is not null) yield return _w.PackedQkv;
            else
            {
                yield return _w.Query!;
                yield return _w.Key!;
                yield return _w.Value!;
            }
            yield return _w.Output;
            if (_w.Sinks is not null) yield return _w.Sinks;
        }
    }

    /// <summary>Self-attention for one step: writes the rotated key and the value of <paramref name="x"/> <c>[1, width]</c> into
    /// <paramref name="layer"/> of <paramref name="cache"/>, attends, and returns the residual sum.</summary>
    public Tensor SelfStep(IBackend backend, Tensor x, RingKvCache cache, int layer, Tensor cos, Tensor sin,
        DistanceWeightedValues? weighting = null)
    {
        using Tensor normed = Norm(backend, x);
        if (_w.PackedQkv is not null)
        {
            int width = _heads * _headDim;
            using Tensor packed = new(new TensorShape(1, 3 * width), DType.F32);
            backend.Linear(packed, normed, _w.PackedQkv, null);
            Tensor query = new(new TensorShape(1, _heads, 1, _headDim), DType.F32);
            using Tensor key = new(query.Shape, DType.F32);
            using Tensor value = new(query.Shape, DType.F32);
            try
            {
                backend.SliceLastDim(query, packed, 0);
                backend.SliceLastDim(key, packed, width);
                backend.SliceLastDim(value, packed, 2 * width);
                backend.Rotary(RotaryCall.HeadMajor(query, cos, sin, RotaryPairing.RotateHalf, RopeTableLayout.RotateHalf));
                backend.Rotary(RotaryCall.HeadMajor(key, cos, sin, RotaryPairing.RotateHalf, RopeTableLayout.RotateHalf));
                cache.AppendKv(backend, layer, key, value);
            }
            catch
            {
                query.Dispose();
                throw;
            }
            return Attend(backend, x, normed, cache, layer, cos, sin, weighting, query);
        }
        using (Tensor key = Project(backend, normed, _w.Key!, cos, sin))
        using (Tensor value = Project(backend, normed, _w.Value!, null, null))
            cache.AppendKv(backend, layer, key, value);
        return Attend(backend, x, normed, cache, layer, cos, sin, weighting);
    }

    /// <summary>Cross-attention for one step over keys and values already written by <see cref="AppendSource"/>.</summary>
    public Tensor CrossStep(IBackend backend, Tensor x, RingKvCache cache, int layer, Tensor cos, Tensor sin)
    {
        using Tensor normed = Norm(backend, x);
        return Attend(backend, x, normed, cache, layer, cos, sin, null);
    }

    /// <summary>Projects this step's <paramref name="source"/> <c>[1, width]</c> to a rotated key and a value and writes them into
    /// <paramref name="layer"/> of <paramref name="cache"/>.</summary>
    public void AppendSource(IBackend backend, Tensor source, RingKvCache cache, int layer, Tensor cos, Tensor sin)
    {
        using Tensor key = Project(backend, source, _w.Key!, cos, sin);
        using Tensor value = Project(backend, source, _w.Value!, null, null);
        cache.AppendKv(backend, layer, key, value);
    }

    private Tensor Norm(IBackend backend, Tensor x)
    {
        Tensor normed = new(x.Shape, DType.F32);
        backend.RmsNorm(normed, x, _w.PreNorm, _eps);
        return normed;
    }

    private Tensor Attend(IBackend backend, Tensor x, Tensor normed, RingKvCache cache, int layer, Tensor cos, Tensor sin,
        DistanceWeightedValues? weighting, Tensor? projectedQuery = null)
    {
        Tensor query = projectedQuery ?? Project(backend, normed, _w.Query!, cos, sin);
        using Tensor attended = cache.Attend(backend, _attention, layer, query, _w.Sinks, weighting);
        using Tensor projected = new(x.Shape, DType.F32);
        backend.Linear(projected, attended, _w.Output, null);
        Tensor result = new(x.Shape, DType.F32);
        backend.RmsNorm(result, projected, _w.PostNorm, _eps);
        backend.Add(result, result, x);
        return result;
    }

    /// <summary>A head-major <c>[1, heads, 1, headDim]</c> projection, rotated when tables are given. For one step the
    /// projection's <c>[1, heads · headDim]</c> output is already that layout.</summary>
    private Tensor Project(IBackend backend, Tensor input, Tensor weight, Tensor? cos, Tensor? sin)
    {
        Tensor projected = new(new TensorShape(1, _heads, 1, _headDim), DType.F32);
        backend.Linear(projected, input, weight, null);
        if (cos is not null && sin is not null)
            backend.Rotary(RotaryCall.HeadMajor(projected, cos, sin, RotaryPairing.RotateHalf, RopeTableLayout.RotateHalf));
        return projected;
    }
}
