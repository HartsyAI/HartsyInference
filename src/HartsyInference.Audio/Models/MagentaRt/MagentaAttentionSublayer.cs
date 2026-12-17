using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Rotary;
using HartsyInference.Core.Layers.Attention;
using HartsyInference.Core.Rope;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Models.MagentaRt;

/// <summary>One residual attention sublayer of the depthformer, <c>x + postNorm(out(attend(preNorm(x))))</c> with RMS norms,
/// bias-free projections, half-split RoPE on queries and keys and optional sink logits, over a <see cref="RingKvCache"/>
/// window. Self-attention writes this step's key and value from <c>x</c>; cross-attention reads keys and values that
/// <see cref="AppendSource"/> wrote from the encoder output.</summary>
internal sealed class MagentaAttentionSublayer
{
    private readonly MagentaStackSpec _spec;
    private readonly float _eps;
    private readonly Tensor _preNorm, _postNorm, _query, _key, _value, _output;
    private readonly Tensor? _sinks;
    private readonly AttentionLayer _attention;

    public MagentaAttentionSublayer(MagentaWeightReader reader, string prefix, MagentaStackSpec spec, float eps, bool sinks)
    {
        _spec = spec;
        _eps = eps;
        _preNorm = reader.Float(prefix + "pre_norm/scale");
        _postNorm = reader.Float(prefix + "post_norm/scale");
        _query = reader.Kernel(prefix + "attention/query_projection/kernel");
        _key = reader.Kernel(prefix + "attention/key_projection/kernel");
        _value = reader.Kernel(prefix + "attention/value_projection/kernel");
        _output = reader.OutputKernel(prefix + "output_projection/kernel");
        _sinks = sinks ? reader.Float(prefix + "attention/sink_scalars") : null;
        _attention = AttentionLayer.Shared(spec.Heads, spec.HeadDim);
    }

    /// <summary>The weights the backend reads.</summary>
    public IEnumerable<Tensor> Weights
    {
        get
        {
            yield return _preNorm;
            yield return _postNorm;
            yield return _query;
            yield return _key;
            yield return _value;
            yield return _output;
            if (_sinks is not null) yield return _sinks;
        }
    }

    /// <summary>Self-attention for one step: writes the rotated key and the value of <paramref name="x"/> <c>[1, width]</c> into
    /// <paramref name="layer"/> of <paramref name="cache"/>, attends, and returns the residual sum.</summary>
    public Tensor SelfStep(IBackend backend, Tensor x, RingKvCache cache, int layer, Tensor cos, Tensor sin,
        DistanceWeightedValues? weighting = null)
    {
        using Tensor normed = Norm(backend, x);
        using (Tensor key = Project(backend, normed, _key, cos, sin))
        using (Tensor value = Project(backend, normed, _value, null, null))
            cache.AppendKv(backend, layer, key, value);
        return Attend(backend, x, normed, cache, layer, cos, sin, weighting);
    }

    /// <summary>Cross-attention for one step over keys and values already written by <see cref="AppendSource"/>.</summary>
    public Tensor CrossStep(IBackend backend, Tensor x, RingKvCache cache, int layer, Tensor cos, Tensor sin)
    {
        using Tensor normed = Norm(backend, x);
        return Attend(backend, x, normed, cache, layer, cos, sin, null);
    }

    /// <summary>Projects this step's source <paramref name="source"/> <c>[1, width]</c> (not normalised) to a rotated key and a
    /// value and writes them into <paramref name="layer"/> of <paramref name="cache"/>.</summary>
    public void AppendSource(IBackend backend, Tensor source, RingKvCache cache, int layer, Tensor cos, Tensor sin)
    {
        using Tensor key = Project(backend, source, _key, cos, sin);
        using Tensor value = Project(backend, source, _value, null, null);
        cache.AppendKv(backend, layer, key, value);
    }

    private Tensor Norm(IBackend backend, Tensor x)
    {
        Tensor normed = new(x.Shape, DType.F32);
        backend.RmsNorm(normed, x, _preNorm, _eps);
        return normed;
    }

    private Tensor Attend(IBackend backend, Tensor x, Tensor normed, RingKvCache cache, int layer, Tensor cos, Tensor sin,
        DistanceWeightedValues? weighting)
    {
        Tensor query = Project(backend, normed, _query, cos, sin);
        using Tensor attended = cache.Attend(backend, _attention, layer, query, _sinks, weighting);
        using Tensor projected = new(x.Shape, DType.F32);
        backend.Linear(projected, attended, _output, null);
        Tensor result = new(x.Shape, DType.F32);
        backend.RmsNorm(result, projected, _postNorm, _eps);
        backend.Add(result, result, x);
        return result;
    }

    /// <summary>A head-major <c>[1, heads, 1, headDim]</c> projection, rotated when tables are given. For one step the
    /// projection's <c>[1, heads · headDim]</c> output is already that layout.</summary>
    private Tensor Project(IBackend backend, Tensor input, Tensor weight, Tensor? cos, Tensor? sin)
    {
        Tensor projected = new(new TensorShape(1, _spec.Heads, 1, _spec.HeadDim), DType.F32);
        backend.Linear(projected, input, weight, null);
        if (cos is not null && sin is not null)
            backend.Rotary(RotaryCall.HeadMajor(projected, cos, sin, RotaryPairing.RotateHalf, RopeTableLayout.RotateHalf));
        return projected;
    }
}
