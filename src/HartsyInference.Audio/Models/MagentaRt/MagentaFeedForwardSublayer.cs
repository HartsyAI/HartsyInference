using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Models.MagentaRt;

/// <summary>One residual feed-forward sublayer of the depthformer, <c>x + postNorm(W2 · gelu(W1 · preNorm(x) + b1) + b2)</c>
/// with RMS norms and the tanh GELU.</summary>
internal sealed class MagentaFeedForwardSublayer
{
    private readonly MagentaStackSpec _spec;
    private readonly float _eps;
    private readonly Tensor _preNorm, _postNorm, _up, _upBias, _down, _downBias;

    public MagentaFeedForwardSublayer(MagentaWeightReader reader, string prefix, MagentaStackSpec spec, float eps)
    {
        _spec = spec;
        _eps = eps;
        _preNorm = reader.Float(prefix + "pre_norm/scale");
        _postNorm = reader.Float(prefix + "post_norm/scale");
        _up = reader.Kernel(prefix + "ffn_layer1/kernel");
        _upBias = reader.Float(prefix + "ffn_layer1/bias");
        _down = reader.Kernel(prefix + "ffn_layer2/kernel");
        _downBias = reader.Float(prefix + "ffn_layer2/bias");
    }

    /// <summary>The weights the backend reads.</summary>
    public IEnumerable<Tensor> Weights => [_preNorm, _postNorm, _up, _upBias, _down, _downBias];

    /// <summary>Returns the residual sum for <paramref name="x"/> <c>[rows, width]</c>.</summary>
    public Tensor Forward(IBackend backend, Tensor x)
    {
        long rows = x.ElementCount / _spec.Width;
        using Tensor normed = new(x.Shape, DType.F32);
        backend.RmsNorm(normed, x, _preNorm, _eps);
        using Tensor hidden = new(new TensorShape(rows, _spec.Hidden), DType.F32);
        backend.Linear(hidden, normed, _up, _upBias);
        backend.Gelu(hidden, hidden);
        using Tensor down = new(x.Shape, DType.F32);
        backend.Linear(down, hidden, _down, _downBias);
        Tensor result = new(x.Shape, DType.F32);
        backend.RmsNorm(result, down, _postNorm, _eps);
        backend.Add(result, result, x);
        return result;
    }
}
