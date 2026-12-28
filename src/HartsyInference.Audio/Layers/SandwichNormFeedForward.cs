using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Layers;

/// <summary>A residual feed-forward sublayer with RMS norms before and after it,
/// <c>x + postNorm(Down · gelu(Up · preNorm(x) + upBias) + downBias)</c>, with the tanh GELU.</summary>
/// <remarks>The tensors stay owned by the caller.</remarks>
internal sealed class SandwichNormFeedForward
{
    private readonly Weights _w;
    private readonly int _hidden;
    private readonly float _eps;

    /// <summary>Takes the weights, the hidden width and the norms' epsilon.</summary>
    public SandwichNormFeedForward(Weights weights, int hidden, float eps)
    {
        _w = weights;
        _hidden = hidden;
        _eps = eps;
    }

    /// <summary>The norm scales (<c>[W]</c>), up (<c>[F, W]</c>, out by in) and down (<c>[W, F]</c>) with their biases.</summary>
    internal readonly record struct Weights(Tensor PreNorm, Tensor PostNorm, Tensor Up, Tensor UpBias, Tensor Down, Tensor DownBias);

    /// <summary>The weights the backend reads.</summary>
    public IEnumerable<Tensor> Tensors => [_w.PreNorm, _w.PostNorm, _w.Up, _w.UpBias, _w.Down, _w.DownBias];

    /// <summary>Returns the residual sum for <paramref name="x"/> <c>[rows, width]</c>.</summary>
    public Tensor Forward(IBackend backend, Tensor x)
    {
        long rows = x.ElementCount / x.Shape[x.Shape.Rank - 1];
        using Tensor normed = new(x.Shape, DType.F32);
        backend.RmsNorm(normed, x, _w.PreNorm, _eps);
        using Tensor hidden = new(new TensorShape(rows, _hidden), DType.F32);
        backend.Linear(hidden, normed, _w.Up, _w.UpBias);
        backend.Gelu(hidden, hidden);
        using Tensor down = new(x.Shape, DType.F32);
        backend.Linear(down, hidden, _w.Down, _w.DownBias);
        Tensor result = new(x.Shape, DType.F32);
        try
        {
            backend.RmsNormAdd(result, x, down, _w.PostNorm, _eps);
            return result;
        }
        catch
        {
            result.Dispose();
            throw;
        }
    }
}
