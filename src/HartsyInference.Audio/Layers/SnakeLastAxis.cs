using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Layers;

/// <summary>The activation <c>x + sin²(alpha · x) / beta</c> with one alpha and one beta for each element of the last axis, for spectral models whose parameters belong to frequency
/// bins. <see cref="IBackend.Snake"/> itself has them on the channel axis of <c>[batch, channels, time]</c>.</summary>
internal static class SnakeLastAxis
{
    /// <summary>What <see cref="IBackend.Snake"/> adds to beta before it divides.</summary>
    private const double BackendEpsilon = 1e-8;

    /// <summary>Applies it to <paramref name="x"/> of any shape. The caller owns the result and keeps <paramref name="x"/>.</summary>
    public static Tensor Apply(IBackend backend, Tensor x, Tensor alpha, Tensor beta)
    {
        using Tensor copy = new(x.Shape, DType.F32);
        backend.Scale(copy, x, 1f);
        return Consume(backend, copy, alpha, beta);
    }

    /// <summary><see cref="Apply"/> without the copy: <paramref name="x"/> gives up its buffer.</summary>
    public static Tensor Consume(IBackend backend, Tensor x, Tensor alpha, Tensor beta)
    {
        TensorShape shape = x.Shape;
        long width = shape[shape.Rank - 1];
        // Every row is a batch entry of one time step, so the last axis is the op's channel axis.
        TensorShape flat = new(x.ElementCount / width, width, 1);
        using Tensor input = x.IntoShape(flat);
        Tensor output = new(flat, DType.F32);
        backend.Snake(output, input, alpha, beta);
        return output.IntoShape(shape);
    }

    /// <summary>The beta for a checkpoint that stores <c>1 / beta</c>, less what the backend adds to it. The caller owns the result.</summary>
    public static Tensor BetaFromInverse(Tensor inverse)
    {
        Tensor beta = new(inverse.Shape, DType.F32);
        ReadOnlySpan<float> from = inverse.AsReadOnlySpan<float>();
        Span<float> to = beta.AsSpan<float>();
        for (int i = 0; i < from.Length; i++) to[i] = (float)(1.0 / from[i] - BackendEpsilon);
        return beta;
    }
}
