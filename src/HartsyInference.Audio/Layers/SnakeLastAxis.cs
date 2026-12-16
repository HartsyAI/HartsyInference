using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Layers;

/// <summary>The activation <c>x + sin²(alpha · x) / beta</c> with one alpha and one beta for each element of the last axis, for spectral
/// models whose parameters belong to frequency bins. <see cref="IBackend.Snake"/> itself has them on the channel axis of
/// <c>[batch, channels, time]</c>.</summary>
internal static class SnakeLastAxis
{
    /// <summary>What <see cref="IBackend.Snake"/> adds to beta before it divides.</summary>
    private const double BackendEpsilon = 1e-8;

    /// <summary>Applies it to F32 <paramref name="x"/> of any shape. The caller owns the result and keeps <paramref name="x"/>.</summary>
    public static Tensor Apply(IBackend backend, Tensor x, Tensor alpha, Tensor beta)
    {
        Require(x, alpha, beta);
        using Tensor copy = new(x.Shape, DType.F32);
        backend.Scale(copy, x, 1f);
        return Consume(backend, copy, alpha, beta);
    }

    /// <summary><see cref="Apply"/> without the copy: <paramref name="x"/> gives up its buffer, unless an operand is refused.</summary>
    public static Tensor Consume(IBackend backend, Tensor x, Tensor alpha, Tensor beta)
    {
        Require(x, alpha, beta);
        TensorShape shape = x.Shape;
        long width = shape[shape.Rank - 1];
        // Every row is a batch entry of one time step, so the last axis is the op's channel axis.
        TensorShape flat = new(x.ElementCount / width, width, 1);
        using Tensor input = x.IntoShape(flat);
        Tensor output = new(flat, DType.F32);
        try
        {
            backend.Snake(output, input, alpha, beta);
            return output.IntoShape(shape);
        }
        catch
        {
            output.Dispose();
            throw;
        }
    }

    /// <summary>The beta for a checkpoint that stores <c>1 / beta</c>, less what the backend adds to it. The caller owns the result.</summary>
    public static Tensor BetaFromInverse(Tensor inverse)
    {
        if (inverse.DType != DType.F32) throw new NotSupportedException($"An inverse beta is F32, not {inverse.DType.Name}.");
        Tensor beta = new(inverse.Shape, DType.F32);
        ReadOnlySpan<float> from = inverse.AsReadOnlySpan<float>();
        Span<float> to = beta.AsSpan<float>();
        for (int i = 0; i < from.Length; i++) to[i] = (float)(1.0 / from[i] - BackendEpsilon);
        return beta;
    }

    /// <summary>The GPU kernels read alpha and beta by the width of the input without a check of their own.</summary>
    private static void Require(Tensor x, Tensor alpha, Tensor beta)
    {
        if (x.DType != DType.F32 || alpha.DType != DType.F32 || beta.DType != DType.F32)
            throw new NotSupportedException($"Snake takes F32, not {x.DType.Name} with {alpha.DType.Name} and {beta.DType.Name}.");
        long width = x.Shape[x.Shape.Rank - 1];
        if (alpha.ElementCount != width || beta.ElementCount != width)
            throw new ArgumentException($"{alpha.ElementCount} alphas and {beta.ElementCount} betas do not fit a last axis of {width}.");
    }
}
