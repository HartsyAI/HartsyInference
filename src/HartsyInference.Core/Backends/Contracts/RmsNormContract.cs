using HartsyInference.Core.Tensors;

namespace HartsyInference.Core.Backends.Contracts;

/// <summary>Checks the extents used by the last-axis RMSNorm kernels before any operand is read or written.</summary>
internal static class RmsNormContract
{
    internal static void Validate(Tensor output, Tensor input, Tensor weight)
    {
        if (input.Shape.Rank == 0)
            throw new ArgumentException("RMSNorm requires a last dimension.", nameof(input));
        long width = input.Shape[input.Shape.Rank - 1];
        if (width <= 0 || width > int.MaxValue || input.ElementCount <= 0 || input.ElementCount > width * int.MaxValue)
            throw new ArgumentException($"Unsupported RMSNorm input shape {input.Shape}.", nameof(input));
        if (weight.ElementCount != width)
            throw new ArgumentException($"RMSNorm needs {width} weights, got {weight.ElementCount}.", nameof(weight));
        if (output.ElementCount != input.ElementCount)
            throw new ArgumentException("RMSNorm input and output element counts must match.", nameof(output));
    }

    internal static void ValidateResidual(Tensor residOut, Tensor normOut, Tensor a, Tensor b, Tensor weight)
    {
        Validate(normOut, residOut, weight);
        if (a.ElementCount != residOut.ElementCount || b.ElementCount != residOut.ElementCount)
            throw new ArgumentException("RMSNorm residual inputs and output must have the same element count.");
    }

    internal static void ValidateNormAdd(Tensor output, Tensor a, Tensor b, Tensor weight)
    {
        Validate(output, b, weight);
        if (a.ElementCount != b.ElementCount)
            throw new ArgumentException("RMSNorm residual inputs must have the same element count.", nameof(a));
    }
}
