using HartsyInference.Core.Tensors;

namespace HartsyInference.Core.Backends.Contracts;

/// <summary>Checks nonempty geometry and byte spans for contiguous, fixed-width operands before accessing storage.</summary>
internal static class ContiguousTensorContract
{
    internal static void Validate(Tensor tensor, string parameterName, string operation)
    {
        if (tensor.Shape.Rank <= 0)
            throw new ArgumentException($"{operation} tensors must have rank at least one.", parameterName);

        long elementCount = 1;
        try
        {
            for (int axis = 0; axis < tensor.Shape.Rank; axis++)
            {
                long dimension = tensor.Shape[axis];
                if (dimension <= 0)
                    throw new ArgumentOutOfRangeException(
                        parameterName, dimension, $"{operation} tensor axis {axis} must be positive.");
                elementCount = checked(elementCount * dimension);
            }
        }
        catch (OverflowException)
        {
            throw new ArgumentOutOfRangeException(
                parameterName, $"{operation} tensor geometry exceeds signed 64-bit indexing.");
        }

        if (tensor.ElementCount != elementCount)
            throw new ArgumentException(
                $"{operation} requires valid contiguous tensor geometry. Shape {tensor.Shape} reports "
                + $"{tensor.ElementCount} elements instead of {elementCount}.",
                parameterName);
        if (elementCount > long.MaxValue / tensor.DType.SizeInBytes)
            throw new ArgumentOutOfRangeException(
                parameterName, $"{operation} tensor byte span exceeds signed 64-bit addressable storage.");
    }
}
