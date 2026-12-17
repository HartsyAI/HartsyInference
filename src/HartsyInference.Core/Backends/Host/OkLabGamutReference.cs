using HartsyInference.Core.Imaging;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Core.Backends.Host;

/// <summary>The executable form of <see cref="IBackend.ClipOkLabGamut"/>: the <see cref="IBackend"/> default and the oracle every kernel is
/// checked against.</summary>
public static class OkLabGamutReference
{
    /// <summary>Validates the operands and returns the pixels per channel plane.</summary>
    public static long Validate(Tensor output, Tensor input, in OkLabNormalization normalization)
    {
        ArgumentNullException.ThrowIfNull(output);
        ArgumentNullException.ThrowIfNull(input);
        if (input.DType != DType.F32 || output.DType != DType.F32)
            throw new NotSupportedException($"ClipOkLabGamut takes F32 tensors; got {input.DType} to {output.DType}.");
        if (!output.Shape.Equals(input.Shape))
            throw new ArgumentException($"The output {output.Shape} must have the input's shape {input.Shape}.", nameof(output));
        TensorShape shape = input.Shape;
        int channel = shape.Rank > 1 && shape[0] == 1 ? 1 : 0;
        if (shape.Rank < 2 || shape[channel] != 3 || input.ElementCount == 0)
            throw new ArgumentException($"ClipOkLabGamut takes planar pixels [3, ...] or [1, 3, ...]; got {shape}.", nameof(input));
        if (!(normalization.StdL > 0f))
            throw new ArgumentException("The normalization has no values; build it with the constructor.", nameof(normalization));
        if (output.HasOverlappingHostStorageWithoutSync(input))
            throw new ArgumentException("The output overlaps the input.", nameof(output));
        return input.ElementCount / 3;
    }

    public static void Apply(Tensor output, Tensor input, in OkLabNormalization normalization)
    {
        int pixels = checked((int)Validate(output, input, normalization));
        Span<float> planes = output.AsSpan<float>();
        input.AsReadOnlySpan<float>().CopyTo(planes);
        normalization.Denormalize(planes, pixels);
        OkLab.ClipToSrgbGamut(planes, pixels);
        normalization.Normalize(planes, pixels);
    }
}
