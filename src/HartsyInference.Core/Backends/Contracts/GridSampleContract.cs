using HartsyInference.Core.Backends.Layout;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Core.Backends.Contracts;

/// <summary>The exact contract of <see cref="IBackend.GridSample2D"/>: F32 <c>[N, C, H, W]</c> input, <c>[N, Ho, Wo, 2]</c> grid of
/// <c>(x, y)</c>, optional <c>[N, Ho, Wo]</c> weights and <c>[N, C, Ho, Wo]</c> output, none sharing storage with the output.</summary>
public static class GridSampleContract
{
    public static GridSampleGeometry Validate(Tensor output, Tensor input, Tensor grid, Tensor? weights, in GridSampleSpec spec)
    {
        ArgumentNullException.ThrowIfNull(output);
        ArgumentNullException.ThrowIfNull(input);
        ArgumentNullException.ThrowIfNull(grid);
        if (output.DType != DType.F32 || input.DType != DType.F32 || grid.DType != DType.F32 || weights is not null && weights.DType != DType.F32)
            throw new NotSupportedException($"GridSample2D takes F32 tensors; got input {input.DType}, grid {grid.DType}, weights {weights?.DType}, output {output.DType}.");
        if (!Enum.IsDefined(spec.Coordinates) || !Enum.IsDefined(spec.Padding))
            throw new ArgumentOutOfRangeException(nameof(spec), spec, "GridSample2D got an undefined coordinate or padding mode.");
        if (input.Shape.Rank != 4 || output.Shape.Rank != 4 || grid.Shape.Rank != 4 || grid.Shape[3] != 2)
            throw new ArgumentException($"GridSample2D takes [N,C,H,W] input and output and a [N,Ho,Wo,2] grid; got {input.Shape}, {output.Shape} and {grid.Shape}.", nameof(input));
        if (output.Shape[0] != input.Shape[0] || grid.Shape[0] != input.Shape[0] || output.Shape[1] != input.Shape[1]
            || output.Shape[2] != grid.Shape[1] || output.Shape[3] != grid.Shape[2])
            throw new ArgumentException($"GridSample2D output {output.Shape} does not match input {input.Shape} sampled at grid {grid.Shape}.", nameof(output));
        if (weights is not null && weights.ElementCount != grid.ElementCount / 2)
            throw new ArgumentException($"GridSample2D weights {weights.Shape} must hold one value per grid position ({grid.ElementCount / 2}).", nameof(weights));
        if (output.HasOverlappingHostStorageWithoutSync(input) || output.HasOverlappingHostStorageWithoutSync(grid)
            || weights is not null && output.HasOverlappingHostStorageWithoutSync(weights))
            throw new ArgumentException("GridSample2D output storage must not overlap an input.", nameof(output));
        return new GridSampleGeometry(checked((int)input.Shape[0]), checked((int)input.Shape[1]), checked((int)input.Shape[2]), checked((int)input.Shape[3]),
            checked((int)output.Shape[2]), checked((int)output.Shape[3]));
    }
}
