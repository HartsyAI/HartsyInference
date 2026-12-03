using HartsyInference.Core.Tensors;
using HartsyInference.Core.Tensors.Quant;

namespace HartsyInference.LLM.Transformer.Quant;

/// <summary>One MXFP4-packed projection of a routed expert: its U8 packed weight <c>[out, in / 2]</c> and the recipe that carries its E8M0
/// scales, with <c>LogicalRows = out</c> and <c>LogicalCols = in</c>.</summary>
/// <param name="Packed">U8 <c>[out, in / 2]</c>.</param>
/// <param name="Recipe">The <see cref="QuantEncoding.Mxfp4E8M0"/> recipe over <paramref name="Packed"/>.</param>
public readonly record struct PackedMxfp4Projection(Tensor Packed, QuantRecipe Recipe)
{
    /// <summary>Wraps one checkpoint projection: <paramref name="packed"/> is U8 <c>[rows, cols / 2]</c> (two E2M1 values per byte, the low nibble the even column) and
    /// <paramref name="scale"/> U8 <c>[rows, cols / 32]</c> (one E8M0 scale per 32 columns), both kept exactly as the checkpoint stores them.</summary>
    /// <exception cref="InvalidDataException">A shape or dtype is not the one an MXFP4 projection of <paramref name="rows"/> x <paramref name="cols"/> has.</exception>
    public static PackedMxfp4Projection Create(Tensor packed, Tensor scale, long rows, long cols, string name)
    {
        ArgumentNullException.ThrowIfNull(packed);
        ArgumentNullException.ThrowIfNull(scale);
        if (cols % 32 != 0) throw new InvalidDataException($"{name}: {cols} columns is not a whole number of 32-column MXFP4 blocks.");
        if (packed.DType != DType.U8 || packed.ElementCount != rows * (cols / 2) || packed.Shape.Rank != 2 || packed.Shape[0] != rows)
            throw new InvalidDataException($"{name}: the packed bytes must be U8 [{rows}, {cols / 2}], got {packed.DType} {packed.Shape}.");
        if (scale.DType != DType.U8 || scale.ElementCount != rows * (cols / 32) || scale.Shape.Rank != 2 || scale.Shape[0] != rows)
            throw new InvalidDataException($"{name}: the scales must be U8 [{rows}, {cols / 32}], got {scale.DType} {scale.Shape}.");
        return new PackedMxfp4Projection(packed, new QuantRecipe
        {
            Encoding = QuantEncoding.Mxfp4E8M0, Geometry = new BlockGeometry(1, 32), ScaleDType = DType.U8,
            LogicalRows = rows, LogicalCols = cols, Scale = scale,
        });
    }
}

/// <summary>A routed expert with its up and down projections packed, and its gate projection when the expert is gated (<c>w1</c>, <c>w3</c> and <c>w2</c> in the checkpoint).</summary>
/// <param name="Gate">The gate projection, or null for an ungated expert (<see cref="MoeConfig.GatedRoutedExperts"/> false).</param>
/// <param name="Up">The up projection.</param>
/// <param name="Down">The down projection.</param>
public sealed record PackedMxfp4Expert(PackedMxfp4Projection? Gate, PackedMxfp4Projection Up, PackedMxfp4Projection Down);
