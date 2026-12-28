using HartsyInference.Core.Backends.Latent;
using HartsyInference.Core.Tensors;
using HartsyInference.Core.Tensors.Quant;

namespace HartsyInference.Core.Backends;

/// <summary>Routes a linear on an FP8 E4M3 weight that carries its F32 block-scale grid (<see cref="QuantWeightInfo.Fp8BlockScaleInv"/>) to
/// <see cref="IBackend.Fp8BlockLinear"/>. Each backend's <see cref="IBackend.Linear"/> calls this first, so every model that loads such a
/// checkpoint shares one branch, whichever projection calls it.</summary>
public static class Fp8BlockDispatch
{
    /// <summary>Explicit CPU path for MXFP8 checkpoints whose E8M0 scale bytes are in logical row order.</summary>
    public const string RowMajorMxfp8 = "mxfp8_row_major";

    /// <summary>Runs the linear as an FP8 block-scaled GEMM and returns true, or returns false when <paramref name="weight"/> carries no block-scale grid.</summary>
    public static bool TryLinear(IBackend backend, Tensor output, Tensor input, Tensor weight, Tensor? bias)
    {
        ArgumentNullException.ThrowIfNull(backend);
        QuantWeightInfo? quant = weight.QuantInfo;
        if (quant?.Format == RowMajorMxfp8)
        {
            LinearRowMajor(backend, output, input, weight, bias, quant);
            return true;
        }
        if (weight.DType != DType.F8E4M3 || quant?.Fp8BlockScaleInv is not { } scale) return false;
        // The block GEMM does not apply a low-rank adjunct, so refuse rather than drop it silently.
        if (weight.LowRankAdjunct is { IsActive: true })
            throw new NotSupportedException("A block-scaled FP8 weight cannot also carry an active low-rank adjunct; the FP8 linear does not apply it.");
        backend.Fp8BlockLinear(output, input, weight, scale, bias, quant.Fp8BlockSize, quant.Fp8BlockSize);
        return true;
    }

    // Widen one projection's scale grid on demand. Materializing every expert's grid at load would turn
    // one byte per block into four bytes across the entire bank, including experts never selected.
    private static void LinearRowMajor(IBackend backend, Tensor output, Tensor input, Tensor weight, Tensor? bias, QuantWeightInfo info)
    {
        if (backend.Device != DeviceKind.Cpu || weight.LowRankAdjunct is { IsActive: true } || !info.NativeGemmEligible)
            throw new NotSupportedException("Row-major MXFP8 requires a CPU block GEMM without a low-rank adjunct.");
        QuantRecipe? recipe = info.Recipe;
        if (weight.DType != DType.F8E4M3 || recipe?.Encoding != QuantEncoding.Fp8E4M3BlockE8M0
            || recipe.Geometry != new BlockGeometry(1, 32) || recipe.ScaleLayout != ScaleLayout.RowMajorBlocks
            || recipe.ScaleColOffset != 0 || recipe.LogicalCols % 32 != 0
            || weight.Shape != new TensorShape(recipe.LogicalRows, recipe.LogicalCols)
            || recipe.Scale is not { } bytes || bytes.DType != recipe.ScaleDType
            || (bytes.DType != DType.F8E8M0 && bytes.DType != DType.U8)
            || bytes.Shape != new TensorShape(recipe.LogicalRows, recipe.LogicalCols / 32))
            throw new ArgumentException("Row-major MXFP8 requires one E8M0 scale per 32 E4M3 elements of each row.", nameof(weight));

        using Tensor grid = new(bytes.Shape, DType.F32);
        ReadOnlySpan<byte> packed = bytes.AsReadOnlySpan<byte>();
        Span<float> scales = grid.AsSpan<float>();
        for (int i = 0; i < packed.Length; i++)
            scales[i] = packed[i] == byte.MaxValue ? float.NaN : LatentCodec.DecodeUe8m0(packed[i]);
        backend.Fp8BlockLinear(output, input, weight, grid, bias, 1, 32);
    }
}
