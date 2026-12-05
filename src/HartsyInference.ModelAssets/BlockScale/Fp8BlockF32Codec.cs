using HartsyInference.Core.Numerics;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.CheckpointConverters.Utils;

namespace HartsyInference.ModelAssets.BlockScale;

/// <summary>Host dequantizer for FP8 E4M3 weights with F32 block scales, the DeepSeek-V3 / Qwen <c>fp8</c> layout that Fish Audio's
/// <c>bsgemm-moe</c> experts also use: <c>w[r, c] = e4m3(q[r, c]) * weight_scale_inv[r / blockRows, c / blockCols]</c>, the scale
/// grid <c>[ceil(rows / blockRows), ceil(cols / blockCols)]</c>.</summary>
public static unsafe class Fp8BlockF32Codec
{
    /// <summary>The block edge of every checkpoint this layout is known in.</summary>
    public const int DefaultBlock = 128;

    /// <summary>The F32 value of one E4M3 code (sign bit, 4 exponent bits, 3 mantissa bits; <c>0x7F</c> and <c>0xFF</c> are NaN).</summary>
    public static float E4M3Value(byte code) => CheckpointConvertUtils.E4M3Table[code];

    /// <summary>Dequantizes <paramref name="weight"/> (<c>[rows, cols]</c> F8E4M3) with <paramref name="scaleInv"/> (F32 or BF16 scale grid)
    /// into a new F32 tensor the caller owns.</summary>
    public static Tensor Dequantize(Tensor weight, Tensor scaleInv, int blockRows = DefaultBlock, int blockCols = DefaultBlock)
    {
        ArgumentNullException.ThrowIfNull(weight);
        ArgumentNullException.ThrowIfNull(scaleInv);
        if (weight.DType != DType.F8E4M3 || weight.Shape.Rank != 2)
        {
            throw new ArgumentException($"A block-FP8 weight is a rank-2 F8_E4M3 tensor, not {weight.Shape} {weight.DType.Name}.", nameof(weight));
        }
        long rows = weight.Shape[0], cols = weight.Shape[1];
        CheckScaleGrid(rows, cols, scaleInv.Shape, blockRows, blockCols, nameof(scaleInv));
        Tensor scales = scaleInv.DType == DType.F32 ? scaleInv : scaleInv.CastTo(DType.F32);
        Tensor output = new(new TensorShape(rows, cols), DType.F32);
        try
        {
            Dequantize(weight.AsReadOnlySpan<byte>(), rows, cols, scales.AsReadOnlySpan<float>(), blockRows, blockCols, output.AsSpan<float>());
            return output;
        }
        catch
        {
            output.Dispose();
            throw;
        }
        finally
        {
            if (!ReferenceEquals(scales, scaleInv)) scales.Dispose();
        }
    }

    /// <summary>The span form of <see cref="Dequantize(Tensor, Tensor, int, int)"/>: <paramref name="packed"/> is the whole
    /// <c>[rows, cols]</c> E4M3 matrix, one byte per element, <paramref name="scaleGrid"/> the F32 row-major scale grid, and
    /// <paramref name="dest"/> receives <c>rows * cols</c> floats. Host callers that hold bytes (the safetensors reader) use this form.</summary>
    public static void Dequantize(ReadOnlySpan<byte> packed, long rows, long cols, ReadOnlySpan<float> scaleGrid, int blockRows, int blockCols, Span<float> dest)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(rows);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(cols);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(blockRows);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(blockCols);
        if (packed.Length != rows * cols) throw new ArgumentException($"A [{rows}, {cols}] E4M3 matrix is {rows * cols} bytes, not {packed.Length}.", nameof(packed));
        if (dest.Length != rows * cols) throw new ArgumentException($"A [{rows}, {cols}] matrix needs {rows * cols} floats, not {dest.Length}.", nameof(dest));
        long gridCols = (cols + blockCols - 1) / blockCols;
        long gridRows = (rows + blockRows - 1) / blockRows;
        if (scaleGrid.Length != gridRows * gridCols)
            throw new ArgumentException($"A [{rows}, {cols}] FP8 weight with {blockRows}x{blockCols} blocks needs a [{gridRows}, {gridCols}] scale grid, not {scaleGrid.Length} values.", nameof(scaleGrid));
        if (rows == 0) return;

        float[] e4m3 = CheckpointConvertUtils.E4M3Table;
        fixed (byte* src = packed)
        fixed (float* scale = scaleGrid)
        fixed (float* dst = dest)
        {
            nint srcAddr = (nint)src, dstAddr = (nint)dst, scaleAddr = (nint)scale;
            CpuParallel.For((int)rows, rows * cols * 2, r =>
            {
                byte* rowSrc = (byte*)srcAddr + r * cols;
                float* rowDst = (float*)dstAddr + r * cols;
                float* rowScale = (float*)scaleAddr + (r / blockRows) * gridCols;
                for (long c0 = 0, block = 0; c0 < cols; c0 += blockCols, block++)
                {
                    float s = rowScale[block];
                    long end = Math.Min(c0 + blockCols, cols);
                    for (long c = c0; c < end; c++) rowDst[c] = e4m3[rowSrc[c]] * s;
                }
            });
        }
    }

    /// <summary>Checks that a scale grid has the shape a <paramref name="rows"/> x <paramref name="cols"/> weight with these blocks needs.</summary>
    public static void CheckScaleGrid(long rows, long cols, TensorShape scale, int blockRows, int blockCols, string paramName)
    {
        long gridRows = (rows + blockRows - 1) / blockRows, gridCols = (cols + blockCols - 1) / blockCols;
        if (scale.Rank != 2 || scale[0] != gridRows || scale[1] != gridCols)
        {
            throw new ArgumentException(
                $"A [{rows}, {cols}] FP8 weight with {blockRows}x{blockCols} blocks needs a [{gridRows}, {gridCols}] scale, not {scale}.",
                paramName);
        }
    }
}
