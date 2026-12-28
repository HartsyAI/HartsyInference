using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Latent;
using HartsyInference.Core.Numerics;
using HartsyInference.Core.Tensors;
using HartsyInference.Core.Tensors.Quant;
using HartsyInference.ModelAssets.CheckpointConverters.Utils;

namespace HartsyInference.ModelAssets.BlockScale;

/// <summary>Host dequantizer for FP8 E4M3 weights with F8E8M0 block scales: <c>w = e4m3(q) * 2^(scale - 127)</c> (DeepSeek-V4.1 dense and shared-expert weights).</summary>
public static unsafe class Fp8BlockE8M0Codec
{
    /// <summary>Packs host BF16 weights using the checkpoint's positive F32 power-of-two scale per 32 columns.</summary>
    public static void QuantizeBf16Rows(Tensor packed, Tensor exponents, Tensor weight, Tensor scales)
    {
        if (weight.DType != DType.BF16 || weight.Shape.Rank != 2 || packed.DType != DType.F8E4M3
            || packed.Shape != weight.Shape || weight.Device != DeviceKind.Cpu || packed.Device != DeviceKind.Cpu)
        {
            throw new ArgumentException("MXFP8 row packing requires matching rank-2 CPU BF16 and E4M3 tensors.");
        }

        int rows = checked((int)weight.Shape[0]);
        int columns = checked((int)weight.Shape[1]);
        int blocks = columns / 32;
        if (columns % 32 != 0 || scales.DType != DType.F32 || exponents.DType != DType.U8
            || scales.Shape != new TensorShape(rows, blocks) || exponents.Shape != scales.Shape
            || scales.Device != DeviceKind.Cpu || exponents.Device != DeviceKind.Cpu)
        {
            throw new ArgumentException("MXFP8 row packing requires matching F32 scales and U8 exponents with one value per 32 inputs.");
        }

        ReadOnlySpan<float> scaleValues = scales.AsReadOnlySpan<float>();
        foreach (float scale in scaleValues)
        {
            uint bits = BitConverter.SingleToUInt32Bits(scale);
            uint exponent = (bits >> 23) & 255;
            if ((bits & 0x807FFFFF) != 0 || exponent is 0 or 255)
                throw new InvalidDataException("MXFP8 scales must be normal positive powers of two.");
        }

        Span<byte> encoded = packed.AsSpan<byte>();
        Span<byte> encodedScales = exponents.AsSpan<byte>();
        ReadOnlySpan<ushort> bf16 = weight.AsReadOnlySpan<ushort>();
        for (int block = 0, offset = 0; block < scaleValues.Length; block++, offset += 32)
        {
            float scale = scaleValues[block];
            encodedScales[block] = (byte)(BitConverter.SingleToUInt32Bits(scale) >> 23);
            for (int i = offset; i < offset + 32; i++)
            {
                float value = BitConverter.Int32BitsToSingle(bf16[i] << 16);
                encoded[i] = LatentCodec.EncodeE4M3(value / scale);
            }
        }
    }

    /// <summary>Dequantizes <paramref name="rowCount"/> rows from <paramref name="rowOffset"/> to F32.</summary>
    /// <param name="packed">The recipe's whole <c>[LogicalRows, LogicalCols]</c> FP8 matrix, one byte per element.</param>
    /// <param name="recipe">Encoding <see cref="QuantEncoding.Fp8E4M3BlockE8M0"/> with a row-major E8M0 scale.</param>
    /// <param name="rowOffset">First row of the recipe to decode.</param>
    /// <param name="rowCount">Rows to decode.</param>
    /// <param name="dest">Receives <c>rowCount * LogicalCols</c> floats.</param>
    public static void DequantRows(ReadOnlySpan<byte> packed, QuantRecipe recipe, long rowOffset, long rowCount, Span<float> dest)
    {
        ArgumentNullException.ThrowIfNull(recipe);
        long scaleStride = BlockScaleCodecChecks.Validate(recipe, QuantEncoding.Fp8E4M3BlockE8M0, packed.Length, rowOffset, rowCount, dest.Length);
        if (rowCount == 0) return;

        long cols = recipe.LogicalCols;
        int blockRows = recipe.Geometry.BlockRows;
        int blockCols = recipe.Geometry.BlockCols;
        long scaleColOffset = recipe.ScaleColOffset;
        float[] e4m3 = CheckpointConvertUtils.E4M3Table;
        float[] e8m0 = E8M0Scale.Table;
        byte* scaleBase = (byte*)recipe.Scale!.DataPointer;

        fixed (byte* src = packed)
        fixed (float* dst = dest)
        {
            nint srcAddr = (nint)src, dstAddr = (nint)dst, scaleAddr = (nint)scaleBase;
            CpuParallel.For((int)rowCount, rowCount * cols * 2, r =>
            {
                long row = rowOffset + r;
                byte* rowSrc = (byte*)srcAddr + row * cols;
                float* rowDst = (float*)dstAddr + (long)r * cols;
                byte* rowScale = (byte*)scaleAddr + (row / blockRows) * scaleStride + scaleColOffset;
                for (long c0 = 0; c0 < cols; c0 += blockCols)
                {
                    float scale = e8m0[rowScale[c0 / blockCols]];
                    long end = Math.Min(c0 + blockCols, cols);
                    for (long c = c0; c < end; c++)
                        rowDst[c] = e4m3[rowSrc[c]] * scale;
                }
            });
        }
    }
}
