using System.Collections.Concurrent;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using HartsyInference.Core.Numerics;

namespace HartsyInference.Core.Tensors;

/// <summary>ComfyUI's <c>int8_tensorwise</c> weight format, with and without the <c>convrot</c> Hadamard rotation (comfy-kitchen <c>tensor/int8_utils.py</c> + <c>backends/eager/quantization.py</c>).</summary>
/// <remarks><para>The quantizer stores <c>W @ Hᵀ</c> row-quantized to int8 with a per-output-row scale, and expects the
/// consumer to rotate the activation by <c>H</c> per group at runtime: <c>(x·H)·(W·Hᵀ)ᵀ = x·H·H·Wᵀ = x·Wᵀ</c>, because
/// the normalized regular Hadamard is both symmetric and orthogonal. This type provides the un-rotating dequant for
/// backends and layers that cannot take the packed path, and the matrix itself for those that can.</para>
/// <para>Rotation runs as a radix-4 butterfly, not a matrix multiply. <c>H</c> is <c>kron(h4, …, h4)</c>, so applying
/// <c>h4</c> once along each of the <c>log₄(G)</c> digit axes is the same transform at <c>O(G·log₄G)</c> instead of
/// <c>O(G²)</c> — the difference between a 4 GFLOP and a 0.07 GFLOP pass over one 4096×4096 LTX 2.5 layer.</para></remarks>
public static unsafe class Int8ConvRotCodec
{

    /// <summary>Whether <paramref name="size"/> is a usable ConvRot group size (a power of four, at least 4).</summary>
    public static bool IsValidGroupSize(int size) => size >= 4 && (size & (size - 1)) == 0 && (size & 0x55555554) != 0;

    /// <summary>Rotates every contiguous <paramref name="groupSize"/>-wide group of <paramref name="values"/> by <c>H</c> in place.</summary>
    public static void ApplyRotationInPlace(Span<float> values, int groupSize)
    {
        ValidateGroupSize(groupSize);
        if (values.Length % groupSize != 0) throw new ArgumentException($"Length {values.Length} is not a multiple of ConvRot group size {groupSize}.", nameof(values));
        fixed (float* p = values)
        {
            ApplyRotation(p, values.Length, groupSize);
        }
    }

    /// <summary>The exact float32 product of an unrotated int8 weight and its per-row scale, for a layer whose input is float32: the reference
    /// runs those layers in float32, so its weight is <c>level * scale</c> in float32 with no BF16 step (quantization.py lines 28-29 cast to the
    /// input's dtype).</summary>
    public static Tensor DequantToF32Exact(Tensor weight, Tensor rowScale)
    {
        ArgumentNullException.ThrowIfNull(weight);
        ArgumentNullException.ThrowIfNull(rowScale);
        if (weight.DType != DType.I8 || weight.Shape.Rank != 2) throw new ArgumentException($"The weight must be I8 rank-2; got {weight.DType} {weight.Shape}.", nameof(weight));
        if (rowScale.DType != DType.F32) throw new ArgumentException($"The weight scale must be F32; got {rowScale.DType}.", nameof(rowScale));
        long outFeatures = weight.Shape[0], inFeatures = weight.Shape[1];
        if (rowScale.ElementCount != outFeatures && rowScale.ElementCount != 1)
            throw new ArgumentException($"The weight scale must hold {outFeatures} row scales or one per-tensor scale; got {rowScale.ElementCount}.", nameof(rowScale));
        Tensor result = new(new TensorShape(outFeatures, inFeatures), DType.F32);
        ReadOnlySpan<sbyte> source = weight.AsReadOnlySpan<sbyte>();
        ReadOnlySpan<float> scales = rowScale.AsReadOnlySpan<float>();
        Span<float> destination = result.AsSpan<float>();
        bool perTensor = rowScale.ElementCount == 1;
        for (long row = 0; row < outFeatures; row++)
        {
            float scale = perTensor ? scales[0] : scales[(int)row];
            for (long column = 0; column < inFeatures; column++)
                destination[(int)(row * inFeatures + column)] = source[(int)(row * inFeatures + column)] * scale;
        }
        return result;
    }

    /// <summary>Dequantizes an int8 weight <c>[out, in]</c> and un-rotates it, producing the BF16 <c>[out, in]</c> <c>IBackend.Linear</c> consumes.</summary>
    /// <param name="rowScale">F32, one scale per output row; a single element is broadcast as a per-tensor scale.</param>
    /// <param name="convRotGroupSize">0 for a weight quantized without rotation.</param>
    /// <param name="referenceRounding">When true, dequantize as the reference's bf16 <c>QuantizedLinear.forward</c> does (LongCat-Video @ 58eb336,
    /// quantization.py lines 27-31): the scale rounds to BF16, the product of the level and that scale rounds to nearest-even. Unrotated only.</param>
    public static Tensor DequantToBf16(Tensor weight, Tensor rowScale, int convRotGroupSize, bool referenceRounding = false) =>
        DequantToBf16(weight, rowScale, convRotGroupSize, referenceRounding, scaleAfterRotation: false);

    /// <summary>For exact integer grids rotate before applying the full-precision scale and rounding to nearest even.</summary>
    internal static Tensor DequantToBf16(Tensor weight, Tensor rowScale, int convRotGroupSize, bool referenceRounding, bool scaleAfterRotation)
    {
        if (referenceRounding && convRotGroupSize != 0)
            throw new ArgumentException("The reference rounding is defined for unrotated weights only.", nameof(convRotGroupSize));
        ArgumentNullException.ThrowIfNull(weight);
        ArgumentNullException.ThrowIfNull(rowScale);
        if (weight.DType != DType.I8 || weight.Shape.Rank != 2) throw new ArgumentException($"ConvRot weight must be I8 rank-2; got {weight.DType} {weight.Shape}.", nameof(weight));
        if (rowScale.DType != DType.F32) throw new ArgumentException($"ConvRot weight scale must be F32; got {rowScale.DType}.", nameof(rowScale));

        long outFeatures = weight.Shape[0];
        long inFeatures = weight.Shape[1];
        if (rowScale.ElementCount != outFeatures && rowScale.ElementCount != 1)
        {
            throw new ArgumentException($"ConvRot weight scale must hold {outFeatures} row scales or a single per-tensor scale; got {rowScale.ElementCount}.", nameof(rowScale));
        }
        if (convRotGroupSize > 0)
        {
            ValidateGroupSize(convRotGroupSize);
            if (inFeatures % convRotGroupSize != 0) throw new ArgumentException($"ConvRot group size {convRotGroupSize} does not divide in_features {inFeatures}.", nameof(convRotGroupSize));
        }

        Tensor result = new Tensor(new TensorShape(outFeatures, inFeatures), DType.BF16);
        sbyte* source = (sbyte*)weight.DataPointer;
        float* scales = (float*)rowScale.DataPointer;
        bool perTensor = rowScale.ElementCount == 1;
        ushort* destination = (ushort*)result.DataPointer;

        CpuParallel.For((int)outFeatures, outFeatures * inFeatures * 4, row =>
        {
            float scale = perTensor ? scales[0] : scales[row];
            if (Avx2.IsSupported && scaleAfterRotation && convRotGroupSize == 256 && float.IsFinite(scale))
            {
                Rotate256(source + row * inFeatures, destination + row * inFeatures, inFeatures, scale);
                return;
            }
            float[] scratch = ArrayPool<float>.Shared.Rent((int)inFeatures);
            try
            {
                sbyte* sourceRow = source + row * inFeatures;
                if (referenceRounding)
                {
                    // The level is exact in BF16; the scale rounds to BF16; the product (exact in F32) rounds to nearest-even.
                    float scaleBf16 = BFloat16Bits.ToFloat(BFloat16Bits.FromFloat(scale));
                    ushort* refRow = destination + row * inFeatures;
                    for (long column = 0; column < inFeatures; column++)
                    {
                        refRow[column] = BFloat16Bits.FromFloat(sourceRow[column] * scaleBf16);
                    }
                    return;
                }
                for (long column = 0; column < inFeatures; column++)
                {
                    scratch[column] = scaleAfterRotation ? sourceRow[column] : sourceRow[column] * scale;
                }
                if (convRotGroupSize > 0)
                {
                    fixed (float* p = scratch)
                    {
                        ApplyRotation(p, (int)inFeatures, convRotGroupSize);
                    }
                }
                ushort* destinationRow = destination + row * inFeatures;
                for (long column = 0; column < inFeatures; column++)
                {
                    destinationRow[column] = scaleAfterRotation
                        ? BFloat16Bits.FromFloat(scratch[column] * scale)
                        : TensorCasts.F32ToBf16Bits(scratch[column]);
                }
            }
            finally
            {
                ArrayPool<float>.Shared.Return(scratch);
            }
        });
        return result;
    }

    /// <summary>For integer grids the four radix-4 stages are exact. Defer the four halvings until conversion.
    /// Each final coefficient is a signed sum of 256 bytes, with 136 positive and 120 negative terms,
    /// so even inputs containing -128 fit in a signed short.</summary>
    private static void Rotate256(sbyte* source, ushort* destination, long count, float scale)
    {
        Vector256<short>* tile = stackalloc Vector256<short>[16];
        for (long start = 0; start < count; start += 256)
        {
            // Each radix-4 output adds its adjacent pair and the difference of the opposite pair.
            for (int i = 0; i < 16; i++)
            {
                Vector256<short> x = Avx2.ConvertToVector256Int16(source + start + i * 16);
                Vector256<short> y = Avx2.ShuffleHigh(Avx2.ShuffleLow(x, 0xB1), 0xB1);
                x = x + y + Avx2.ShuffleHigh(Avx2.ShuffleLow(x - y, 0x4E), 0x4E);
                y = Avx2.Permute4x64(x.AsInt64(), 0xB1).AsInt16();
                tile[i] = x + y + Avx2.Permute4x64((x - y).AsInt64(), 0x4E).AsInt16();
            }

            for (int stride = 1; stride <= 4; stride *= 4)
            {
                for (int block = 0; block < 16; block += 4 * stride)
                {
                    for (int i = block; i < block + stride; i++)
                    {
                        Vector256<short> a = tile[i], b = tile[i + stride], c = tile[i + 2 * stride], d = tile[i + 3 * stride];
                        tile[i] = (a + b) + (c - d);
                        tile[i + stride] = (a + b) - (c - d);
                        tile[i + 2 * stride] = (c + d) + (a - b);
                        tile[i + 3 * stride] = (c + d) - (a - b);
                    }
                }
            }

            for (int i = 0; i < 16; i++)
            {
                (Vector256<int> low, Vector256<int> high) = Vector256.Widen(tile[i]);
                Vector256.Narrow(Round(low, scale), Round(high, scale)).Store(destination + start + i * 16);
            }
        }

        // Finite scales and bounded integer inputs cannot produce NaN. Match BFloat16Bits.FromFloat ties.
        static Vector256<uint> Round(Vector256<int> values, float scale)
        {
            Vector256<uint> bits = (Vector256.ConvertToSingle(values) * (1f / 16) * scale).AsUInt32();
            return (bits + Vector256.Create(0x7FFFu) + ((bits >> 16) & Vector256.Create(1u))) >> 16;
        }
    }

    /// <summary>The inverse of <see cref="DequantToBf16"/>: re-rotates F32 rows into ConvRot storage order and row-quantizes them to I8 against a freshly recomputed <c>absmax/127</c> scale, returning the packed weight and its per-row scale.</summary>
    /// <remarks><para>The scale is recomputed, never carried. Whatever moved the rows — a merged LoRA delta, an
    /// offline quantization pass — moves each row's absmax with them, and requantizing against the old scale clips
    /// every value that was pushed past it.</para>
    /// <para>The result's scale is always per-row, even where the source was per-tensor; every consumer already
    /// accepts that, and a single scale cannot express what re-quantization produces. Both returned tensors are the
    /// caller's to dispose. <paramref name="values"/> is CONSUMED: the rotation runs in place.</para></remarks>
    /// <param name="values">F32 <c>[out, in]</c>, un-rotated. Mutated in place.</param>
    /// <param name="convRotGroupSize">0 for a weight quantized without rotation.</param>
    public static (Tensor Weight, Tensor RowScale) QuantizeFromF32(Tensor values, int convRotGroupSize)
    {
        ArgumentNullException.ThrowIfNull(values);
        if (values.DType != DType.F32 || values.Shape.Rank != 2)
            throw new ArgumentException($"ConvRot source must be F32 rank-2; got {values.DType} {values.Shape}.", nameof(values));
        long rows = values.Shape[0];
        long columns = values.Shape[1];
        if (convRotGroupSize > 0)
        {
            ValidateGroupSize(convRotGroupSize);
            if (columns % convRotGroupSize != 0)
                throw new ArgumentException($"ConvRot group size {convRotGroupSize} does not divide in_features {columns}.", nameof(convRotGroupSize));
        }

        Tensor quantized = new Tensor(new TensorShape(rows, columns), DType.I8);
        Tensor rowScale = new Tensor(new TensorShape(rows), DType.F32);
        try
        {
            float* source = (float*)values.DataPointer;
            sbyte* destination = (sbyte*)quantized.DataPointer;
            float* scales = (float*)rowScale.DataPointer;
            CpuParallel.For((int)rows, rows * columns * 4, row =>
            {
                Span<float> rowSpan = new Span<float>(source + row * columns, (int)columns);
                if (convRotGroupSize > 0)
                {
                    // H is symmetric and orthogonal, so the same rotation that un-packed the weight re-packs it.
                    ApplyRotationInPlace(rowSpan, convRotGroupSize);
                }
                float absmax = 0f;
                foreach (float value in rowSpan)
                {
                    absmax = MathF.Max(absmax, MathF.Abs(value));
                }
                float scale = absmax > 0f ? absmax / 127f : 1.0f;
                scales[row] = scale;
                sbyte* destinationRow = destination + row * columns;
                for (int column = 0; column < (int)columns; column++)
                {
                    destinationRow[column] = (sbyte)Math.Clamp((int)MathF.Round(rowSpan[column] / scale), -127, 127);
                }
            });
            return (quantized, rowScale);
        }
        catch
        {
            rowScale.Dispose();
            quantized.Dispose();
            throw;
        }
    }

    /// <summary>Radix-4 butterfly over each contiguous group, equivalent to <c>v @ H</c>.</summary>
    /// <remarks>Each stage applies the 4×4 seed along one digit axis. With
    /// <c>h4 = [[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]]</c> every output is the group sum minus twice the
    /// mirrored input, and the 1/2 per stage accumulates to the 1/√G normalization.</remarks>
    private static void ApplyRotation(float* values, int count, int groupSize)
    {
        for (int groupStart = 0; groupStart < count; groupStart += groupSize)
        {
            float* group = values + groupStart;
            for (int stride = 1; stride < groupSize; stride *= 4)
            {
                int span = stride * 4;
                for (int blockStart = 0; blockStart < groupSize; blockStart += span)
                {
                    // All strides after the first are multiples of four. Keep scalar addition order.
                    if (Vector128.IsHardwareAccelerated && stride >= 4)
                    {
                        for (int i = 0; i < stride; i += 4)
                        {
                            float* p = group + blockStart + i;
                            Vector128<float> x = Vector128.Load(p);
                            Vector128<float> y = Vector128.Load(p + stride);
                            Vector128<float> z = Vector128.Load(p + 2 * stride);
                            Vector128<float> w = Vector128.Load(p + 3 * stride);
                            Vector128<float> total = x + y + z + w;
                            ((total - w * 2f) * 0.5f).Store(p);
                            ((total - z * 2f) * 0.5f).Store(p + stride);
                            ((total - y * 2f) * 0.5f).Store(p + 2 * stride);
                            ((total - x * 2f) * 0.5f).Store(p + 3 * stride);
                        }
                        continue;
                    }
                    for (int lane = 0; lane < stride; lane++)
                    {
                        float* a = group + blockStart + lane;
                        float v0 = a[0], v1 = a[stride], v2 = a[2 * stride], v3 = a[3 * stride];
                        float sum = v0 + v1 + v2 + v3;
                        a[0] = 0.5f * (sum - 2.0f * v3);
                        a[stride] = 0.5f * (sum - 2.0f * v2);
                        a[2 * stride] = 0.5f * (sum - 2.0f * v1);
                        a[3 * stride] = 0.5f * (sum - 2.0f * v0);
                    }
                }
            }
        }
    }

    private static void ValidateGroupSize(int size)
    {
        if (!IsValidGroupSize(size)) throw new ArgumentOutOfRangeException(nameof(size), size, "ConvRot group size must be a power of four (4, 16, 64, 256, …).");
    }

}
