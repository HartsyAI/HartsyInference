using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using HartsyInference.Core.Numerics;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.Gguf.Codecs;

namespace HartsyInference.LLM.Inkling2;

/// <summary>Projects an IQ4_NL expert directly from its mapped blocks using the CPU F32 linear reduction order.</summary>
internal static unsafe class Inkling2Iq4Nl
{
    private const int BlockSize = 32, BlockBytes = 18;
    private static readonly float[] Scales = HalfScales();

    /// <summary>The ordinary widening path handles other instruction sets.</summary>
    internal static bool Supported => Avx2.IsSupported && Fma.IsSupported;

    /// <summary>Multiplies contiguous F32 token rows by a packed [out, in] matrix without a widened copy.</summary>
    internal static void Project(Tensor output, Tensor input, Tensor weight)
    {
        if (!Supported) throw new PlatformNotSupportedException("IQ4_NL projection requires AVX2 and FMA.");
        if (weight.DType != DType.IQ4_NL || weight.Shape.Rank != 2 || weight.Shape[1] % BlockSize != 0 ||
            input.DType != DType.F32 || output.DType != DType.F32 || input.Shape.Rank < 1 || output.Shape.Rank < 1 ||
            input.Shape[input.Shape.Rank - 1] != weight.Shape[1] || output.Shape[output.Shape.Rank - 1] != weight.Shape[0])
            throw new ArgumentException("Expected F32 token rows and an IQ4_NL matrix with whole blocks per row.");
        int width = checked((int)weight.Shape[1]), columns = checked((int)weight.Shape[0]);
        if (width < 1 || columns < 1 || input.ElementCount / width != output.ElementCount / columns)
            throw new ArgumentException("IQ4_NL projection dimensions do not match.");
        int rows = checked((int)(input.ElementCount / width));
        output.AsSpan<float>().Clear();
        fixed (float* x = input.AsReadOnlySpan<float>(), y = output.AsSpan<float>())
        fixed (byte* w = weight.AsReadOnlySpan<byte>())
        {
            CpuParallel.ForRanges(columns, 64, (long)rows * width, (X: (nint)x, Y: (nint)y, W: (nint)w, rows, columns, width),
                static (start, count, job) => ProjectColumns((float*)job.X, (float*)job.Y, (byte*)job.W, job.rows,
                    job.columns, job.width, (int)start, (int)count));
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ProjectColumns(float* x, float* y, byte* w, int rows, int columns, int width, int start, int count)
    {
        Vector128<byte> table = Vector128.LoadUnsafe(ref MemoryMarshal.GetReference(Codec_IQ4_NL.Codebook)).AsByte();
        Vector128<byte> mask = Vector128.Create((byte)15);
        byte* block = w + (long)start * (width / BlockSize) * BlockBytes;
        for (int j = start; j < start + count; j++)
        {
            for (int k = 0; k < width; k += BlockSize, block += BlockBytes)
            {
                Vector256<float> scale = Vector256.Create(Scales[Unsafe.ReadUnaligned<ushort>(block)]);
                Vector128<byte> codes = Sse2.LoadVector128(block + 2);
                Vector128<byte> low = Ssse3.Shuffle(table, Sse2.And(codes, mask));
                Vector128<byte> high = Ssse3.Shuffle(table, Sse2.And(Sse2.ShiftRightLogical(codes.AsUInt16(), 4).AsByte(), mask));
                Vector256<float> a = Expand(low, scale);
                Vector256<float> b = Expand(Sse2.ShiftRightLogical128BitLane(low, 8), scale);
                Vector256<float> c = Expand(high, scale);
                Vector256<float> d = Expand(Sse2.ShiftRightLogical128BitLane(high, 8), scale);
                for (int i = 0; i < rows; i++)
                {
                    float* token = x + (long)i * width + k;
                    Vector256<float> dot = Fma.MultiplyAdd(Avx.LoadVector256(token), a, Vector256<float>.Zero);
                    dot = Fma.MultiplyAdd(Avx.LoadVector256(token + 8), b, dot);
                    dot = Fma.MultiplyAdd(Avx.LoadVector256(token + 16), c, dot);
                    dot = Fma.MultiplyAdd(Avx.LoadVector256(token + 24), d, dot);
                    // Match MatMulKernels.LinearTransB's 32-element tiles and its 4, 2, 1 reduction.
                    Vector128<float> halves = Sse.Add(dot.GetLower(), dot.GetUpper());
                    Vector128<float> pairs = Sse.Add(halves, Sse.MoveHighToLow(halves, halves));
                    y[(long)i * columns + j] += Sse.AddScalar(pairs, Sse.Shuffle(pairs, pairs, 1)).ToScalar();
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> Expand(Vector128<byte> values, Vector256<float> scale) =>
        Avx.Multiply(scale, Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(values.AsSByte())));

    // Packed scales repeat across blocks. Convert every binary16 bit pattern once.
    private static float[] HalfScales()
    {
        float[] table = new float[1 << 16];
        for (int i = 0; i < table.Length; i++) table[i] = (float)BitConverter.UInt16BitsToHalf((ushort)i);
        return table;
    }
}
