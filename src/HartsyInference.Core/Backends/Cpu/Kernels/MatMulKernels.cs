using HartsyInference.Core.Numerics;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Core.Backends.Cpu.Kernels;

/// <summary>Provides matrix multiplication CPU compute kernels with SIMD-accelerated inner loops. Supports 2D GEMM and 3D batched matrix multiplication for F32 tensors.</summary>
public static class MatMulKernels
{
    internal const int TileSize = 32;

    // Held in a field so an inline call allocates no delegate by construction. The C# 11+ compiler also caches a
    // static method-group conversion, but the language permits that rather than requiring it.
    // VoiceFrontendAllocationTests is what checks the whole path allocates nothing.
    private static readonly unsafe Action<int, LinearTiles> LinearTileBody = LinearTile;

    /// <summary>Performs 2D general matrix multiplication: output[M,N] = a[M,K] @ b[K,N]. Uses a tiled approach with AVX2 vectorization for the inner accumulation loop. Both input matrices are expected in row-major layout.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static unsafe void MatMul(Tensor output, Tensor a, Tensor b)
    {
        CpuF32Operands.Require(nameof(MatMul), output, a, b, null);
        int M = (int)a.Shape[0];
        int K = (int)a.Shape[1];
        int N = (int)b.Shape[1];

        float* pA = (float*)a.DataPointer;
        float* pB = (float*)b.DataPointer;
        float* pOut = (float*)output.DataPointer;

        NativeMemory.Clear(pOut, (nuint)M * (nuint)N * sizeof(float));
        MultiplyInto(pOut, pA, pB, M, N, K, N);
    }

    /// <summary>Accumulate into a pre-cleared slice of a row-major output. A convolution
    /// window has contiguous input columns but a full image between output channels.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static unsafe void MultiplyInto(float* pOut, float* pA, float* pB, int M, int N, int K, long outputStride)
    {
        // Tiled GEMM, fanned out over (row tile x column tile). Every (i, j) belongs to exactly one such pair,
        // so the split is race-free; the K tiles stay inside a task because they accumulate into the same
        // element. Splitting on both axes rather than on rows alone is what keeps a single-row call — an LLM
        // decoding one token, or a 1x1 convolution routed here by Conv2D — from running on one core.
        int iTiles = (M + TileSize - 1) / TileSize;
        int jTiles = (N + TileSize - 1) / TileSize;
        CpuParallel.For(iTiles * jTiles, (long)M * N * K, tile =>
        {
            int ii = tile / jTiles * TileSize;
            int iEnd = Math.Min(ii + TileSize, M);
            int jj = tile % jTiles * TileSize;
            int jEnd = Math.Min(jj + TileSize, N);

            for (int kk = 0; kk < K; kk += TileSize)
            {
                int kEnd = Math.Min(kk + TileSize, K);

                {
                    for (int i = ii; i < iEnd; i++)
                    {
                        float* rowA = pA + (long)i * K;
                        float* rowOut = pOut + i * outputStride;

                        for (int k = kk; k < kEnd; k++)
                        {
                            float aVal = rowA[k];
                            float* rowB = pB + (long)k * N;

                            int j = jj;

                            if (Avx2.IsSupported)
                            {
                                Vector256<float> vA = Vector256.Create(aVal);
                                int vectorEnd = jEnd - Vector256<float>.Count + 1;

                                for (; j < vectorEnd; j += Vector256<float>.Count)
                                {
                                    Vector256<float> vB = Avx.LoadVector256(rowB + j);
                                    Vector256<float> vOut = Avx.LoadVector256(rowOut + j);
                                    Vector256<float> result = Fma.IsSupported ? Fma.MultiplyAdd(vA, vB, vOut)
                                        : Avx.Add(vOut, Avx.Multiply(vA, vB));
                                    Avx.Store(rowOut + j, result);
                                }
                            }
                            else if (AdvSimd.IsSupported)
                            {
                                Vector128<float> vA = Vector128.Create(aVal);
                                int vectorEnd = jEnd - Vector128<float>.Count + 1;

                                for (; j < vectorEnd; j += Vector128<float>.Count)
                                {
                                    Vector128<float> vB = AdvSimd.LoadVector128(rowB + j);
                                    Vector128<float> vOut = AdvSimd.LoadVector128(rowOut + j);
                                    Vector128<float> result = AdvSimd.Add(vOut, AdvSimd.Multiply(vA, vB));
                                    AdvSimd.Store(rowOut + j, result);
                                }
                            }

                            for (; j < jEnd; j++)
                            {
                                rowOut[j] += aVal * rowB[j];
                            }
                        }
                    }
                }
            }
        });
    }

    /// <summary>The float32 weight of an int8 tensorwise layer. ConvRot-rotated layers are refused: the rotation is not undone here.</summary>
    private static Tensor DequantInt8Weight(Tensor weight)
    {
        if (weight.QuantInfo is not { Format: "int8_tensorwise" } info || info.RowScale is null)
            throw new HartsyInference.Core.Exceptions.HartsyInferenceException(
                $"The CPU linear kernel takes int8 weights only as int8_tensorwise with per-row scales; this weight {weight.Shape} has none.");
        if (info.ConvRotGroupSize != 0)
            throw new NotSupportedException($"The CPU linear kernel does not undo the ConvRot rotation (group {info.ConvRotGroupSize}); dequantise the weight first.");
        Tensor dense = HartsyInference.Core.Tensors.Int8ConvRotCodec.DequantToF32Exact(weight, info.RowScale);
        if (weight.Fp8ScaleFactor != 1f)
        {
            foreach (ref float value in dense.AsSpan<float>()) value *= weight.Fp8ScaleFactor;
        }
        return dense;
    }

    /// <summary>Linear layer: output[M,N] = input[M,K] × weight^T[K,N] + bias[N]. Weight is [N, K] row-major (PyTorch convention). Uses tiled GEMM with AVX2 for the matmul, then adds bias.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static unsafe void LinearTransB(Tensor output, Tensor input, Tensor weight, Tensor? bias)
    {
        // Tolerate a non-F32 weight by casting it up for the call (fp16→f32 is exact). The MusicGen/AudioGen
        // decoder + T5 now keep their big projection weights in native fp16 to halve host RAM; the GPU GEMM casts
        // them itself, and on CPU we cast here so those models still run on the F32-only CPU kernels. output/input/
        // bias must already be F32.
        // The bias is widened the same way: a checkpoint's BF16 or F16 bias (the Qwen3-VL vision tower and the Fibo 2.0
        // denoiser carry them) is a few hundred to a few thousand values, so the copy costs nothing next to the GEMM.
        // An int8_tensorwise weight (ComfyUI, unrotated) is its exact float32 grid level·row-scale, the same values the reference multiplies out.
        Tensor? weightF32 = weight.DType == DType.I8 ? DequantInt8Weight(weight) : weight.DType != DType.F32 ? weight.CastTo(DType.F32) : null;
        Tensor? biasF32 = bias is not null && bias.DType != DType.F32 ? bias.CastTo(DType.F32) : null;
        Tensor w = weightF32 ?? weight;
        Tensor? b = biasF32 ?? bias;
        try
        {
            CpuF32Operands.Require(nameof(LinearTransB), output, input, w, b);
            int N = (int)w.Shape[0]; // outDim
            int K = (int)w.Shape[1]; // inDim
            int M = (int)(input.ElementCount / K); // batch*seqLen

            // Fail fast on a weight/output mismatch: the tiled loop below writes M·N floats derived from the
            // WEIGHT's outDim, so an undersized output buffer is silent native heap corruption, not an exception.
            if (output.ElementCount != (long)M * N)
                throw new HartsyInference.Core.Exceptions.HartsyInferenceException(
                    $"LinearTransB shape mismatch: output has {output.ElementCount} elements but input rows {M} × weight outDim {N} = {(long)M * N} (weight {w.Shape}, input {input.Shape}).");

            float* pIn = (float*)input.DataPointer;
            float* pW = (float*)w.DataPointer;
            float* pOut = (float*)output.DataPointer;

            NativeMemory.Clear(pOut, (nuint)M * (nuint)N * sizeof(float));

            // Tiled GEMM: C[M,N] = A[M,K] × B^T[K,N] where B is stored as [N, K]
            // Access pattern: for each (i, j), sum_k A[i,k] * B[j,k]
            //
            // Fanned out over (row tile x column tile) for the reason spelled out in MatMul: token-by-token decode
            // calls this with M = 1, so a row-only split would leave every projection and the vocabulary
            // projection running on a single core.
            int iTiles = (M + TileSize - 1) / TileSize;
            int jTiles = (N + TileSize - 1) / TileSize;
            CpuParallel.For(iTiles * jTiles, (long)M * N * K, new LinearTiles(pIn, pW, pOut, M, N, K, jTiles),
                LinearTileBody);

            if (b is not null)
            {
                float* bPtr = (float*)b.DataPointer;
                for (int m = 0; m < M; m++)
                {
                    float* row = pOut + (long)m * N;
                    for (int n = 0; n < N; n++)
                    {
                        row[n] += bPtr[n];
                    }
                }
            }
        }
        finally
        {
            weightF32?.Dispose();
            biasF32?.Dispose();
        }
    }

    /// <summary>One (row tile, column tile) of <see cref="LinearTransB"/>. A static method over passed-in state
    /// rather than a capturing lambda, so its delegate is built once, in a static field, and an inline call allocates
    /// nothing.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void LinearTile(int tile, LinearTiles s)
    {
        if (Avx2.IsSupported && s.M >= 2 && s.K % TileSize == 0 && s.N % 4 == 0)
        {
            LinearRowPairs(tile, s);
            return;
        }

        float* pIn = s.Input;
        float* pW = s.Weight;
        float* pOut = s.Output;
        int M = s.M, N = s.N, K = s.K, jTiles = s.JTiles;
        int ii = tile / jTiles * TileSize;
        int iEnd = Math.Min(ii + TileSize, M);
        int jj = tile % jTiles * TileSize;
        int jEnd = Math.Min(jj + TileSize, N);

        for (int kk = 0; kk < K; kk += TileSize)
        {
            int kEnd = Math.Min(kk + TileSize, K);

            for (int i = ii; i < iEnd; i++)
            {
                float* rowA = pIn + (long)i * K;
                float* rowOut = pOut + (long)i * N;

                int j = jj;
                if (Avx2.IsSupported)
                {
                    // Four weight rows at a time. One row's sum is a dependent chain that leaves the core
                    // mostly idle; four independent ones overlap. Each row still runs exactly the
                    // single-row sequence below — same products, horizontal sum and scalar tail, in the
                    // same order — so the output is bit-identical, only faster.
                    for (; j + 4 <= jEnd; j += 4)
                    {
                        float* w0 = pW + (long)j * K;
                        float* w1 = w0 + K;
                        float* w2 = w1 + K;
                        float* w3 = w2 + K;
                        Vector256<float> s0 = Vector256<float>.Zero, s1 = s0, s2 = s0, s3 = s0;
                        int k = kk;
                        int vectorEnd = kEnd - Vector256<float>.Count + 1;
                        for (; k < vectorEnd; k += Vector256<float>.Count)
                        {
                            Vector256<float> vA = Avx.LoadVector256(rowA + k);
                            s0 = MultiplyAccumulate(vA, Avx.LoadVector256(w0 + k), s0);
                            s1 = MultiplyAccumulate(vA, Avx.LoadVector256(w1 + k), s1);
                            s2 = MultiplyAccumulate(vA, Avx.LoadVector256(w2 + k), s2);
                            s3 = MultiplyAccumulate(vA, Avx.LoadVector256(w3 + k), s3);
                        }
                        if (k == kEnd)
                        {
                            Vector128<float> sums = HorizontalSums(s0, s1, s2, s3);
                            Sse.Store(rowOut + j, Sse.Add(Sse.LoadVector128(rowOut + j), sums));
                            continue;
                        }
                        float sum0 = HorizontalSum(s0), sum1 = HorizontalSum(s1);
                        float sum2 = HorizontalSum(s2), sum3 = HorizontalSum(s3);
                        for (; k < kEnd; k++)
                        {
                            float a = rowA[k];
                            sum0 += a * w0[k];
                            sum1 += a * w1[k];
                            sum2 += a * w2[k];
                            sum3 += a * w3[k];
                        }
                        rowOut[j] += sum0;
                        rowOut[j + 1] += sum1;
                        rowOut[j + 2] += sum2;
                        rowOut[j + 3] += sum3;
                    }
                }

                for (; j < jEnd; j++)
                {
                    float* rowW = pW + (long)j * K;
                    float sum = 0f;

                    int k = kk;
                    if (Avx2.IsSupported)
                    {
                        Vector256<float> vSum = Vector256<float>.Zero;
                        int vectorEnd = kEnd - Vector256<float>.Count + 1;
                        for (; k < vectorEnd; k += Vector256<float>.Count)
                        {
                            Vector256<float> vA = Avx.LoadVector256(rowA + k);
                            Vector256<float> vW = Avx.LoadVector256(rowW + k);
                            vSum = MultiplyAccumulate(vA, vW, vSum);
                        }
                        sum = HorizontalSum(vSum);
                    }

                    for (; k < kEnd; k++)
                    {
                        sum += rowA[k] * rowW[k];
                    }

                    rowOut[j] += sum;
                }
            }
        }
    }

    // Share four weight vectors between two input rows. Keep the same 32-term partial sums as LinearTile.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void LinearRowPairs(int index, LinearTiles tile)
    {
        const int GroupSize = 8 * TileSize;
        int firstRow = index / tile.JTiles * TileSize;
        int endRow = Math.Min(firstRow + TileSize, tile.M);
        int firstColumn = index % tile.JTiles * TileSize;
        int endColumn = Math.Min(firstColumn + TileSize, tile.N);
        int width = tile.K;
        for (int start = 0; start < width;)
        {
            int stop = start + Math.Min(width - start, GroupSize);
            for (int j = firstColumn; j < endColumn; j += 4)
            {
                float* w0 = tile.Weight + (long)j * width;
                float* w1 = w0 + width;
                float* w2 = w1 + width;
                float* w3 = w2 + width;
                for (int i = firstRow; i < endRow; i += 2)
                {
                    float* row0 = tile.Input + (long)i * width;
                    // An unpaired final row occupies both lanes and is stored once.
                    bool paired = i + 1 < endRow;
                    float* row1 = paired ? row0 + width : row0;
                    float* output0 = tile.Output + (long)i * tile.N + j;
                    float* output1 = paired ? output0 + tile.N : output0;
                    Vector128<float> sum0 = Sse.LoadVector128(output0);
                    Vector128<float> sum1 = Sse.LoadVector128(output1);
                    for (int k = start; k < stop; k += TileSize)
                    {
                        Vector256<float> a0 = Vector256<float>.Zero, a1 = a0, a2 = a0, a3 = a0;
                        Vector256<float> b0 = a0, b1 = a0, b2 = a0, b3 = a0;
                        for (int p = k; p < k + TileSize; p += Vector256<float>.Count)
                        {
                            Vector256<float> x = Avx.LoadVector256(row0 + p);
                            Vector256<float> y = Avx.LoadVector256(row1 + p);
                            Vector256<float> w = Avx.LoadVector256(w0 + p);
                            a0 = MultiplyAccumulate(x, w, a0);
                            b0 = MultiplyAccumulate(y, w, b0);
                            w = Avx.LoadVector256(w1 + p);
                            a1 = MultiplyAccumulate(x, w, a1);
                            b1 = MultiplyAccumulate(y, w, b1);
                            w = Avx.LoadVector256(w2 + p);
                            a2 = MultiplyAccumulate(x, w, a2);
                            b2 = MultiplyAccumulate(y, w, b2);
                            w = Avx.LoadVector256(w3 + p);
                            a3 = MultiplyAccumulate(x, w, a3);
                            b3 = MultiplyAccumulate(y, w, b3);
                        }
                        sum0 = Sse.Add(sum0, HorizontalSums(a0, a1, a2, a3));
                        sum1 = Sse.Add(sum1, HorizontalSums(b0, b1, b2, b3));
                    }
                    Sse.Store(output0, sum0);
                    if (paired) Sse.Store(output1, sum1);
                }
            }
            start = stop;
        }
    }

    // Each lane follows HorizontalSum: low half plus high half, then 0+2 and 1+3, then adjacent pairs.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<float> HorizontalSums(Vector256<float> a, Vector256<float> b, Vector256<float> c, Vector256<float> d)
    {
        Vector128<float> x = Sse.Add(a.GetLower(), a.GetUpper());
        Vector128<float> y = Sse.Add(b.GetLower(), b.GetUpper());
        Vector128<float> z = Sse.Add(c.GetLower(), c.GetUpper());
        Vector128<float> w = Sse.Add(d.GetLower(), d.GetUpper());
        Vector128<float> xy = Sse.Add(Sse.Shuffle(x, y, 0x44), Sse.Shuffle(x, y, 0xEE));
        Vector128<float> zw = Sse.Add(Sse.Shuffle(z, w, 0x44), Sse.Shuffle(z, w, 0xEE));
        return Sse.Add(Sse.Shuffle(xy, zw, 0x88), Sse.Shuffle(xy, zw, 0xDD));
    }

    /// <summary>What <see cref="LinearTile"/> needs from the call that fans it out.</summary>
    private readonly unsafe struct LinearTiles(float* input, float* weight, float* output, int m, int n, int k,
        int jTiles)
    {
        public readonly float* Input = input;
        public readonly float* Weight = weight;
        public readonly float* Output = output;
        public readonly int M = m;
        public readonly int N = n;
        public readonly int K = k;
        public readonly int JTiles = jTiles;
    }

    /// <summary><c>acc + a·b</c>, fused where the CPU has FMA. Shared by every <see cref="LinearTransB"/> row path so
    /// the single-row and four-row loops round identically.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> MultiplyAccumulate(Vector256<float> a, Vector256<float> b, Vector256<float> acc) =>
        Fma.IsSupported ? Fma.MultiplyAdd(a, b, acc) : Avx.Add(acc, Avx.Multiply(a, b));

    /// <summary>Sums the eight lanes in <see cref="LinearTransB"/>'s fixed order: halves, then pairs, then the last two.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float HorizontalSum(Vector256<float> v)
    {
        Vector128<float> v4 = Sse.Add(v.GetLower(), Avx.ExtractVector128(v, 1));
        Vector128<float> v2 = Sse.Add(v4, Sse.MoveHighToLow(v4, v4));
        return Sse.AddScalar(v2, Sse.Shuffle(v2, v2, 1)).ToScalar();
    }

    /// <summary>Performs 3D batched matrix multiplication: output[B,M,N] = a[B,M,K] @ b[K,N] or b[B,K,N]. When b is 2D, it is broadcast across the batch dimension. Iterates over the batch dimension and delegates each slice to <see cref="MatMul"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static unsafe void BatchedMatMul(Tensor output, Tensor a, Tensor b)
    {
        CpuF32Operands.Require(nameof(BatchedMatMul), output, a, b);
        long batchSize = a.Shape[0];
        long M = a.Shape[1];
        long K = a.Shape[2];

        // Handle 2D right operand: b is [K, N] broadcast across batch
        bool bIs2D = b.Shape.Rank == 2;
        long N = bIs2D ? b.Shape[1] : b.Shape[2];

        long aSliceSize = M * K;
        long bSliceSize = bIs2D ? 0 : K * N; // 0 = reuse same pointer for all batches
        long outSliceSize = M * N;

        float* pA = (float*)a.DataPointer;
        float* pB = (float*)b.DataPointer;
        float* pOut = (float*)output.DataPointer;

        for (long batch = 0; batch < batchSize; batch++)
        {
            // Create views into the batch slices using pointer arithmetic
            TensorShape sliceShapeA = new TensorShape(M, K);
            TensorShape sliceShapeB = new TensorShape(K, N);
            TensorShape sliceShapeOut = new TensorShape(M, N);

            Tensor sliceA = new Tensor(pA + batch * aSliceSize, sliceShapeA, DType.F32);
            Tensor sliceB = new Tensor(pB + batch * bSliceSize, sliceShapeB, DType.F32);
            Tensor sliceOut = new Tensor(pOut + batch * outSliceSize, sliceShapeOut, DType.F32);

            MatMul(sliceOut, sliceA, sliceB);
        }
    }
}
