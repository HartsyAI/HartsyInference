using HartsyInference.Core.Numerics;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Core.Backends.Cpu.Kernels;

/// <summary>Provides scaled dot-product attention CPU compute kernels. Supports multi-head attention with optional masking for F32 tensors.</summary>
public static class AttentionKernels
{
    /// <summary>Computes scaled dot-product attention: output = softmax(Q @ K^T * scale + mask) @ V. Query has shape [B, H, Sq, D], Key/Value have shape [B, H, Skv, D]. Supports different sequence lengths for Q and K/V (cross-attention). Uses O(Skv) auxiliary memory per row.</summary>
    /// <param name="output">Output tensor with shape [B, H, Sq, D].</param>
    /// <param name="query">Query tensor with shape [B, H, Sq, D].</param>
    /// <param name="key">Key tensor with shape [B, H, Skv, D].</param>
    /// <param name="value">Value tensor with shape [B, H, Skv, D].</param>
    /// <param name="mask">Optional additive mask tensor with shape broadcastable to [B, H, Sq, Skv], or null.</param>
    /// <param name="scale">Scale factor, typically 1/sqrt(D).</param>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static unsafe void ScaledDotProductAttention(
        Tensor output,
        Tensor query,
        Tensor key,
        Tensor value,
        Tensor? mask,
        float scale)
    {
        CpuF32Operands.Require(nameof(ScaledDotProductAttention), output, query, key);
        CpuF32Operands.Require(nameof(ScaledDotProductAttention), output, value, mask);
        long B = query.Shape[0];
        long H = query.Shape[1];
        long Sq = query.Shape[2];   // Query sequence length
        long D = query.Shape[3];
        long Skv = key.Shape[2];    // Key/Value sequence length (may differ from Sq for cross-attention)

        float* pQ = (float*)query.DataPointer;
        float* pK = (float*)key.DataPointer;
        float* pV = (float*)value.DataPointer;
        float* pOut = (float*)output.DataPointer;
        float* pMask = mask != null ? (float*)mask.DataPointer : null;

        long qHeadStride = Sq * D;
        long kvHeadStride = Skv * D;
        long qBatchStride = H * qHeadStride;
        // Grouped-query K/V: query head h reads K/V head h / group, in place.
        long kvHeads = key.Shape[1];
        long group = H / kvHeads;
        long kvBatchStride = kvHeads * kvHeadStride;

        // Fanned out over (batch, head, query slice). Each task owns a disjoint block of output rows, and the
        // scratch score row is allocated per task rather than shared — one buffer across workers was the only
        // thing stopping this from parallelising, and it is a few kilobytes per worker.
        //
        // This is Whisper's dominant cost, not its matmuls: the encoder always sees a 30 s window, so every
        // layer attends 1500 queries over 1500 keys whatever the utterance actually was.
        long headCount = B * H;
        int qChunks = CpuParallel.TargetChunks((int)headCount);
        int qChunkLen = CpuParallel.ChunkSize((int)Sq, qChunks);
        qChunks = qChunkLen > 0 ? (int)((Sq + qChunkLen - 1) / qChunkLen) : 1;
        if (qChunks < 1) qChunks = 1;
        long attnWork = B * H * Sq * Skv * D;

        {
            CpuParallel.For((int)headCount * qChunks, attnWork, task =>
            {
                long bh = task / qChunks;
                long chunk = task - bh * qChunks;
                long b = bh / H;
                long h = bh - b * H;
                long qFrom = chunk * qChunkLen;
                long qTo = Math.Min(Sq, qFrom + qChunkLen);
                if (qFrom >= qTo) return;

                float* attnRow = (float*)NativeMemory.Alloc((nuint)(Skv * sizeof(float)));
                try
                {
                    float* qHead = pQ + b * qBatchStride + h * qHeadStride;
                    float* kHead = pK + b * kvBatchStride + h / group * kvHeadStride;
                    float* vHead = pV + b * kvBatchStride + h / group * kvHeadStride;
                    float* oHead = pOut + b * qBatchStride + h * qHeadStride;

                    // Determine mask offset for this (b, h) pair. The mask rank decides how to broadcast:
                    //   rank 2  [Sq, Skv]            → shared across all B and H (the causal-mask case)
                    //   rank 3  [H|1, Sq, Skv]       → per-head, shared across B
                    //   rank 4  [B|1, H|1, Sq, Skv]  → per-batch / per-head
                    // The previous code assumed rank 4 unconditionally and, for a rank-2 mask, mis-read
                    // Shape[0]/Shape[1] as B/H — producing an out-of-bounds offset (h·Sq·Skv) for every head > 0.
                    // A mask whose query axis is 1 stores one [Skv] row broadcast over every query (a bias that
                    // depends only on the key); maskSq is that axis, so it is also the per-block row count.
                    long maskBhOffset = 0;
                    long maskSq = Sq;
                    if (pMask != null && mask != null)
                    {
                        long maskRank = mask.Shape.Rank;
                        maskSq = maskRank == 2 ? mask.Shape[0] : maskRank == 3 ? mask.Shape[1] : mask.Shape[2];
                        if (maskRank == 2)
                        {
                            maskBhOffset = 0;
                        }
                        else if (maskRank == 3)
                        {
                            long maskH = mask.Shape[0] > 1 ? h : 0;
                            maskBhOffset = maskH * maskSq * Skv;
                        }
                        else
                        {
                            long maskB = mask.Shape[0] > 1 ? b : 0;
                            long maskH = mask.Shape[1] > 1 ? h : 0;
                            maskBhOffset = maskB * mask.Shape[1] * maskSq * Skv + maskH * maskSq * Skv;
                        }
                    }

                    for (long qi = qFrom; qi < qTo; qi++)
                    {
                        float* qRow = qHead + qi * D;

                        // Step 1: Compute Q[qi] @ K^T -> attnRow[Skv], scaled
                        for (long ki = 0; ki < Skv; ki++)
                        {
                            float* kRow = kHead + ki * D;
                            float dot = VectorizedDot(qRow, kRow, (int)D);
                            attnRow[ki] = dot * scale;
                        }

                        // Step 2: Apply additive mask if present
                        if (pMask != null)
                        {
                            float* maskRow = pMask + maskBhOffset + (maskSq == 1 ? 0 : qi) * Skv;
                            for (long ki = 0; ki < Skv; ki++)
                            {
                                attnRow[ki] += maskRow[ki];
                            }
                        }

                        // Step 3: Softmax over attnRow
                        SoftmaxInPlace(attnRow, (int)Skv);

                        // Step 4: attnRow @ V -> output row
                        float* oRow = oHead + qi * D;

                        NativeMemory.Clear(oRow, (nuint)(D * sizeof(float)));

                        for (long vi = 0; vi < Skv; vi++)
                        {
                            float attnVal = attnRow[vi];
                            float* vRow = vHead + vi * D;

                            int d = 0;

                            if (Avx2.IsSupported)
                            {
                                Vector256<float> vAttn = Vector256.Create(attnVal);
                                int vectorEnd = (int)D - Vector256<float>.Count + 1;

                                for (; d < vectorEnd; d += Vector256<float>.Count)
                                {
                                    Vector256<float> vV = Avx.LoadVector256(vRow + d);
                                    Vector256<float> vO = Avx.LoadVector256(oRow + d);
                                    Vector256<float> result = Fma.IsSupported ? Fma.MultiplyAdd(vAttn, vV, vO)
                                        : Avx.Add(vO, Avx.Multiply(vAttn, vV));
                                    Avx.Store(oRow + d, result);
                                }
                            }
                            else if (AdvSimd.IsSupported)
                            {
                                Vector128<float> vAttn = Vector128.Create(attnVal);
                                int vectorEnd = (int)D - Vector128<float>.Count + 1;

                                for (; d < vectorEnd; d += Vector128<float>.Count)
                                {
                                    Vector128<float> vV = AdvSimd.LoadVector128(vRow + d);
                                    Vector128<float> vO = AdvSimd.LoadVector128(oRow + d);
                                    Vector128<float> result = AdvSimd.Add(vO, AdvSimd.Multiply(vAttn, vV));
                                    AdvSimd.Store(oRow + d, result);
                                }
                            }

                            for (; d < (int)D; d++)
                            {
                                oRow[d] += attnVal * vRow[d];
                            }
                        }
                    }
                }
                finally
                {
                    NativeMemory.Free(attnRow);
                }
            });
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe float VectorizedDot(float* a, float* b, int count)
    {
        float result = 0.0f;
        int i = 0;

        if (Avx2.IsSupported)
        {
            Vector256<float> vSum = Vector256<float>.Zero;
            int vectorEnd = count - Vector256<float>.Count + 1;

            for (; i < vectorEnd; i += Vector256<float>.Count)
            {
                Vector256<float> va = Avx.LoadVector256(a + i);
                Vector256<float> vb = Avx.LoadVector256(b + i);
                vSum = Fma.IsSupported ? Fma.MultiplyAdd(va, vb, vSum) : Avx.Add(vSum, Avx.Multiply(va, vb));
            }

            result += SimdDispatch.HorizontalSum(vSum);
        }
        else if (AdvSimd.IsSupported)
        {
            Vector128<float> vSum = Vector128<float>.Zero;
            int vectorEnd = count - Vector128<float>.Count + 1;

            for (; i < vectorEnd; i += Vector128<float>.Count)
            {
                Vector128<float> va = AdvSimd.LoadVector128(a + i);
                Vector128<float> vb = AdvSimd.LoadVector128(b + i);
                vSum = AdvSimd.Add(vSum, AdvSimd.Multiply(va, vb));
            }

            float* tmp = stackalloc float[Vector128<float>.Count];
            AdvSimd.Store(tmp, vSum);
            for (int j = 0; j < Vector128<float>.Count; j++)
            {
                result += tmp[j];
            }
        }

        for (; i < count; i++)
        {
            result += a[i] * b[i];
        }

        return result;
    }

    /// <summary>Applies numerically stable softmax in-place over a float buffer.</summary>
    /// <remarks>A row whose every score is −∞ is fully excluded: its probabilities are zero, so the output row is zero
    /// (docs/ATTENTION_CONTRACT.md §3) rather than the NaN that <c>−∞ − (−∞)</c> would give. A NaN score stays NaN.</remarks>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void SoftmaxInPlace(float* data, int count)
    {
        // Find max for numerical stability
        float maxVal = float.NegativeInfinity;
        for (int i = 0; i < count; i++)
        {
            if (data[i] > maxVal)
            {
                maxVal = data[i];
            }
        }

        if (float.IsNegativeInfinity(maxVal))
        {
            for (int i = 0; i < count; i++)
                data[i] = float.IsNaN(data[i]) ? float.NaN : 0f;
            return;
        }

        // Compute exp(x - max) and sum
        float sum = 0.0f;
        for (int i = 0; i < count; i++)
        {
            float expVal = MathF.Exp(data[i] - maxVal);
            data[i] = expVal;
            sum += expVal;
        }

        // Normalize
        float invSum = 1.0f / sum;
        for (int i = 0; i < count; i++)
        {
            data[i] *= invSum;
        }
    }
}
