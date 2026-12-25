using HartsyInference.Core.Backends.Contracts;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Core.Backends.Cpu.Kernels;

/// <summary>Provides normalization CPU compute kernels (GroupNorm, LayerNorm, RmsNorm) with SIMD-accelerated sum and sum-of-squares reductions.</summary>
public static class NormKernels
{
    /// <summary>Applies Group Normalization to a 4D tensor with shape [N, C, H, W]. Channels are split into <paramref name="groups"/> groups, and each group is independently normalized with mean/variance, then scaled by weight and bias.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static unsafe void GroupNorm(Tensor output, Tensor input, Tensor weight, Tensor bias, int groups, float eps)
    {
        weight = CpuF32Weights.Of(weight);
        bias = CpuF32Weights.Of(bias);
        CpuF32Operands.Require(nameof(GroupNorm), output, input, weight, bias);
        long N = input.Shape[0];
        long C = input.Shape[1];
        long channelsPerGroup = C / groups;
        // Spatial spans ALL trailing dims (rank-3 [B,C,S], rank-4 [B,C,H,W], rank-5 video [B,C,T,H,W]) —
        // matches the CUDA backend, so callers don't need rank-normalizing Reshape views.
        long spatialSize = 1;
        for (int d = 2; d < input.Shape.Rank; d++)
            spatialSize *= input.Shape[d];
        long groupSize = channelsPerGroup * spatialSize;

        float* pIn = (float*)input.DataPointer;
        float* pOut = (float*)output.DataPointer;
        float* pWeight = (float*)weight.DataPointer;
        float* pBias = (float*)bias.DataPointer;

        for (long n = 0; n < N; n++)
        {
            for (int g = 0; g < groups; g++)
            {
                long channelStart = g * channelsPerGroup;

                // Compute mean and variance for this group
                float sum = 0.0f;
                float sumSq = 0.0f;

                for (long c = channelStart; c < channelStart + channelsPerGroup; c++)
                {
                    long baseIdx = (n * C + c) * spatialSize;
                    VectorizedSumAndSumSq(pIn + baseIdx, (int)spatialSize, out float partialSum, out float partialSumSq);
                    sum += partialSum;
                    sumSq += partialSumSq;
                }

                float mean = sum / groupSize;
                float variance = sumSq / groupSize - mean * mean;
                if (NeedsCenteredVariance(mean, variance))
                {
                    long first = (n * C + channelStart) * spatialSize;
                    NormalizeCentered(pOut + first, pIn + first, pWeight + channelStart, pBias + channelStart,
                        channelsPerGroup, spatialSize, eps);
                    continue;
                }
                float invStd = 1.0f / MathF.Sqrt(variance + eps);

                // Normalize and apply affine transform
                for (long c = channelStart; c < channelStart + channelsPerGroup; c++)
                {
                    long baseIdx = (n * C + c) * spatialSize;
                    float w = pWeight[c];
                    float b = pBias[c];

                    for (long s = 0; s < spatialSize; s++)
                    {
                        long idx = baseIdx + s;
                        pOut[idx] = (pIn[idx] - mean) * invStd * w + b;
                    }
                }
            }
        }
    }

    /// <summary>Applies Layer Normalization over the last dimension of the input tensor. For each element along the outer dimensions, the last dimension is independently normalized, then scaled by weight and shifted by bias.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static unsafe void LayerNorm(Tensor output, Tensor input, Tensor weight, Tensor bias, float eps)
    {
        weight = CpuF32Weights.Of(weight);
        bias = CpuF32Weights.Of(bias);
        CpuF32Operands.Require(nameof(LayerNorm), output, input, weight, bias);
        int rank = input.Shape.Rank;
        long lastDim = input.Shape[rank - 1];
        long outerSize = input.ElementCount / lastDim;

        float* pIn = (float*)input.DataPointer;
        float* pOut = (float*)output.DataPointer;
        float* pWeight = (float*)weight.DataPointer;
        float* pBias = (float*)bias.DataPointer;

        for (long outer = 0; outer < outerSize; outer++)
        {
            long baseIdx = outer * lastDim;

            VectorizedSumAndSumSq(pIn + baseIdx, (int)lastDim, out float sum, out float sumSq);

            float mean = sum / lastDim;
            float variance = sumSq / lastDim - mean * mean;
            if (NeedsCenteredVariance(mean, variance))
            {
                NormalizeCentered(pOut + baseIdx, pIn + baseIdx, pWeight, pBias, lastDim, 1, eps);
                continue;
            }
            float invStd = 1.0f / MathF.Sqrt(variance + eps);

            int i = 0;

            if (Avx2.IsSupported)
            {
                Vector256<float> vMean = Vector256.Create(mean);
                Vector256<float> vInvStd = Vector256.Create(invStd);
                int vectorEnd = (int)lastDim - Vector256<float>.Count + 1;

                for (; i < vectorEnd; i += Vector256<float>.Count)
                {
                    Vector256<float> vIn = Avx.LoadVector256(pIn + baseIdx + i);
                    Vector256<float> vW = Avx.LoadVector256(pWeight + i);
                    Vector256<float> vB = Avx.LoadVector256(pBias + i);
                    Vector256<float> normalized = Avx.Multiply(Avx.Subtract(vIn, vMean), vInvStd);
                    Vector256<float> result = Avx.Add(Avx.Multiply(normalized, vW), vB);
                    Avx.Store(pOut + baseIdx + i, result);
                }
            }
            else if (AdvSimd.IsSupported)
            {
                Vector128<float> vMean = Vector128.Create(mean);
                Vector128<float> vInvStd = Vector128.Create(invStd);
                int vectorEnd = (int)lastDim - Vector128<float>.Count + 1;

                for (; i < vectorEnd; i += Vector128<float>.Count)
                {
                    Vector128<float> vIn = AdvSimd.LoadVector128(pIn + baseIdx + i);
                    Vector128<float> vW = AdvSimd.LoadVector128(pWeight + i);
                    Vector128<float> vB = AdvSimd.LoadVector128(pBias + i);
                    Vector128<float> normalized = AdvSimd.Multiply(AdvSimd.Subtract(vIn, vMean), vInvStd);
                    Vector128<float> result = AdvSimd.Add(AdvSimd.Multiply(normalized, vW), vB);
                    AdvSimd.Store(pOut + baseIdx + i, result);
                }
            }

            for (; i < (int)lastDim; i++)
            {
                long idx = baseIdx + i;
                pOut[idx] = (pIn[idx] - mean) * invStd * pWeight[i] + pBias[i];
            }
        }
    }

    /// <summary>Adaptive Instance Norm 1D over <c>[B, C, T]</c>: normalizes <c>(b, c)</c>, applies <c>(1 + gamma[c]) * x_hat + beta[c]</c>.</summary>
    /// <remarks>This is the AdaIN1d block used by Kokoro / StyleTTS 2 throughout the prosody predictor and the
    /// iSTFTNet decoder: a Linear projection from the style vector produces a <c>[B, 2*C]</c> tensor that is split
    /// into <paramref name="gamma"/> and <paramref name="beta"/> (each <c>[B, C]</c>, or <c>[C]</c> to broadcast
    /// across the batch), then fed here. The <c>(1 + gamma)</c> term (not just <c>gamma</c>) matches the official
    /// AdaIN1d implementation — at init gamma=beta=0 the AdaIN block is the identity on top of
    /// instance-normalized input, which is the expected starting point for fine-tuning.</remarks>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static unsafe void AdaInstanceNorm1d(Tensor output, Tensor input, Tensor gamma, Tensor beta, float eps)
    {
        CpuF32Operands.Require(nameof(AdaInstanceNorm1d), output, input, gamma, beta);
        if (input.Shape.Rank != 3) throw new ArgumentException($"AdaInstanceNorm1d expects rank-3 input [B,C,T], got {input.Shape}.");
        int batch = (int)input.Shape[0];
        int channels = (int)input.Shape[1];
        int t = (int)input.Shape[2];

        // gamma / beta can be either [B, C] or [C]; if rank-1, broadcast across the batch.
        bool perBatch = gamma.Shape.Rank == 2;
        if (!perBatch && gamma.Shape.Rank != 1)
            throw new ArgumentException($"AdaInstanceNorm1d gamma must be [B,C] or [C], got {gamma.Shape}.");
        if (perBatch && ((int)gamma.Shape[0] != batch || (int)gamma.Shape[1] != channels))
            throw new ArgumentException($"AdaInstanceNorm1d gamma shape {gamma.Shape} does not match [B={batch}, C={channels}].");
        if (!perBatch && (int)gamma.Shape[0] != channels)
            throw new ArgumentException($"AdaInstanceNorm1d gamma [C] must have C={channels}, got {gamma.Shape}.");
        if (beta.Shape.Rank != gamma.Shape.Rank || beta.ElementCount != gamma.ElementCount)
            throw new ArgumentException($"AdaInstanceNorm1d beta shape {beta.Shape} must match gamma {gamma.Shape}.");

        float* ip = (float*)input.DataPointer;
        float* op = (float*)output.DataPointer;
        float* gp = (float*)gamma.DataPointer;
        float* bp = (float*)beta.DataPointer;

        for (int b = 0; b < batch; b++)
        {
            int affineBase = perBatch ? b * channels : 0;
            for (int c = 0; c < channels; c++)
            {
                long baseIdx = ((long)b * channels + c) * t;
                VectorizedSumAndSumSq(ip + baseIdx, t, out float sum, out float _);
                float mean = sum / t;
                // Two-pass variance in double: the single-pass E[x²]−E[x]² suffers catastrophic cancellation for
                // long, non-zero-mean channels (float32 sumSq≈mean²·t → subtraction underflows to a slightly
                // NEGATIVE var → sqrt(neg)=NaN). Seen with the StyleTTS2 HiFiGAN generator's ~30 k-sample stages;
                // Kokoro's short iSTFTNet stages never triggered it. Double + centered sum is stable and exact.
                double varAcc = 0;
                for (int j = 0; j < t; j++) { double dv = ip[baseIdx + j] - mean; varAcc += dv * dv; }
                float var = (float)(varAcc / t);
                float invStd = 1.0f / MathF.Sqrt(var + eps);

                float g = gp[affineBase + c];
                float bAdd = bp[affineBase + c];
                float scale = (1.0f + g) * invStd;
                float shift = bAdd - mean * scale;
                for (int j = 0; j < t; j++) op[baseIdx + j] = ip[baseIdx + j] * scale + shift;
            }
        }
    }

    /// <summary>Applies Root Mean Square Normalization over the last dimension of the input tensor. RMSNorm omits the mean centering step: output = (x / rms(x)) * weight, where rms(x) = sqrt(mean(x^2) + eps).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static unsafe void RmsNorm(Tensor output, Tensor input, Tensor weight, float eps)
    {
        RmsNormContract.Validate(output, input, weight);
        weight = CpuF32Weights.Of(weight);
        CpuF32Operands.Require(nameof(RmsNorm), output, input, weight, bias: null);
        int rank = input.Shape.Rank;
        long lastDim = input.Shape[rank - 1];
        long outerSize = input.ElementCount / lastDim;

        float* pIn = (float*)input.DataPointer;
        float* pOut = (float*)output.DataPointer;
        float* pWeight = (float*)weight.DataPointer;

        for (long outer = 0; outer < outerSize; outer++)
        {
            long baseIdx = outer * lastDim;

            float sumSq = VectorizedSumOfSquares(pIn + baseIdx, (int)lastDim);
            float rms = MathF.Sqrt(sumSq / lastDim + eps);
            float invRms = 1.0f / rms;

            int i = 0;

            if (Avx2.IsSupported)
            {
                Vector256<float> vInvRms = Vector256.Create(invRms);
                int vectorEnd = (int)lastDim - Vector256<float>.Count + 1;

                for (; i < vectorEnd; i += Vector256<float>.Count)
                {
                    Vector256<float> vIn = Avx.LoadVector256(pIn + baseIdx + i);
                    Vector256<float> vW = Avx.LoadVector256(pWeight + i);
                    Vector256<float> result = Avx.Multiply(Avx.Multiply(vIn, vInvRms), vW);
                    Avx.Store(pOut + baseIdx + i, result);
                }
            }
            else if (AdvSimd.IsSupported)
            {
                Vector128<float> vInvRms = Vector128.Create(invRms);
                int vectorEnd = (int)lastDim - Vector128<float>.Count + 1;

                for (; i < vectorEnd; i += Vector128<float>.Count)
                {
                    Vector128<float> vIn = AdvSimd.LoadVector128(pIn + baseIdx + i);
                    Vector128<float> vW = AdvSimd.LoadVector128(pWeight + i);
                    Vector128<float> result = AdvSimd.Multiply(AdvSimd.Multiply(vIn, vInvRms), vW);
                    AdvSimd.Store(pOut + baseIdx + i, result);
                }
            }

            for (; i < (int)lastDim; i++)
            {
                long idx = baseIdx + i;
                pOut[idx] = pIn[idx] * invRms * pWeight[i];
            }
        }
    }

    // Below 1% relative standard deviation, subtracting the squared mean loses at least 13 mantissa bits.
    private static bool NeedsCenteredVariance(float mean, float variance) =>
        !float.IsFinite(variance) || variance < 0.0001f * mean * mean;

    private static unsafe void NormalizeCentered(float* output, float* input, float* weight, float* bias,
        long features, long spatialSize, float eps)
    {
        long count = features * spatialSize;
        double sum = 0;
        for (long i = 0; i < count; i++) sum += input[i];
        double mean = sum / count;
        double squares = 0;
        for (long i = 0; i < count; i++)
        {
            double delta = input[i] - mean;
            squares += delta * delta;
        }
        double invStd = 1.0 / Math.Sqrt(squares / count + eps);
        for (long c = 0; c < features; c++)
        {
            long start = c * spatialSize;
            for (long i = start; i < start + spatialSize; i++)
                output[i] = (float)((input[i] - mean) * invStd * weight[c] + bias[c]);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void VectorizedSumAndSumSq(float* ptr, int count, out float sum, out float sumSq)
    {
        sum = 0.0f;
        sumSq = 0.0f;
        int i = 0;

        if (Avx2.IsSupported)
        {
            Vector256<float> vSum = Vector256<float>.Zero;
            Vector256<float> vSumSq = Vector256<float>.Zero;
            int vectorEnd = count - Vector256<float>.Count + 1;

            for (; i < vectorEnd; i += Vector256<float>.Count)
            {
                Vector256<float> v = Avx.LoadVector256(ptr + i);
                vSum = Avx.Add(vSum, v);
                vSumSq = Fma.IsSupported ? Fma.MultiplyAdd(v, v, vSumSq) : Avx.Add(vSumSq, Avx.Multiply(v, v));
            }

            sum += SimdDispatch.HorizontalSum(vSum);
            sumSq += SimdDispatch.HorizontalSum(vSumSq);
        }
        else if (AdvSimd.IsSupported)
        {
            Vector128<float> vSum = Vector128<float>.Zero;
            Vector128<float> vSumSq = Vector128<float>.Zero;
            int vectorEnd = count - Vector128<float>.Count + 1;

            for (; i < vectorEnd; i += Vector128<float>.Count)
            {
                Vector128<float> v = AdvSimd.LoadVector128(ptr + i);
                vSum = AdvSimd.Add(vSum, v);
                vSumSq = AdvSimd.Add(vSumSq, AdvSimd.Multiply(v, v));
            }

            float* tmpSum = stackalloc float[Vector128<float>.Count];
            float* tmpSumSq = stackalloc float[Vector128<float>.Count];
            AdvSimd.Store(tmpSum, vSum);
            AdvSimd.Store(tmpSumSq, vSumSq);

            for (int j = 0; j < Vector128<float>.Count; j++)
            {
                sum += tmpSum[j];
                sumSq += tmpSumSq[j];
            }
        }

        for (; i < count; i++)
        {
            float val = ptr[i];
            sum += val;
            sumSq += val * val;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe float VectorizedSumOfSquares(float* ptr, int count)
    {
        VectorizedSumAndSumSq(ptr, count, out float _, out float sumSq);
        return sumSq;
    }
}
