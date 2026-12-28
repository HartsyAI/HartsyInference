using HartsyInference.Core.Tensors;
using HartsyInference.Core.Backends.Contracts;
using HartsyInference.Core.Backends.Cpu.Kernels;
using HartsyInference.Core.Backends.Cpu.Moe;
using HartsyInference.Core.Backends.Host;
using HartsyInference.Core.Backends.Attention;

namespace HartsyInference.Core.Backends.Cpu;

/// <summary>CPU-based inference backend that routes all compute operations to SIMD-optimized kernel classes. Supports AVX2, AVX-512, and ARM NEON via <see cref="SimdDispatch"/>.</summary>
public sealed partial class CpuBackend : IBackend
{
    private int _disposed;

    /// <summary>Host tensors ARE the CPU backend's storage, so the default host gate metric is native here.</summary>
    public bool SupportsDeviceStepCacheGate => true;

    /// <summary>Gets the device kind for this backend, which is always <see cref="DeviceKind.Cpu"/>.</summary>
    public DeviceKind Device { get; } = DeviceKind.Cpu;

    /// <summary>General backend capabilities. The mapped Q4_K linear path is selected separately
    /// because it does not support every quantized operation.</summary>
    public BackendCapabilities Capabilities { get; } = new BackendCapabilities
    {
        SupportsF32 = true,
        SupportsF16 = true,
        SupportsConv2D = true,
        SupportsSdpa = true,
        SupportsFft = true,
        Name = "CPU",
    };

    /// <inheritdoc />
    public void MatMul(Tensor output, Tensor a, Tensor b)
    {
        ThrowIfDisposed();
        LowRankAdjunctGemm.RefuseAdjunct(a, "CpuBackend.MatMul");
        LowRankAdjunctGemm.RefuseAdjunct(b, "CpuBackend.MatMul");
        MatMulKernels.MatMul(output, a, b);
    }

    /// <inheritdoc />
    public void BatchedMatMul(Tensor output, Tensor a, Tensor b)
    {
        ThrowIfDisposed();
        LowRankAdjunctGemm.RefuseAdjunct(a, "CpuBackend.BatchedMatMul");
        LowRankAdjunctGemm.RefuseAdjunct(b, "CpuBackend.BatchedMatMul");
        MatMulKernels.BatchedMatMul(output, a, b);
    }

    /// <inheritdoc />
    public unsafe void Linear(Tensor output, Tensor input, Tensor weight, Tensor? bias)
    {
        ThrowIfDisposed();
        if (Fp8BlockDispatch.TryLinear(this, output, input, weight, bias)) return;
        if (weight.DType == DType.Q4_K)
        {
            using Tensor? convertedBias = bias is not null && bias.DType != DType.F32 ? bias.CastTo(DType.F32) : null;
            CpuExpertKernels.ProjectQ4K(output, input, weight, convertedBias ?? bias);
        }
        else MatMulKernels.LinearTransB(output, input, weight, bias);
        if (weight.LowRankAdjunct is { IsActive: true } adjunct)
        {
            LowRankAdjunctGemm.Accumulate(this, output, input, adjunct, weight.OutputDamp);
        }
    }

    /// <inheritdoc />
    public void QuantizeActivationsU8(Tensor output, Tensor input)
    {
        ThrowIfDisposed();
        Int8GemvKernels.QuantizeActivations(output, input);
    }

    /// <inheritdoc />
    public void LinearI8U8(Tensor output, Tensor input, Tensor weight, Tensor scale, Tensor? bias, Tensor? diag = null,
        Tensor? diagInput = null)
    {
        ThrowIfDisposed();
        LowRankAdjunctGemm.RefuseAdjunct(weight, "CpuBackend.LinearI8U8");
        Int8GemvKernels.Linear(output, input, weight, scale, bias, diag, diagInput);
    }

    /// <inheritdoc />
    public void Conv2D(Tensor output, Tensor input, Tensor weight, Tensor? bias, int strideH, int strideW, int padH, int padW)
    {
        ThrowIfDisposed();
        LowRankAdjunctGemm.RefuseAdjunct(weight, "CpuBackend.Conv2D");
        Conv2DKernels.Conv2D(output, input, weight, bias, strideH, strideW, padH, padW);
    }

    /// <inheritdoc />
    public void GroupNorm(Tensor output, Tensor input, Tensor weight, Tensor bias, int groups, float eps)
    {
        ThrowIfDisposed();
        NormKernels.GroupNorm(output, input, weight, bias, groups, eps);
    }

    /// <inheritdoc />
    public void LayerNorm(Tensor output, Tensor input, Tensor weight, Tensor bias, float eps)
    {
        ThrowIfDisposed();
        NormKernels.LayerNorm(output, input, weight, bias, eps);
    }

    /// <inheritdoc />
    public void RmsNorm(Tensor output, Tensor input, Tensor weight, float eps)
    {
        ThrowIfDisposed();
        NormKernels.RmsNorm(output, input, weight, eps);
    }

    /// <inheritdoc />
    public void AdaInstanceNorm1d(Tensor output, Tensor input, Tensor gamma, Tensor beta, float eps)
    {
        ThrowIfDisposed();
        NormKernels.AdaInstanceNorm1d(output, input, gamma, beta, eps);
    }

    /// <inheritdoc />
    public void ScaledDotProductAttention(Tensor output, Tensor query, Tensor key, Tensor value, Tensor? mask, float scale, bool allowF16 = false)
    {
        ThrowIfDisposed();
        CheckDenseKernelOperands(output, query, key, value, mask); // before the call is built: HeadMajor indexes rank 4
        Attention(AttentionCall.FromScaledDotProductAttention(output, query, key, value, mask, scale, allowF16));
    }

    /// <summary>The SIMD kernel reads every operand as F32 <c>[B,H,S,D]</c>, K/V with a head count that divides Q's;
    /// anything else is refused, not misread.</summary>
    private static void CheckDenseKernelOperands(Tensor output, Tensor query, Tensor key, Tensor value, Tensor? mask)
    {
        if (query.DType != DType.F32 || key.DType != DType.F32 || value.DType != DType.F32 || output.DType != DType.F32)
            throw new NotSupportedException(
                $"CPU SDPA computes F32 operands; got Q={query.DType}, K={key.DType}, V={value.DType}, output={output.DType}.");
        if (query.Shape.Rank != 4 || key.Shape.Rank != 4 || value.Shape.Rank != 4 || !output.Shape.Equals(query.Shape)
            || key.Shape[0] != query.Shape[0] || key.Shape[1] <= 0 || query.Shape[1] % key.Shape[1] != 0 || key.Shape[3] != query.Shape[3]
            || !value.Shape.Equals(key.Shape))
            throw new ArgumentException(
                $"CPU SDPA needs [B,H,S,D] operands with K/V heads dividing Q's; got Q={query.Shape}, K={key.Shape}, V={value.Shape}, output={output.Shape}.");
        if (mask is not null) _ = AttentionMaskLayout.Of(mask, query.Shape[0], query.Shape[1], query.Shape[2], key.Shape[2]);
    }

    /// <summary>The SIMD kernel over a call <see cref="AttentionCallValidation"/> has accepted. The operand check keeps
    /// <see cref="Attention"/> from misreading F16.</summary>
    private void RunDenseAttention(in AttentionCall call)
    {
        Tensor output = call.Output.Storage, query = call.Query.Storage, key = call.Key.Storage, value = call.Value.Storage;
        CheckDenseKernelOperands(output, query, key, value, call.Mask.Bias);
        AttentionKernels.ScaledDotProductAttention(output, query, key, value, call.Mask.Bias, call.Scale);
        AttentionEvidence.Executed("cpu", "cpu.simd", null, in call);
    }

    /// <inheritdoc />
    public void Gelu(Tensor output, Tensor input)
    {
        ThrowIfDisposed();
        ActivationKernels.Gelu(output, input);
    }

    /// <inheritdoc />
    public void Sigmoid(Tensor output, Tensor input)
    {
        ThrowIfDisposed();
        ActivationKernels.Sigmoid(output, input);
    }

    /// <inheritdoc />
    public void Tanh(Tensor output, Tensor input)
    {
        ThrowIfDisposed();
        ActivationKernels.Tanh(output, input);
    }

    /// <inheritdoc />
    public void Elu(Tensor output, Tensor input, float alpha)
    {
        ThrowIfDisposed();
        ActivationKernels.Elu(output, input, alpha);
    }

    /// <inheritdoc />
    public void LeakyRelu(Tensor output, Tensor input, float slope)
    {
        ThrowIfDisposed();
        ActivationKernels.LeakyRelu(output, input, slope);
    }

    /// <inheritdoc />
    public void Snake(Tensor output, Tensor input, Tensor alpha, Tensor? beta)
    {
        ThrowIfDisposed();
        ActivationKernels.Snake(output, input, alpha, beta);
    }

    /// <inheritdoc />
    public void Conv1d(Tensor output, Tensor input, Tensor weight, Tensor? bias,
        int stride, int padLeft, int padRight, int dilation, int groups)
    {
        ThrowIfDisposed();
        Conv1dKernels.Conv1d(output, input, weight, bias, stride, padLeft, padRight, dilation, groups);
    }

    /// <inheritdoc />
    public void ConvTranspose1d(Tensor output, Tensor input, Tensor weight, Tensor? bias,
        int stride, int padLeft, int padRight, int dilation, int groups)
    {
        ThrowIfDisposed();
        Conv1dKernels.ConvTranspose1d(output, input, weight, bias, stride, padLeft, padRight, dilation, groups);
    }

    /// <inheritdoc />
    public void Silu(Tensor output, Tensor input)
    {
        ThrowIfDisposed();
        ActivationKernels.Silu(output, input);
    }

    /// <inheritdoc />
    public void Add(Tensor output, Tensor a, Tensor b)
    {
        ThrowIfDisposed();
        ElementWiseKernels.Add(output, a, b);
    }

    /// <inheritdoc />
    public void Mul(Tensor output, Tensor a, Tensor b)
    {
        ThrowIfDisposed();
        ElementWiseKernels.Mul(output, a, b);
    }

    /// <inheritdoc />
    public void Scale(Tensor output, Tensor input, float scalar)
    {
        ThrowIfDisposed();
        ElementWiseKernels.Scale(output, input, scalar);
    }

    /// <inheritdoc />
    public void Clamp(Tensor output, Tensor input, float min, float max)
    {
        ThrowIfDisposed();
        ElementWiseKernels.Clamp(output, input, min, max);
    }

    /// <inheritdoc />
    public unsafe void Transpose2D(Tensor output, Tensor input, int d1, int d2)
    {
        ThrowIfDisposed();
        CpuF32Operands.RequireFourBytes(nameof(Transpose2D), output, input);
        float* inPtr = (float*)input.DataPointer;
        float* outPtr = (float*)output.DataPointer;
        long plane = (long)d1 * d2, batch = input.ElementCount / plane;

        for (long b = 0; b < batch; b++)
        {
            float* batchIn = inPtr + b * plane;
            float* batchOut = outPtr + b * plane;
            for (int i = 0; i < d1; i++)
            {
                float* row = batchIn + (long)i * d2;
                for (int j = 0; j < d2; j++)
                {
                    batchOut[(long)j * d1 + i] = row[j];
                }
            }
        }
    }

    /// <inheritdoc />
    public unsafe void Permute0213(Tensor output, Tensor input, int s, int h, int d)
    {
        ThrowIfDisposed();
        CpuF32Operands.RequireFourBytes(nameof(Permute0213), output, input);
        float* inPtr = (float*)input.DataPointer;
        float* outPtr = (float*)output.DataPointer;
        long batch = input.ElementCount / ((long)s * h * d);

        for (long b = 0; b < batch; b++)
        {
            for (int si = 0; si < s; si++)
            {
                for (int hi = 0; hi < h; hi++)
                {
                    float* from = inPtr + ((b * s + si) * h + hi) * d;
                    float* to = outPtr + ((b * h + hi) * s + si) * d;
                    for (int di = 0; di < d; di++)
                    {
                        to[di] = from[di];
                    }
                }
            }
        }
    }

    /// <inheritdoc />
    public unsafe void BroadcastAdd(Tensor hidden, Tensor bias, int channels, int spatial)
    {
        ThrowIfDisposed();
        CpuF32Operands.Require(nameof(BroadcastAdd), hidden, bias);
        long batch = BroadcastAddContract.Validate(hidden, bias, channels, spatial);
        float* hPtr = (float*)hidden.DataPointer;
        float* bPtr = (float*)bias.DataPointer;

        for (long b = 0; b < batch; b++)
        {
            for (int c = 0; c < channels; c++)
            {
                float bVal = bPtr[b * channels + c];
                float* row = hPtr + (b * channels + c) * spatial;
                for (int s = 0; s < spatial; s++)
                {
                    row[s] += bVal;
                }
            }
        }
    }

    /// <inheritdoc />
    public void Concat(Tensor output, ReadOnlySpan<Tensor> inputs, int dim)
    {
        ThrowIfDisposed();
        ElementWiseKernels.Concat(output, inputs, dim);
    }

    /// <inheritdoc />
    public void Split(ReadOnlySpan<Tensor> outputs, Tensor input, int dim)
    {
        ThrowIfDisposed();
        ElementWiseKernels.Split(outputs, input, dim);
    }

    /// <inheritdoc />
    public void UpsampleNearest2D(Tensor output, Tensor input, int scaleH, int scaleW)
    {
        ThrowIfDisposed();
        UpDownSampleKernels.UpsampleNearest2D(output, input, scaleH, scaleW);
    }

    /// <inheritdoc />
    public unsafe void CopyTo(Tensor destination, Tensor source)
    {
        ThrowIfDisposed();
        long byteSize = Tensor.ComputeByteSize(source.Shape, source.DType);
        NativeMemory.Copy(source.DataPointer, destination.DataPointer, (nuint)byteSize);
    }

    /// <inheritdoc />
    public void Fill(Tensor tensor, float value)
    {
        ThrowIfDisposed();
        CpuF32Operands.Require(nameof(Fill), tensor, tensor);
        Span<float> span = tensor.AsSpan<float>();
        span.Fill(value);
    }

    /// <inheritdoc />
    public void Stft(Tensor output, Tensor input, int fftSize, int hopLength, Tensor window)
    {
        ThrowIfDisposed();
        AudioKernels.Stft(output, input, fftSize, hopLength, window);
    }

    private void ThrowIfDisposed()
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
    }

    /// <summary>Marks the backend disposed; there is no unmanaged state here to free.</summary>
    public void Dispose()
    {
        Volatile.Write(ref _disposed, 1);
    }
}
