using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.Core.Tests.Backends;

/// <summary>Compares half-precision audio coefficients with exactly representable F32 values on the same CUDA stream.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class CudaAudioCoefficientTests
{
    [CudaDeviceFact]
    public void SigmoidPreservesEveryValueWhenAttentionFlattensTheBatch()
    {
        using IBackend cuda = GpuDevices.OpenCuda();
        using Tensor input = new(new TensorShape(1, 23, 2560), DType.F32);
        Span<float> values = input.AsSpan<float>();
        for (int i = 0; i < values.Length; i++) values[i] = (i % 29 - 14) * 0.25f;
        using Tensor reference = new(input.Shape, input.DType);
        using Tensor flat = new(new TensorShape(23, 2560), input.DType);
        cuda.Sigmoid(reference, input);
        cuda.Sigmoid(flat, input);
        Assert.True(reference.AsReadOnlySpan<float>().SequenceEqual(flat.AsReadOnlySpan<float>()));
    }

    [CudaDeviceFact]
    public void PreluAndSnakeReadHalfAndBfloatCoefficientsAsFloats()
    {
        using IBackend cuda = GpuDevices.OpenCuda();
        using Tensor input = new(new TensorShape(2, 3, 47), DType.F32);
        Span<float> values = input.AsSpan<float>();
        for (int i = 0; i < values.Length; i++) values[i] = (i % 19 - 9) * 0.25f;
        using Tensor a = new(new TensorShape(3), DType.F32);
        using Tensor b = new(new TensorShape(3), DType.F32);
        a.AsSpan<float>()[0] = 0.25f;
        a.AsSpan<float>()[1] = 0.5f;
        a.AsSpan<float>()[2] = 0.75f;
        b.AsSpan<float>().Fill(0.625f);
        using Tensor narrowA = a.CastTo(DType.F16);
        using Tensor narrowB = b.CastTo(DType.BF16);
        using Tensor reference = new(input.Shape, DType.F32);
        using Tensor actual = new(input.Shape, DType.F32);

        cuda.Prelu(reference, input, a);
        cuda.Prelu(actual, input, narrowA);
        Assert.True(reference.AsReadOnlySpan<float>().SequenceEqual(actual.AsReadOnlySpan<float>()));

        cuda.Snake(reference, input, a, null);
        cuda.Snake(actual, input, narrowA, null);
        Assert.True(reference.AsReadOnlySpan<float>().SequenceEqual(actual.AsReadOnlySpan<float>()));

        cuda.Snake(reference, input, a, b);
        cuda.Snake(actual, input, narrowA, narrowB);
        Assert.True(reference.AsReadOnlySpan<float>().SequenceEqual(actual.AsReadOnlySpan<float>()));
    }
}
