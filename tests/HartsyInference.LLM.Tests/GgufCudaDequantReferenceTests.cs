using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.ModelAssets.Gguf;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.LLM.Tests;

/// <summary>The CUDA GGUF dequant kernels against the CPU codecs, which <c>GgufQ2KReferenceDecodeTests</c> ties to gguf-py for Q2_K.
/// The kernel writes F16 from an F32 expression the compiler may contract into a fused multiply-add, so each value may sit one F16
/// step from the CPU decode rounded to F16, and no further.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class GgufCudaDequantReferenceTests
{
    [CudaDeviceFact]
    public void TheKernelDecodeIsWithinOneF16StepOfTheCpuCodec()
    {
        using CudaBackend backend = GpuDevices.OpenCuda();
        int seed = 40;
        foreach (DType dtype in new[] { DType.Q2_K, DType.Q3_K, DType.Q4_0, DType.Q4_K, DType.Q5_0, DType.Q5_K, DType.Q6_K, DType.Q8_0 })
            CheckOne(backend, dtype, seed++);
    }

    private static void CheckOne(CudaBackend backend, DType dtype, int seed)
    {
        string name = dtype.Name;
        Assert.True(backend.SupportsResidentQuant(dtype), $"{name} has no CUDA dequant kernel");
        using Tensor packed = CudaBackendSharedHelperHashTests.QuantWeight(dtype, 64, 1024, seed);

        using Tensor cpu = GgufDequantizer.Dequantize(packed, DType.F32);
        using Tensor gpu = backend.DequantizeToF32(packed);

        ReadOnlySpan<float> want = cpu.AsReadOnlySpan<float>();
        ReadOnlySpan<float> got = gpu.AsReadOnlySpan<float>();
        Assert.Equal(want.Length, got.Length);
        for (int i = 0; i < want.Length; i++)
        {
            short expected = BitConverter.HalfToInt16Bits((Half)want[i]);
            short actual = BitConverter.HalfToInt16Bits((Half)got[i]);
            // Same sign and at most one F16 code apart.
            Assert.True(expected == actual || ((expected ^ actual) >= 0 && Math.Abs(expected - actual) <= 1),
                $"{name}[{i}]: GPU {got[i]} against CPU {want[i]}");
        }
    }
}
