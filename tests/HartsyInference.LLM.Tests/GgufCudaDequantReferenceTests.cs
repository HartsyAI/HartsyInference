using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.ModelAssets.Gguf;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.LLM.Tests;

/// <summary>The CUDA GGUF dequant kernels against the CPU codecs, which <c>GgufQ2KReferenceParityTests</c> ties to gguf-py for Q2_K.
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
        {
            using Tensor packed = CudaBackendSharedHelperHashTests.QuantWeight(dtype, 64, 1024, seed++);
            CheckOne(backend, packed, dtype.Name);
        }
    }

    /// <summary>Q2_K blocks at the edges of its scales: zero and full 4-bit scale and min nibbles, zero, subnormal, negative
    /// and near-F16-maximum <c>d</c> and <c>dmin</c>, and all-zero and all-three quants. Every output stays finite in F16.</summary>
    [CudaDeviceFact]
    public void TheQ2KKernelDecodesEdgeScalesLikeTheCpuCodec()
    {
        (byte Scales, float D, float DMin)[] cases =
        [
            (0x00, 0.01f, 0.01f), (0xFF, 0f, 0f), (0x0F, 0.01f, 0f), (0xF0, 0f, 0.01f), (0xFF, 1000f, 1000f),
            (0xFF, 1455f, 0f), (0xFF, 0f, 4300f), (0xFF, 6e-8f, -6e-8f), (0xFF, -0.5f, -0.25f), (0x5A, 1e-4f, 3e-3f),
        ];
        byte[][] quants = [new byte[64], Enumerable.Repeat((byte)0xFF, 64).ToArray(), Enumerable.Repeat((byte)0xE4, 64).ToArray()];
        Random rng = new(7);
        int blockBytes = DType.Q2_K.BlockByteSize;
        using Tensor packed = new(new TensorShape(cases.Length * (quants.Length + 1), DType.Q2_K.BlockElementCount), DType.Q2_K);
        Span<byte> bytes = packed.AsSpan<byte>();
        int block = 0;
        foreach ((byte scales, float d, float dMin) in cases)
        {
            for (int q = 0; q <= quants.Length; q++, block++)
            {
                Span<byte> one = bytes.Slice(block * blockBytes, blockBytes);
                one[..16].Fill(scales);
                if (q < quants.Length) quants[q].CopyTo(one.Slice(16, 64));
                else rng.NextBytes(one.Slice(16, 64));
                BitConverter.TryWriteBytes(one.Slice(80, 2), (Half)d);
                BitConverter.TryWriteBytes(one.Slice(82, 2), (Half)dMin);
            }
        }
        using CudaBackend backend = GpuDevices.OpenCuda();
        CheckOne(backend, packed, "Q2_K edge");
    }

    private static void CheckOne(CudaBackend backend, Tensor packed, string name)
    {
        Assert.True(backend.SupportsResidentQuant(packed.DType), $"{name} has no CUDA dequant kernel");
        using Tensor cpu = GgufDequantizer.Dequantize(packed, DType.F32);
        using Tensor gpu = backend.DequantizeToF32(packed);

        ReadOnlySpan<float> want = cpu.AsReadOnlySpan<float>();
        ReadOnlySpan<float> got = gpu.AsReadOnlySpan<float>();
        Assert.Equal(want.Length, got.Length);
        for (int i = 0; i < want.Length; i++)
            Assert.True(Math.Abs(OrderedHalf(want[i]) - OrderedHalf(got[i])) <= 1, $"{name}[{i}]: GPU {got[i]} against CPU {want[i]}");
    }

    /// <summary>F16 code of a value on a signed integer line where adjacent F16 values differ by one and both zeros map to 0.</summary>
    private static int OrderedHalf(float value)
    {
        short bits = BitConverter.HalfToInt16Bits((Half)value);
        return bits < 0 ? -(bits & 0x7FFF) : bits;
    }
}
