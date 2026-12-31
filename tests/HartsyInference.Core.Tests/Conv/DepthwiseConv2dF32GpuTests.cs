using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.Core.Tests.Conv;

public sealed class DepthwiseConv2dF32GpuTests
{
    [CudaDeviceFact]
    [Trait("Category", "GpuIntegration")]
    public void SevenBySevenMatchesCpuAcrossTilesEdgesAndFallback()
    {
        using CudaBackend gpu = GpuDevices.OpenCuda();
        using CpuBackend cpu = new();
        Check(cpu, gpu, 4, 1, false);
        Check(cpu, gpu, 8, 31, true);
        Check(cpu, gpu, 12, 33, false);
        Check(cpu, gpu, 64, 128, true);
        Check(cpu, gpu, 9, 17, true);
    }

    private static void Check(IBackend cpu, IBackend gpu, int height, int width, bool withBias)
    {
        const int channels = 3;
        using Tensor input = new(new TensorShape(2, channels, height, width), DType.F32);
        using Tensor weight = new(new TensorShape(channels, 1, 7, 7), DType.F32);
        using Tensor? bias = withBias ? new Tensor(new TensorShape(channels), DType.F32) : null;
        using Tensor expected = new(input.Shape, DType.F32);
        using Tensor actual = new(input.Shape, DType.F32);
        // All products and partial sums are exact F32 integers, even with fused multiply-add.
        Random random = new(135);
        foreach (ref float value in input.AsSpan<float>()) value = random.Next(-4, 5);
        foreach (ref float value in weight.AsSpan<float>()) value = random.Next(-3, 4);
        if (bias != null) new float[] { -2, 3, 7 }.CopyTo(bias.AsSpan<float>());
        cpu.Conv2dDepthwise(expected, input, weight, bias, 1, 1, 3, 3);
        gpu.Conv2dDepthwise(actual, input, weight, bias, 1, 1, 3, 3);
        Assert.Equal(expected.AsReadOnlySpan<float>().ToArray(), actual.AsReadOnlySpan<float>().ToArray());
    }
}
