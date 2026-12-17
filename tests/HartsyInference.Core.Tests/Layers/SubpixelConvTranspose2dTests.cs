using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Layers;
using HartsyInference.Core.Tensors;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.Core.Tests.Layers;

/// <summary>The transposed convolution run as a plain one gives the direct sums of <see cref="IBackend.ConvTranspose2d"/>.</summary>
public sealed class SubpixelConvTranspose2dTests
{
    [Theory]
    [InlineData(2, 2, 0, 0, 2, 2, true)]
    [InlineData(4, 4, 1, 1, 2, 2, true)]
    [InlineData(3, 3, 1, 1, 1, 1, false)]
    [InlineData(3, 4, 1, 1, 1, 2, true)]
    [InlineData(5, 8, 1, 2, 3, 4, true)]
    [InlineData(8, 2, 3, 0, 2, 2, false)]
    public void Cpu_MatchesTheDirectSums(int kernelH, int kernelW, int padH, int padW, int strideH, int strideW, bool bias)
    {
        using CpuBackend cpu = new();
        Check(cpu, new Case(5, 3, 4, 6, kernelH, kernelW, strideH, strideW, padH, padW, bias), 2e-6);
        Check(cpu, new Case(5, 3, 4, 6, kernelH, kernelW, strideH, strideW, padH, padW, bias, Batch: 3), 2e-6);
    }

    [CudaDeviceFact]
    [Trait("Category", "GpuIntegration")]
    public void Cuda_MatchesTheDirectSums()
    {
        using IBackend cuda = GpuDevices.OpenCuda();
        using ExactGemmScope exact = new(cuda);
        foreach (Case c in DeviceCases) Check(cuda, c, 1e-5);
    }

    [VulkanDeviceFact]
    [Trait("Category", "GpuIntegration")]
    public void Vulkan_MatchesTheDirectSums()
    {
        using IBackend vulkan = GpuDevices.OpenVulkan();
        foreach (Case c in DeviceCases) Check(vulkan, c, 1e-5);
    }

    [Fact]
    public void RefusesAKernelThatDoesNotGrowByTheStride()
    {
        using Tensor weight = new(new TensorShape(2, 3, 3, 3), DType.F32);
        Assert.Throws<NotSupportedException>(() => new SubpixelConvTranspose2d(weight, null, 2, 2, 1, 1));
    }

    [Fact]
    public void RefusesWeightsThatAreNotF32()
    {
        using Tensor weight = new(new TensorShape(2, 3, 2, 2), DType.BF16);
        Assert.Throws<NotSupportedException>(() => new SubpixelConvTranspose2d(weight, null, 2, 2, 0, 0));
    }

    [Fact]
    public void RefusesAnInputThatIsNotF32()
    {
        using CpuBackend cpu = new();
        using Tensor weight = new(new TensorShape(2, 3, 2, 2), DType.F32), input = new(new TensorShape(1, 2, 2, 2), DType.BF16);
        using SubpixelConvTranspose2d layer = new(weight, null, 2, 2, 0, 0);
        Assert.Throws<NotSupportedException>(() => layer.Forward(cpu, input));
    }

    private static readonly Case[] DeviceCases =
    [
        new(16, 8, 7, 9, 4, 4, 2, 2, 1, 1, true),
        new(16, 8, 7, 9, 3, 4, 1, 2, 1, 1, true),
        new(6, 4, 5, 3, 3, 6, 1, 4, 1, 1, false),
        new(16, 8, 7, 9, 2, 2, 2, 2, 0, 0, true, Batch: 3),
        new(16, 8, 7, 9, 3, 4, 1, 2, 1, 1, true, Batch: 2),
    ];

    private readonly record struct Case(
        int Inner, int Outer, int Rows, int Columns, int KernelH, int KernelW, int StrideH, int StrideW, int PadH, int PadW, bool Bias, int Batch = 1);

    private static void Check(IBackend backend, Case c, double bound)
    {
        Random random = new(c.KernelH * 100 + c.KernelW);
        using Tensor weight = Values(random, c.Inner, c.Outer, c.KernelH, c.KernelW), input = Values(random, c.Batch, c.Inner, c.Rows, c.Columns);
        using Tensor? bias = c.Bias ? Values(random, c.Outer) : null;
        using Tensor expected = new(new TensorShape(c.Batch, c.Outer, c.Rows * c.StrideH, c.Columns * c.StrideW), DType.F32);
        using (CpuBackend cpu = new())
            ((IBackend)cpu).ConvTranspose2d(expected, input, weight, bias, c.StrideH, c.StrideW, c.PadH, c.PadW);
        using SubpixelConvTranspose2d layer = new(weight, bias, c.StrideH, c.StrideW, c.PadH, c.PadW);
        using Tensor got = layer.Forward(backend, input);
        backend.Sync();
        Assert.Equal(expected.Shape, got.Shape);
        ReadOnlySpan<float> a = got.AsReadOnlySpan<float>(), b = expected.AsReadOnlySpan<float>();
        double error = 0, energy = 0;
        for (int i = 0; i < b.Length; i++)
        {
            error += Math.Pow((double)a[i] - b[i], 2);
            energy += (double)b[i] * b[i];
        }
        Assert.True(Math.Sqrt(error / energy) < bound, $"{c}: relRMS {Math.Sqrt(error / energy):E2}");
    }

    private static Tensor Values(Random random, params long[] shape)
    {
        Tensor tensor = new(new TensorShape(shape), DType.F32);
        foreach (ref float value in tensor.AsSpan<float>()) value = (float)(random.NextDouble() * 2 - 1);
        return tensor;
    }
}
