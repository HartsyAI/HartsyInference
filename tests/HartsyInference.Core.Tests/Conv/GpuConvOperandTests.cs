using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.Tests.Shared;
using HartsyInference.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Core.Tests.Conv;

/// <summary>Storage contracts of the CUDA Conv3d float pointers and Vulkan Conv1d shader bindings.</summary>
public sealed class GpuConvOperandTests(ITestOutputHelper output)
{
    [Fact]
    public void CudaConv3dRejectsNarrowBiasAndWrongChannelCounts()
    {
        using Tensor x = new(new TensorShape([1, 1, 2, 2, 2]), DType.F32);
        using Tensor w = new(new TensorShape([2, 1, 1, 1, 1]), DType.F32);
        using Tensor y = new(new TensorShape([1, 2, 2, 2, 2]), DType.F32);
        using Tensor shortBias = new(new TensorShape(1), DType.F32);
        foreach (DType dtype in new[] { DType.F16, DType.BF16 })
        {
            using Tensor narrow = new(new TensorShape(2), dtype);
            Assert.Throws<NotSupportedException>(() => CudaBackend.ValidateConv3dOperands(y, x, w, narrow));
        }
        Assert.Throws<ArgumentException>(() => CudaBackend.ValidateConv3dOperands(y, x, w, shortBias));
        Assert.Throws<ArgumentException>(() => CudaBackend.ValidateConv3dOperands(x, x, w, null));
        CudaBackend.ValidateConv3dOperands(y, x, w, null);
    }

    [Fact]
    public void VulkanConv1dRejectsIncompatibleStorageAndGroups()
    {
        using Tensor x = new(new TensorShape(1, 2, 5), DType.F32);
        using Tensor half = new(x.Shape, DType.F16);
        using Tensor w = new(new TensorShape(2, 1, 1), DType.F32);
        using Tensor invalidWeight = new(w.Shape, DType.I32);
        using Tensor invalidBias = new(new TensorShape(2), DType.I32);
        using Tensor shortBias = new(new TensorShape(1), DType.F32);
        Assert.Throws<NotSupportedException>(() => VulkanBackend.ValidateConv1dOperands(x, half, w, null, 2));
        Assert.Throws<NotSupportedException>(() => VulkanBackend.ValidateConv1dOperands(half, half, w, null, 2));
        Assert.Throws<NotSupportedException>(() => VulkanBackend.ValidateConv1dOperands(x, x, invalidWeight, null, 2));
        Assert.Throws<NotSupportedException>(() => VulkanBackend.ValidateConv1dOperands(x, x, w, invalidBias, 2));
        Assert.Throws<ArgumentException>(() => VulkanBackend.ValidateConv1dOperands(x, x, w, shortBias, 2));
        Assert.Throws<ArgumentException>(() => VulkanBackend.ValidateConv1dOperands(x, x, w, null, 0));
        Assert.Throws<ArgumentException>(() => VulkanBackend.ValidateConv1dOperands(x, x, w, null, 1));
        VulkanBackend.ValidateConv1dOperands(x, x, w, null, 2);
    }

    [CudaDeviceFact]
    [Trait("Category", "GpuIntegration")]
    public void CudaConv3dReadsOneFloatPerChannel()
    {
        using CudaBackend backend = GpuDevices.OpenCuda();
        using Tensor x = Values(new TensorShape([1, 1, 2, 1, 2]), DType.F32, [1, 2, 3, 4]);
        using Tensor w = Values(new TensorShape([2, 1, 1, 1, 1]), DType.F32, [2, -1]);
        using Tensor b = Values(new TensorShape(2), DType.F32, [0.5f, -1]);
        using Tensor y = new(new TensorShape([1, 2, 2, 1, 2]), DType.F32);
        backend.Conv3d(y, x, w, b, 1, 1, 1, 0, 0, 0);
        Assert.Equal(new float[] { 2.5f, 4.5f, 6.5f, 8.5f, -2, -3, -4, -5 }, y.AsReadOnlySpan<float>().ToArray());
    }

    [VulkanDeviceFact]
    [Trait("Category", "GpuIntegration")]
    public void VulkanConv1dReadsNativeAndBfloatParameters()
    {
        using VulkanBackend backend = GpuDevices.OpenVulkan();
        CheckConv1d(backend, DType.F32, DType.F32, DType.F32);
        if (!backend.Vk.ShaderInt16 || !backend.Vk.Storage16Bit)
        {
            using Tensor x = new(new TensorShape(1, 2, 3), DType.F32);
            using Tensor y = new(x.Shape, DType.F32);
            using Tensor w = new(new TensorShape(2, 1, 1), DType.BF16);
            NotSupportedException error = Assert.Throws<NotSupportedException>(() => backend.Conv1d(y, x, w, null, 1, 0, 0, 1, 2));
            Assert.Contains("shaderInt16", error.Message);
            output.WriteLine(error.Message);
            return;
        }
        CheckConv1d(backend, DType.F32, DType.BF16, DType.BF16);
    }

    [VulkanF16DeviceFact]
    [Trait("Category", "GpuIntegration")]
    public void VulkanConv1dReadsFloatBiasInTheHalfShaderAndWidensHalfParameters()
    {
        using VulkanBackend backend = GpuDevices.OpenVulkan();
        CheckConv1d(backend, DType.F16, DType.F16, DType.F32);
        CheckConv1d(backend, DType.F16, DType.F16, DType.F16);
        CheckConv1d(backend, DType.F32, DType.F16, DType.F16);
    }

    private void CheckConv1d(VulkanBackend backend, DType activationType, DType weightType, DType biasType)
    {
        using Tensor x = Values(new TensorShape(1, 2, 3), activationType, [1, 2, 3, -1, 0, 1]);
        using Tensor w = Values(new TensorShape(2, 1, 1), weightType, [2, -1]);
        using Tensor b = Values(new TensorShape(2), biasType, [0.5f, -1]);
        backend.PreloadWeights([x, w, b]);
        foreach (bool cache in new[] { false, true })
        {
            backend.CacheWeightCasts = cache;
            using Tensor y = new(x.Shape, activationType);
            bool capture = !cache && backend.StepGraphSupported;
            if (capture) backend.StepGraphBegin();
            try
            {
                backend.Conv1d(y, x, w, b, 1, 0, 0, 1, 2);
                if (capture)
                {
                    backend.StepGraphEndAndLaunch();
                    backend.StepGraphLaunch();
                }
                using Tensor actual = y.CastTo(DType.F32);
                Assert.Equal(new float[] { 2.5f, 4.5f, 6.5f, 0, -1, -2 }, actual.AsReadOnlySpan<float>().ToArray());
                output.WriteLine($"Conv1d {activationType.Name}, weight {weightType.Name}, bias {biasType.Name}, "
                    + $"cache {cache}, graph replay {capture}.");
            }
            finally
            {
                if (capture) backend.StepGraphReset();
            }
        }
        backend.FreeWeights([x, w, b]);
    }

    private static Tensor Values(TensorShape shape, DType dtype, ReadOnlySpan<float> values)
    {
        using Tensor source = new(shape, DType.F32);
        values.CopyTo(source.AsSpan<float>());
        return source.CastTo(dtype);
    }
}
