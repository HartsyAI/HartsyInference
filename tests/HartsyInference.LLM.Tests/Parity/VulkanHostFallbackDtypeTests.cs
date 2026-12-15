using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Vulkan;
using Xunit;

namespace HartsyInference.LLM.Tests.Parity;

/// <summary>Ops Vulkan hands to the host: a 16-bit weight is converted there and a 16-bit activation is refused, as on the CPU backend.
/// Reported as skipped when no Vulkan device is present.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class VulkanHostFallbackDtypeTests
{
    [VulkanFact]
    public void Conv3dConvertsABf16WeightAndBias()
    {
        using IBackend device = new VulkanBackend();
        using IBackend host = new CpuBackend();
        using Tensor input = Random(1, 1, 3, 3, 5, 5), weight = Random(2, 4, 3, 3, 3, 3).CastTo(DType.BF16), bias = Random(3, 4).CastTo(DType.BF16);
        using Tensor wideWeight = weight.CastTo(DType.F32), wideBias = bias.CastTo(DType.F32);
        using Tensor expected = new(new TensorShape([1L, 4, 3, 5, 5]), DType.F32), actual = new(expected.Shape, DType.F32);

        host.Conv3d(expected, input, wideWeight, wideBias, 1, 1, 1, 1, 1, 1);
        device.Conv3d(actual, input, weight, bias, 1, 1, 1, 1, 1, 1);

        Assert.Equal(expected.AsReadOnlySpan<float>().ToArray(), actual.AsReadOnlySpan<float>().ToArray());
    }

    [VulkanFact]
    public void ReflectPaddingRefusesA16BitClip()
    {
        using IBackend device = new VulkanBackend();
        using Tensor clip = Random(1, 1, 2, 2, 4, 4).CastTo(DType.BF16), padded = new(new TensorShape([2L, 2, 6, 6]), DType.F32);

        Assert.ThrowsAny<Exception>(() => device.BuildPaddedFrames(padded, clip, cache: null, zeroPad: 0, padH: 1, padW: 1, reflectSpatial: true));
    }

    private static Tensor Random(int seed, params long[] shape)
    {
        Random random = new(seed);
        Tensor tensor = new(new TensorShape(shape), DType.F32);
        foreach (ref float value in tensor.AsSpan<float>()) value = (float)(random.NextDouble() * 2 - 1);
        return tensor;
    }
}
