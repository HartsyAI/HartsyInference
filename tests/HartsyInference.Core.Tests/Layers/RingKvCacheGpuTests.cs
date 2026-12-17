using HartsyInference.Core.Backends;
using HartsyInference.Core.Layers.Attention;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Core.Tests.Layers;

/// <summary>The ring window with distance-weighted values and sink logits on CUDA and Vulkan against the naive reference: the
/// device append into the slot, the gate row read at the slot's offset, and attention over the wrapped window. Reported as
/// skipped, never passed, when the device does not open.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class RingKvCacheGpuTests(ITestOutputHelper log)
{
    // F32 operands; TF32 GEMMs and the device softmax stay well inside this.
    private const float Tolerance = 1e-3f;

    [CudaDeviceFact]
    public void Cuda_A120StepWeightedWindowMatchesTheFullHistory()
    {
        using IBackend cuda = GpuDevices.OpenCuda();
        Check(cuda);
    }

    [VulkanDeviceFact]
    public void Vulkan_A120StepWeightedWindowMatchesTheFullHistory()
    {
        using IBackend vulkan = GpuDevices.OpenVulkan();
        Check(vulkan);
    }

    private void Check(IBackend backend)
    {
        static float Keep(int d) => DistanceWeightedValues.KeepProbability(0.999f, 0.9f, d);
        float plain = RingKvCacheTests.RunAgainstReference(backend, steps: 120, past: 50, heads: 4, kvHeads: 2, dim: 8,
            sinks: true, weight: null, seed: 11)[0];
        float weighted = RingKvCacheTests.RunAgainstReference(backend, steps: 120, past: 50, heads: 4, kvHeads: 2, dim: 8,
            sinks: true, weight: Keep, seed: 7)[0];
        log.WriteLine($"max |d|: plain {plain:E2}, weighted {weighted:E2}");
        Assert.True(plain < Tolerance, $"plain {plain}");
        Assert.True(weighted < Tolerance, $"weighted {weighted}");
    }
}
