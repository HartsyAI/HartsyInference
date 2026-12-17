using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The tiny PixVid model sampled on a GPU through the generation's own pipeline (weight placement, device-resident sample, gamut clip)
/// against upstream's samples.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class PixVidSamplingGpuTests(ITestOutputHelper output)
{
    [CudaDeviceFact]
    public void Cuda_EverySampleMatchesUpstream() => Compare(GpuDevices.OpenCuda);

    [VulkanDeviceFact]
    public void Vulkan_EverySampleMatchesUpstream() => Compare(GpuDevices.OpenVulkan);

    private void Compare(Func<IBackend> open)
    {
        // F32 products and attention, which is the arithmetic upstream's recording used.
        KnobProfile profile = KnobProfile.Create("pixvid-sampling").With(EngineKnobs.SdpaNoF16, true).With(EngineKnobs.VkF16Gemm, false)
            .With(EngineKnobs.VkCoopmat2, false).With(EngineKnobs.WanF16, false);
        using IDisposable knobs = KnobProfileScope.Push(profile);
        using IBackend backend = open();
        backend.HighPrecisionGemm = true;
        List<string> failures = [];
        foreach ((string Name, int Steps, float Shift) run in PixVidSampling.Runs)
        {
            foreach ((string stage, double error) in PixVidSampling.Compare(backend, run))
            {
                output.WriteLine($"{run.Name} {stage}: {error:E2}");
                if (!(error <= (stage == "rgb" ? 1 : 1e-4))) failures.Add($"{run.Name} {stage} {error:E3}");
            }
        }
        Assert.True(failures.Count == 0, string.Join("; ", failures));
    }
}
