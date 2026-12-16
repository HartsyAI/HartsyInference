using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The tiny PixVid model on a GPU against upstream's recorded stages: one timestep for the clip, one per frame, and the head
/// one and three frames at a time. The weights are preloaded, as a generation does.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class PixVidGpuParityTests(ITestOutputHelper output)
{
    [CudaDeviceFact]
    public void Cuda_MatchesUpstream() => Compare(GpuDevices.OpenCuda, exact: true, 2e-5);

    [CudaDeviceFact]
    public void Cuda_WithDefaultArithmetic_StaysWithinItsTolerance() => Compare(GpuDevices.OpenCuda, exact: false, 5e-3);

    [VulkanDeviceFact]
    public void Vulkan_MatchesUpstream() => Compare(GpuDevices.OpenVulkan, exact: true, 2e-5);

    [VulkanDeviceFact]
    public void Vulkan_WithDefaultArithmetic_StaysWithinItsTolerance() => Compare(GpuDevices.OpenVulkan, exact: false, 1e-3);

    private void Compare(Func<IBackend> open, bool exact, double tolerance)
    {
        // Exact means F32 products and F32 attention. By default both backends compute some of them in F16 or TF32.
        KnobProfile profile = KnobProfile.Create("pixvid-parity");
        if (exact)
            profile = profile.With(EngineKnobs.SdpaNoF16, true).With(EngineKnobs.VkF16Gemm, false).With(EngineKnobs.VkCoopmat2, false);
        // The backend reads these when it is built.
        using IDisposable knobs = KnobProfileScope.Push(profile);
        using IBackend backend = open();
        backend.HighPrecisionGemm = exact;
        using PixVidReference reference = PixVidReference.Tiny();
        float[] perFrame = [900f, 400f, 600f, 20f];
        List<string> failures = [];
        Check("uniform", [600f], 0);
        Check("frames", perFrame, 0);
        Check("frames", perFrame, 1);
        Check("frames", perFrame, 3);
        Assert.True(failures.Count == 0, $"over {tolerance:E0}: {string.Join("; ", failures)}");

        void Check(string run, float[] timesteps, int framesPerChunk)
        {
            foreach ((string stage, double error) in reference.Compare(backend, run, "x", timesteps, framesPerChunk))
            {
                output.WriteLine($"{run}, {framesPerChunk} frames a chunk, {stage}: {error:E2}");
                if (!(error <= tolerance)) failures.Add($"{run}/{framesPerChunk} {stage} {error:E3}");
            }
        }
    }
}
