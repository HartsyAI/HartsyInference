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
    public void Cuda_MatchesUpstream() => Compare(GpuDevices.OpenCuda, exact: true, 1e-4);

    [CudaDeviceFact]
    public void Cuda_WithDefaultArithmetic_StaysWithinItsTolerance() => Compare(GpuDevices.OpenCuda, exact: false, 5e-3);

    [VulkanDeviceFact]
    public void Vulkan_MatchesUpstream() => Compare(GpuDevices.OpenVulkan, exact: true, 1e-4);

    private void Compare(Func<IBackend> open, bool exact, double tolerance)
    {
        // The backend reads the F16 attention switch when it is built.
        using IDisposable knobs = KnobProfileScope.Push(KnobProfile.Create("pixvid-parity").With(EngineKnobs.SdpaNoF16, exact));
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
