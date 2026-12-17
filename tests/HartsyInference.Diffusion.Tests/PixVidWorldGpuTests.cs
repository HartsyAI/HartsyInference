using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The tiny PixVid world model on a GPU through upstream's own rollout (<see cref="Parity.PixVidWorldParityTests"/>), past the end of its window.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class PixVidWorldGpuTests(ITestOutputHelper output)
{
    [CudaDeviceFact]
    public void Cuda_MatchesUpstream() => Compare(GpuDevices.OpenCuda, exact: true, null, 2e-5);

    [CudaDeviceFact]
    public void Cuda_WithDefaultArithmeticAndABf16Window_StaysWithinItsTolerance() => Compare(GpuDevices.OpenCuda, exact: false, DType.BF16, 1e-2);

    [VulkanDeviceFact]
    public void Vulkan_MatchesUpstream() => Compare(GpuDevices.OpenVulkan, exact: true, null, 2e-5);

    [VulkanDeviceFact]
    public void Vulkan_WithDefaultArithmeticAndABf16Window_StaysWithinItsTolerance() => Compare(GpuDevices.OpenVulkan, exact: false, DType.BF16, 1e-2);

    private void Compare(Func<IBackend> open, bool exact, DType? storage, double tolerance)
    {
        // Exact means F32 products and F32 attention. By default both backends compute some of them in F16 or TF32.
        KnobProfile profile = KnobProfile.Create("pixvid-world-parity");
        if (exact)
            profile = profile.With(EngineKnobs.SdpaNoF16, true).With(EngineKnobs.VkF16Gemm, false).With(EngineKnobs.VkCoopmat2, false);
        // The backend reads these when it is built.
        using IDisposable knobs = KnobProfileScope.Push(profile);
        using IBackend backend = open();
        backend.HighPrecisionGemm = exact;
        using PixVidWorldReference reference = new();
        List<string> failures = [];
        foreach (string rollout in (string[])["clean", "noisy"])
        {
            foreach (bool stages in (bool[])[true, false])
            {
                foreach ((string stage, double error) in reference.Replay(backend, rollout, stages, storage))
                {
                    output.WriteLine($"{rollout}, {(stages ? "stage dumps" : "plain")}, {stage}: {error:E2}");
                    if (!(error <= tolerance)) failures.Add($"{rollout} {stage} {error:E3}");
                }
            }
        }
        Assert.True(failures.Count == 0, $"over {tolerance:E0}: {string.Join("; ", failures)}");
    }
}
