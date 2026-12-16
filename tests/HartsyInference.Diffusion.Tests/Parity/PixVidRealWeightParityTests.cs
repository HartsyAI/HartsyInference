using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Cuda;
using HartsyInference.Tests.Shared;
using HartsyInference.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests.Parity;

/// <summary>The released PixVid 1.3B transformer against upstream's F32 run on a 96x128, three-frame input, at timesteps 999, 400 and
/// 20 (the last under the 0.05 noise floor). Set <c>HARTSY_PIXVID_1P3B</c> to the checkpoint and <c>HARTSY_PIXVID_1P3B_REFERENCE</c>
/// to the file that <c>tests/python-reference/pixvid/dump_pixvid.py real</c> writes.</summary>
[Trait("Category", "Integration")]
public sealed class PixVidRealWeightParityTests(ITestOutputHelper output)
{
    private const string Weights = "HARTSY_PIXVID_1P3B";
    private const string Reference = "HARTSY_PIXVID_1P3B_REFERENCE";
    private static readonly int[] _timesteps = [999, 400, 20];

    [RealWeightsFact(Weights, Reference)]
    public void EveryStageMatchesUpstreamOnTheCpu()
    {
        using CpuBackend backend = new();
        Compare(backend, 1e-4);
    }

    [CudaRealWeightsFact(Weights, Reference)]
    [Trait("Category", "GpuIntegration")]
    public void EveryStageMatchesUpstreamOnCuda()
    {
        using CudaBackend backend = GpuDevices.OpenCuda();
        Compare(backend, 1e-2);
    }

    [VulkanRealWeightsFact(Weights, Reference)]
    [Trait("Category", "GpuIntegration")]
    public void EveryStageMatchesUpstreamOnVulkan()
    {
        using VulkanBackend backend = GpuDevices.OpenVulkan();
        Compare(backend, 5e-3);
    }

    private void Compare(IBackend backend, double tolerance)
    {
        using PixVidReference reference = new(Environment.GetEnvironmentVariable(Weights)!, Environment.GetEnvironmentVariable(Reference)!);
        Assert.Equal((1536, 12, 30, 8960),
            (reference.Config.InnerDim, reference.Config.NumHeads, reference.Config.NumLayers, reference.Config.FfnDim));
        List<string> failures = [];
        foreach (int timestep in _timesteps)
        {
            foreach ((string stage, double error) in reference.Compare(backend, $"f32.{timestep}", $"{timestep}.x", [timestep]))
            {
                output.WriteLine($"t={timestep} {stage}: {error:E2}");
                if (!(error <= tolerance)) failures.Add($"t={timestep} {stage} {error:E3}");
            }
        }
        Assert.True(failures.Count == 0, $"over {tolerance:E0}: {string.Join("; ", failures)}");
    }
}
