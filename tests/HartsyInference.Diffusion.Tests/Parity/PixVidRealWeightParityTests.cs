using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Cuda;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.Tests.Shared;
using HartsyInference.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests.Parity;

/// <summary>The released PixVid transformers against upstream's F32 run on a 96x128, three-frame input, at timesteps 999 and 20 (under the 0.05
/// noise floor), and 400 for the 1.3B. Set <c>HARTSY_PIXVID_1P3B</c>, <c>HARTSY_PIXVID_14B_480P</c> or <c>HARTSY_PIXVID_14B_960P</c> to the
/// checkpoint (any one shard), and the same name with <c>_REFERENCE</c> to the file that
/// <c>tests/python-reference/pixvid/dump_pixvid.py real</c> writes. A 14B model streams its blocks where they do not fit.</summary>
[Trait("Category", "Integration")]
public sealed class PixVidRealWeightParityTests(ITestOutputHelper output)
{
    private const string Weights = "HARTSY_PIXVID_1P3B";
    private const string Reference = "HARTSY_PIXVID_1P3B_REFERENCE";
    private const string Weights480 = "HARTSY_PIXVID_14B_480P";
    private const string Reference480 = "HARTSY_PIXVID_14B_480P_REFERENCE";
    private const string Weights960 = "HARTSY_PIXVID_14B_960P";
    private const string Reference960 = "HARTSY_PIXVID_14B_960P_REFERENCE";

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

    [CudaRealWeightsFact(Weights480, Reference480)]
    [Trait("Category", "GpuIntegration")]
    public void EveryStageOfThe14B480pMatchesUpstreamOnCuda()
    {
        using CudaBackend backend = GpuDevices.OpenCuda();
        Compare14B(backend, Weights480, Reference480, patch: 16);
    }

    [VulkanRealWeightsFact(Weights480, Reference480)]
    [Trait("Category", "GpuIntegration")]
    public void EveryStageOfThe14B480pMatchesUpstreamOnVulkan()
    {
        using VulkanBackend backend = GpuDevices.OpenVulkan();
        Compare14B(backend, Weights480, Reference480, patch: 16);
    }

    [CudaRealWeightsFact(Weights960, Reference960)]
    [Trait("Category", "GpuIntegration")]
    public void EveryStageOfThe14B960pMatchesUpstreamOnCuda()
    {
        using CudaBackend backend = GpuDevices.OpenCuda();
        Compare14B(backend, Weights960, Reference960, patch: 32);
    }

    [VulkanRealWeightsFact(Weights960, Reference960)]
    [Trait("Category", "GpuIntegration")]
    public void EveryStageOfThe14B960pMatchesUpstreamOnVulkan()
    {
        using VulkanBackend backend = GpuDevices.OpenVulkan();
        Compare14B(backend, Weights960, Reference960, patch: 32);
    }

    private void Compare(IBackend backend, double tolerance) => Compare(backend, tolerance, Weights, Reference, (1536, 12, 30, 8960), 16, [999, 400, 20]);

    private void Compare14B(IBackend backend, string weights, string referenceFile, int patch) =>
        Compare(backend, 1e-2, weights, referenceFile, (5120, 40, 40, 13824), patch, [999, 20]);

    private void Compare(IBackend backend, double tolerance, string weights, string referenceFile, (int, int, int, int) size, int patch, int[] timesteps)
    {
        string checkpoint = Environment.GetEnvironmentVariable(weights)!;
        using PixVidReference reference = new(checkpoint, Environment.GetEnvironmentVariable(referenceFile)!, PixVidRelease.ReadBeside(checkpoint).Pool);
        Assert.Equal(patch, reference.Config.PatchSize.H);
        Assert.Equal(size,
            (reference.Config.InnerDim, reference.Config.NumHeads, reference.Config.NumLayers, reference.Config.FfnDim));
        List<string> failures = [];
        foreach (int timestep in timesteps)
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
