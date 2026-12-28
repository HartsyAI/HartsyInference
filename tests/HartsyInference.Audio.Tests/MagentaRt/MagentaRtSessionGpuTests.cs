using HartsyInference.Audio.Models.MagentaRt;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Audio.Tests.MagentaRt;

/// <summary>A greedy tiny text-to-music session on CUDA and Vulkan against the same session on the CPU: equal codes and audio
/// within a few 16-bit steps. Reported as skipped, never passed, when the device does not open.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class MagentaRtSessionGpuTests(ITestOutputHelper log) : IDisposable
{
    // The decoder's GPU sums differ in order; after the 16-bit grid that is at most a step or two.
    private const float AudioTolerance = 3f / 32768;

    private readonly MagentaTinySessionRun _run = new();

    public void Dispose() => _run.Dispose();

    [CudaDeviceFact]
    public void Cuda_GreedySessionMatchesTheCpu()
    {
        using IBackend cuda = GpuDevices.OpenCuda();
        Check(cuda);
    }

    [VulkanDeviceFact]
    public void Vulkan_GreedySessionMatchesTheCpu()
    {
        using IBackend vulkan = GpuDevices.OpenVulkan();
        Check(vulkan);
    }

    private void Check(IBackend device)
    {
        // Greedy, so the codes depend on the logits alone and not on a draw.
        MagentaRtSessionOptions options = MagentaTinySessionRun.Options(seed: 0) with { Temperature = 0f };
        MagentaTinySessionRun.Output cpu;
        using (CpuBackend backend = new())
            cpu = _run.Run(backend, options, 8, chunk: 1);
        // Reproduce AudioRuntime finishing a different request between frame calls.
        MagentaTinySessionRun.Output gpu = _run.Run(device, options, 8, chunk: 1,
            between: (_, completed) =>
            {
                if (completed is 1 or 4) device.FreeActivations();
            });
        float audio = cpu.Audio.Zip(gpu.Audio).Max(p => MathF.Abs(p.First - p.Second));
        log.WriteLine($"codes equal: {cpu.Codes.SequenceEqual(gpu.Codes)}; audio max |diff| {audio:E2}");
        Assert.Equal(cpu.Codes, gpu.Codes);
        Assert.True(audio <= AudioTolerance, $"audio differs by {audio:E2}");
    }
}
