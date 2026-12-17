using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Audio.Tests.MagentaRt;

/// <summary>The tiny depthformer on CUDA and Vulkan, on its BF16 weights, against upstream and against the CPU. Reported as skipped,
/// never passed, when the device does not open.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class MagentaDepthformerGpuTests(ITestOutputHelper log) : IDisposable
{
    private const float Tolerance = 1e-3f;

    private readonly MagentaTinyDepthformer _tiny = new();

    public void Dispose() => _tiny.Dispose();

    [CudaDeviceFact]
    public void Cuda_TeacherForcedFramesMatchUpstreamAndTheCpu()
    {
        using IBackend cuda = GpuDevices.OpenCuda();
        Check(cuda);
    }

    [VulkanDeviceFact]
    public void Vulkan_TeacherForcedFramesMatchUpstreamAndTheCpu()
    {
        using IBackend vulkan = GpuDevices.OpenVulkan();
        Check(vulkan);
    }

    private void Check(IBackend device)
    {
        MagentaDepthformerRun.Differences cpu;
        using (CpuBackend backend = new())
            cpu = MagentaDepthformerRun.Run(backend, _tiny, widen: false);
        MagentaDepthformerRun.Differences gpu = MagentaDepthformerRun.Run(device, _tiny, widen: false);
        float output = MaxDiff(gpu.Values.TemporalOutput, cpu.Values.TemporalOutput);
        float logits = MaxDiff(gpu.Values.Logits, cpu.Values.Logits);
        log.WriteLine($"against upstream: output {gpu.TemporalOutput:E2}, logits {gpu.Logits:E2}; against the CPU: output {output:E2}, " +
            $"logits {logits:E2}; window {gpu.Window:E2}");
        Assert.True(gpu.TemporalOutput < Tolerance && gpu.Logits < Tolerance, "against upstream");
        Assert.True(output < Tolerance && logits < Tolerance, "against the CPU");
        Assert.True(gpu.Window < Tolerance, "window against full");
    }

    private static float MaxDiff(float[] a, float[] b) => a.Zip(b).Max(p => MathF.Abs(p.First - p.Second));
}
