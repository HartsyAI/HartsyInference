using HartsyInference.Audio.Models.MagentaRt;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Audio.Tests.MagentaRt;

/// <summary>The tiny depthformer on CUDA and Vulkan, on its BF16 weights, against upstream and against the CPU, with every
/// codebook's greedy pick equal to upstream's. Reported as skipped, never passed, when the device does not open.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class MagentaDepthformerGpuTests(ITestOutputHelper log) : IDisposable
{
    // CUDA's decode-sized products of a BF16 weight keep the activation in F32: 3.3e-6 from upstream on an RTX 3060.
    private const float Tolerance = 1e-3f;

    // Vulkan computes a product with a 16-bit weight in F16 (numerics.vkF16Gemm, on by default), rounding the activation to
    // 11 bits. Measured on an RTX 3060 and an RTX 4090 alike: output 3.96e-3 (|output| up to 17.4) and logits 3.24e-3
    // from upstream, against 3.8e-6 for the same Vulkan run on the weights widened to F32. The smallest gap between
    // upstream's two best logits of a codebook is 1.02e-2, so the picks stay upstream's (asserted below).
    private const float VulkanF16GemmTolerance = 5e-3f;

    private readonly MagentaTinyDepthformer _tiny = new();

    public void Dispose() => _tiny.Dispose();

    [CudaDeviceFact]
    public void Cuda_TeacherForcedFramesMatchUpstreamAndTheCpu()
    {
        using IBackend cuda = GpuDevices.OpenCuda();
        Check(cuda, widen: false, Tolerance);
    }

    [VulkanDeviceFact]
    public void Vulkan_TeacherForcedFramesMatchUpstreamAndTheCpu()
    {
        using IBackend vulkan = GpuDevices.OpenVulkan();
        Check(vulkan, widen: false, VulkanF16GemmTolerance);
    }

    /// <summary>The same Vulkan run on F32 weights: every product in F32, so the F16 rounding is the whole of the gap above.</summary>
    [VulkanDeviceFact]
    public void Vulkan_OnF32WeightsMatchesWithinTheF32Bound()
    {
        using IBackend vulkan = GpuDevices.OpenVulkan();
        Check(vulkan, widen: true, Tolerance);
    }

    private void Check(IBackend device, bool widen, float tolerance)
    {
        MagentaDepthformerRun.Differences cpu;
        using (CpuBackend backend = new())
            cpu = MagentaDepthformerRun.Run(backend, _tiny, widen);
        MagentaDepthformerRun.Differences gpu = MagentaDepthformerRun.Run(device, _tiny, widen);
        float output = MaxDiff(gpu.Values.TemporalOutput, cpu.Values.TemporalOutput);
        float logits = MaxDiff(gpu.Values.Logits, cpu.Values.Logits);
        int mismatches = PickMismatches(gpu.Values.Logits, gpu.Values.WindowLogits);
        log.WriteLine($"against upstream: output {gpu.TemporalOutput:E2}, logits {gpu.Logits:E2}; against the CPU: output {output:E2}, " +
            $"logits {logits:E2}; window {gpu.Window:E2}; picks unlike upstream's {mismatches}");
        Assert.True(gpu.TemporalOutput < tolerance && gpu.Logits < tolerance, "against upstream");
        Assert.True(output < tolerance && logits < tolerance, "against the CPU");
        Assert.True(gpu.Window < Tolerance, "window against full");
        Assert.Equal(0, mismatches);
    }

    /// <summary>Depth steps where the best id of the full <paramref name="logits"/>, or of the windowed logits the sampler
    /// reads (<paramref name="windows"/>, one codebook each), is not the best of upstream's logits for that codebook.</summary>
    private int PickMismatches(float[] logits, float[] windows)
    {
        MagentaDepthformerConfig c = _tiny.Config;
        int mismatches = 0;
        for (int step = 0; step < _tiny.Steps * c.Codebooks; step++)
        {
            int q = step % c.Codebooks;
            int at = (step * c.OutputVocab) + c.CodebookStart(q);
            int upstream = ArgMax(_tiny.DepthLogits.AsSpan(at, c.CodebookSize));
            bool full = ArgMax(logits.AsSpan(at, c.CodebookSize)) != upstream;
            bool window = ArgMax(windows.AsSpan(step * c.CodebookSize, c.CodebookSize)) != upstream;
            if (full || window) mismatches++;
        }
        return mismatches;
    }

    private static int ArgMax(ReadOnlySpan<float> values)
    {
        int best = 0;
        for (int i = 1; i < values.Length; i++)
        {
            if (values[i] > values[best]) best = i;
        }
        return best;
    }

    private static float MaxDiff(float[] a, float[] b) => a.Zip(b).Max(p => MathF.Abs(p.First - p.Second));
}
