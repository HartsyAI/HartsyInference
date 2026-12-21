using HartsyInference.Core.Backends;
using HartsyInference.Cuda;
using HartsyInference.LLM.Tests.Parity;
using HartsyInference.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.LLM.Tests.Dexter1;

/// <summary>The same heads fixture as <see cref="DexterUpstreamParityTests"/> (upstream's <c>HeadsOnly</c> on random weights: patch scores,
/// status, gesture, pointer) run on a GPU backend with the weights preloaded. A lane with no device or kernels is reported as skipped.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class DexterHeadsDeviceParityTests(ITestOutputHelper output)
{
    // Measured on the 3060, 2026-12-16: CUDA 6.0e-7 (scores), 8.7e-11 (status), 2.4e-7 (gesture), 6.0e-8 (pointer); Vulkan 2.4e-7, 8.7e-11,
    // 2.4e-7, 6.0e-8. The bound is 17 times the worst of them.
    private const float ScoreBound = 1e-5f;
    private const float PointerBound = 1e-5f;

    [CudaFact]
    public void Cuda_HeadsMatchUpstream() => Check(() => new CudaBackend(0, CudaPtxDirectory.Resolve()), "CUDA");

    [VulkanFact]
    public void Vulkan_HeadsMatchUpstream() => Check(() => new VulkanBackend(), "Vulkan");

    private void Check(Func<IBackend> makeBackend, string name)
    {
        using IBackend backend = makeBackend();
        bool originalPrecision = backend.HighPrecisionGemm;

        DexterHeadsReference.Differences worst = DexterHeadsReference.Run(backend);

        Assert.Equal(originalPrecision, backend.HighPrecisionGemm);
        output.WriteLine($"{name} heads against upstream: patch scores {worst.Scores:E3}, status {worst.Status:E3}, gesture {worst.Gesture:E3}, "
            + $"pointer {worst.Pointer:E3}");
        Assert.True(worst.Scores <= ScoreBound, $"{name} patch scores {worst.Scores}");
        Assert.True(worst.Status <= ScoreBound, $"{name} status {worst.Status}");
        Assert.True(worst.Gesture <= ScoreBound, $"{name} gesture {worst.Gesture}");
        Assert.True(worst.Pointer <= PointerBound, $"{name} pointer {worst.Pointer}");
    }
}
