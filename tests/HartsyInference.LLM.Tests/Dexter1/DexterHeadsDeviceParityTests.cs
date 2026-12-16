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
    private const float ScoreBound = 2e-3f;
    private const float PointerBound = 5e-3f;

    [CudaFact]
    public void Cuda_HeadsMatchUpstream() => Check(() => new CudaBackend(0, CudaPtxDirectory.Resolve()), "CUDA");

    [VulkanFact]
    public void Vulkan_HeadsMatchUpstream() => Check(() => new VulkanBackend(), "Vulkan");

    private void Check(Func<IBackend> makeBackend, string name)
    {
        using IBackend backend = makeBackend();

        DexterHeadsReference.Differences worst = DexterHeadsReference.Run(backend);

        output.WriteLine($"{name} heads against upstream: patch scores {worst.Scores:E3}, status {worst.Status:E3}, gesture {worst.Gesture:E3}, "
            + $"pointer {worst.Pointer:E3}");
        Assert.True(worst.Scores <= ScoreBound, $"{name} patch scores {worst.Scores}");
        Assert.True(worst.Status <= ScoreBound, $"{name} status {worst.Status}");
        Assert.True(worst.Gesture <= ScoreBound, $"{name} gesture {worst.Gesture}");
        Assert.True(worst.Pointer <= PointerBound, $"{name} pointer {worst.Pointer}");
    }
}
