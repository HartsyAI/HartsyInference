using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Cuda;
using HartsyInference.LLM.Ssm;
using HartsyInference.LLM.Tests.Parity;
using HartsyInference.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.LLM.Tests.Ssm;

/// <summary>The tiny ACE Music V1 Flash language model on the GPU backends against upstream's logits: the loop boundary, the prefill and the single-token device steps.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class AceFlashLoopGpuTests(ITestOutputHelper output)
{
    [CudaTheory]
    [InlineData(true, 1e-5)]
    [InlineData(false, 1e-2)]
    public void Logits_OnCuda_MatchUpstream(bool exactGemm, double tolerance)
    {
        KnobProfile knobs = KnobProfile.Create(exactGemm ? "ace-flash-exact" : "ace-flash-default");
        if (exactGemm) knobs = knobs.With(EngineKnobs.NoTf32, true).With(EngineKnobs.SdpaNoTf32, true);
        using IDisposable _ = knobs.Push();   // construction knobs are read when the backend is built
        using CudaBackend cuda = new(0, CudaPtxDirectory.Resolve());
        using IDisposable? exact = exactGemm ? new ExactGemmScope(cuda) : null;
        Check(cuda, tolerance);
    }

    [VulkanFact]
    public void Logits_OnVulkan_MatchUpstream()
    {
        using VulkanBackend vulkan = new();
        Check(vulkan, 1e-3);
    }

    private void Check(IBackend backend, double tolerance)
    {
        using AceFlashTinyModel fixture = new();
        using Qwen35Model model = fixture.Build(2);
        backend.PreloadWeights(model.EnumerateWeights());
        (double pass, double cached) = fixture.Compare(backend, model, 2);
        output.WriteLine($"one pass {pass:E2}, prefill and steps {cached:E2}");
        Assert.True(pass < tolerance && cached < tolerance, $"one pass relRMS {pass:E2}, prefill and steps worst {cached:E2}, bound {tolerance:G1}");
    }
}
