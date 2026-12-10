using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Models.Ergo;
using HartsyInference.LLM.Tests.Parity;
using HartsyInference.LLM.Tests.Quant;
using HartsyInference.LLM.Transformer;
using Xunit.Abstractions;

namespace HartsyInference.LLM.Tests.Ergo;

/// <summary>The tiny Ergo checkpoints (both layouts) on a device backend against the same model on the CPU: the packed MXFP4 experts run through the device's MXFP4 linear and the rest of the
/// block through the device's GEMMs, attention and norm kernels.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class ErgoDeviceParityTests(ITestOutputHelper output)
{
    private static string Dir(string name) => Path.Combine(AppContext.BaseDirectory, "Fixtures", "Ergo", "tiny", name);

    private static int[] Tokens()
    {
        using System.Text.Json.JsonDocument document = System.Text.Json.JsonDocument.Parse(File.ReadAllText(Path.Combine(Dir("reference"), "meta.json")));
        return [.. document.RootElement.GetProperty("tokens").EnumerateArray().Select(static t => t.GetInt32())];
    }

    private static float[] Logits(string layout, IBackend backend)
    {
        // Widened to F32 for every backend, so the comparison is the device's kernels and not a weight-dtype choice.
        using ErgoHfLoader loader = ErgoHfLoader.Load(Dir(layout), new ErgoLoadOptions { WidenToF32 = true });
        using GenericTransformer model = loader.CreateTransformer();
        int[] tokens = Tokens();
        int layers = loader.Config.NumHiddenLayers;
        using KvCache cache = new(layers, 1, loader.Config.NumKeyValueHeads, loader.Config.HeadDim);
        using Tensor hidden = model.ForwardStaged(LlmPlacement.Single(backend, layers), tokens, 0, cache);
        using Tensor logits = model.ProjectLogits(backend, hidden, tokens.Length);
        return logits.AsReadOnlySpan<float>().ToArray();
    }

    private float Gap(string layout, IBackend device)
    {
        using CpuBackend cpu = new();
        float[] want = Logits(layout, cpu), got = Logits(layout, device);
        Assert.Equal(want.Length, got.Length);
        float worst = 0;
        for (int i = 0; i < want.Length; i++) worst = MathF.Max(worst, MathF.Abs(want[i] - got[i]));
        output.WriteLine($"{device.GetType().Name} {layout}: largest logit difference from the CPU {worst:E2}");
        return worst;
    }

    [CudaTheory]
    [InlineData("bf16")]
    [InlineData("mxfp4")]
    public void Cuda_MatchesTheCpu_WithExactGemms(string layout)
    {
        using HartsyInference.Cuda.CudaBackend backend = new(0, CudaPtxDirectory.Resolve());
        if (layout == "mxfp4") PackedMxfp4CudaTests.RequireDeviceKernel(backend);
        using ExactGemmScope exact = new(backend);

        Assert.True(Gap(layout, backend) <= 1e-3f);
    }

    [CudaTheory]
    [InlineData("bf16")]
    [InlineData("mxfp4")]
    public void Cuda_DefaultGemms_StayWithinTheRoundingBound(string layout)
    {
        using HartsyInference.Cuda.CudaBackend backend = new(0, CudaPtxDirectory.Resolve());

        // CUDA's default rounds dense GEMM operands; the bound is what that costs on 8 layers of this size, far below the 1e0 a wrong convention produces.
        Assert.True(Gap(layout, backend) <= 5e-2f);
    }

    [VulkanTheory]
    [InlineData("bf16")]
    [InlineData("mxfp4")]
    public void Vulkan_MatchesTheCpu(string layout)
    {
        using HartsyInference.Vulkan.VulkanBackend backend = new();

        Assert.True(Gap(layout, backend) <= 1e-3f);
    }
}
