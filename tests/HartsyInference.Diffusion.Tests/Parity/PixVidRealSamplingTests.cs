using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.ModelAssets.Tokenizers;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests.Parity;

/// <summary>The released PixVid 1.3B model over its whole 50-step schedule on a 96x160, five-frame clip: our samples against upstream's F32
/// run, beside upstream's own BF16 run, which is what its users get. First write the text features with
/// <see cref="WritesTheTextFeatures"/> (<c>HARTSY_UMT5</c>, the engine's fp8 umT5-XXL, and <c>HARTSY_PIXVID_EMBEDS</c>, the file to
/// write); then run <c>tests/python-reference/pixvid/dump_sampling.py real</c> on them and set <c>HARTSY_PIXVID_1P3B</c> to the checkpoint and
/// <c>HARTSY_PIXVID_1P3B_SAMPLING</c> to its output.</summary>
[Trait("Category", "Integration")]
public sealed class PixVidRealSamplingTests(ITestOutputHelper output)
{
    private const string Weights = "HARTSY_PIXVID_1P3B";
    private const string Reference = "HARTSY_PIXVID_1P3B_SAMPLING";
    private const string Encoder = "HARTSY_UMT5";
    private const string Embeds = "HARTSY_PIXVID_EMBEDS";
    private const string Prompt = "A red fox runs through fresh snow at sunrise, cinematic lighting.";
    private const int Steps = 50;

    [CudaRealWeightsFact(Encoder)]
    [Trait("Category", "GpuIntegration")]
    public void WritesTheTextFeatures()
    {
        string? path = Environment.GetEnvironmentVariable(Embeds);
        Assert.False(string.IsNullOrEmpty(path), $"Set {Embeds} to the file to write.");
        List<IDisposable> loaders = [];
        try
        {
            (T5TextEncoder encoder, T5Tokenizer tokenizer) = VideoRecipeUtils.LoadUmt5(Environment.GetEnvironmentVariable(Encoder)!, loaders);
            using (encoder)
            using (tokenizer)
            using (IBackend backend = GpuDevices.OpenCuda())
            {
                backend.PreloadWeights(encoder.EnumerateWeights());
                (Tensor prompt, Tensor negative) = VideoRecipeUtils.EncodeWanPrompts(backend, encoder, PixVidRecipe.TextDim,
                    PixVidRecipe.Tokenize(tokenizer, Prompt), PixVidRecipe.Tokenize(tokenizer, WanVideoRecipe.DefaultNegativePrompt));
                using (prompt)
                using (negative)
                {
                    _ = prompt.AsReadOnlySpan<float>();
                    _ = negative.AsReadOnlySpan<float>();
                    SafeTensorsWriter.Save(path, new Dictionary<string, Tensor> { ["prompt"] = prompt, ["negative"] = negative });
                }
            }
        }
        finally
        {
            foreach (IDisposable loader in loaders) loader.Dispose();
        }
    }

    [CudaRealWeightsFact(Weights, Reference)]
    [Trait("Category", "GpuIntegration")]
    public void CudaStaysCloserToUpstreamsF32ThanItsOwnBf16() => Compare(GpuDevices.OpenCuda);

    [VulkanRealWeightsFact(Weights, Reference)]
    [Trait("Category", "GpuIntegration")]
    public void VulkanStaysCloserToUpstreamsF32ThanItsOwnBf16() => Compare(GpuDevices.OpenVulkan);

    private void Compare(Func<IBackend> open)
    {
        using IBackend backend = open();
        using PixVidReference reference = new(Environment.GetEnvironmentVariable(Weights)!, Environment.GetEnvironmentVariable(Reference)!);
        using Tensor promptBatch = reference.Get("prompt"), negativeBatch = reference.Get("negative");
        using Tensor prompt = PixVidSampling.Rows(promptBatch, 0), negative = PixVidSampling.Rows(negativeBatch, 0);

        Dictionary<string, double> ours = PixVidSampling.Compare(backend, reference, ("f32", Steps, 15f), prompt, negative, withUnreadRun: false);

        double upstreams = 0;
        foreach ((string stage, double error) in ours.Where(entry => entry.Key != "rgb"))
        {
            using Tensor f32 = reference.Get($"f32.{stage}"), bf16 = reference.Get($"bf16.{stage}");
            upstreams = PixVidReference.RelativeRms(f32.AsReadOnlySpan<float>(), bf16.AsReadOnlySpan<float>());
            output.WriteLine($"{stage}: ours {error:E2}, upstream's BF16 {upstreams:E2}");
        }
        output.WriteLine($"largest RGB difference from upstream's F32 clip: {ours["rgb"]}");
        Assert.True(ours["final"] < upstreams, $"final clip: ours {ours["final"]:E3}, upstream's BF16 {upstreams:E3}");
    }
}
