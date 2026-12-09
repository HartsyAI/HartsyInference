using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Recipes.Image;
using HartsyInference.Engine.Requests;
using Xunit;

namespace HartsyInference.Engine.Tests;

/// <summary>The refusals of a request run before anything is fetched or loaded. The pipeline here points at a DiT path that does not exist
/// and at a text encoder override that does not exist, so a refusal that came too late would fail on the file instead of the request.</summary>
public sealed class MingImageRefusalOrderTests
{
    private const string MissingDit = @"Z:\does-not-exist\ming_image_0.2_design_int8_convrot.safetensors";
    private const string MissingLing = @"Z:\does-not-exist\ling_mini_2.0.safetensors";

    [Fact]
    public void NegativePrompt_IsRefusedByName_BeforeAnySideModelOrDiTIsTouched()
    {
        using IBackend cpu = new CpuBackend();
        using MingImageRecipePipeline pipeline = new(MissingDit, null, MissingLing, cpu, cpu, [cpu]);
        ImageRequest request = new() { Prompt = "a red apple", NegativePrompt = "blurry" };
        ImageEffectiveSettings settings = new() { Width = 2048, Height = 2048, Steps = 12, CfgScale = 1.0f };

        NotSupportedException error = Assert.Throws<NotSupportedException>(() =>
            pipeline.Generate(request, settings, progress: null, CancellationToken.None));

        Assert.Contains("(NegativePrompt)", error.Message);
        Assert.DoesNotContain("not found", error.Message, StringComparison.OrdinalIgnoreCase);
    }
}
