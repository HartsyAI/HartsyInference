using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Recipes.Image;
using HartsyInference.ModelAssets.Registry;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.Engine.Tests;

/// <summary>A raw local path to the real Ming-Image DiT resolves to the <c>ming-image</c> family and its recipe, through the same
/// family function the engine uses for <c>--model-path</c>. Reads tensor headers only. Skipped when the file is absent.</summary>
public sealed class MingRawPathFamilyTests
{
    private const string DitPath = @"E:\Models\Ming-Image\diffusion_models\ming_image_0.2_design_int8_convrot.safetensors";

    [PresentFileFact(DitPath)]
    [Trait("Category", "Integration")]
    public void RawPathToTheMingDit_ResolvesToTheMingImageFamilyAndRecipe()
    {
        // The CLI's spec for a raw path: no catalog entry, no requested id, the file as the local path.
        ModelSpec spec = new()
        {
            Requested = string.Empty,
            Modality = Modality.Image,
            LocalPath = DitPath,
        };

        string family = InferenceEngine.ResolveFamilyId(spec);

        Assert.Equal("ming-image", family);
        Assert.Equal(ModelArchitecture.MingImage, PipelineFactory.DetectArchitecture(DitPath));
        Assert.IsType<MingImageRecipe>(RecipeRegistry.Resolve(family));
    }
}
