using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Recipes.Image;
using HartsyInference.Engine.Registry;
using HartsyInference.ModelAssets.Metadata;
using HartsyInference.ModelAssets.Registry;
using Xunit;

namespace HartsyInference.Engine.Tests;

/// <summary>Ovis-Image's registry entry, upstream defaults, catalog pins and architecture detection.</summary>
public sealed class OvisImageRecipeTests
{
    [Fact]
    public void TheRegistryResolvesTheRecipeWithUpstreamDefaults()
    {
        IArchitectureRecipe? recipe = RecipeRegistry.Resolve("ovis-image");

        Assert.IsType<OvisImageRecipe>(recipe);
        Assert.Equal("ovis-image", recipe!.Name);
        // The model card's diffusers and PyTorch examples: 50 steps, CFG 5.0, 1024x1024.
        Assert.Equal(50, recipe.Defaults.Steps);
        Assert.Equal(5.0f, recipe.Defaults.CfgScale);
        Assert.Equal((1024, 1024), (recipe.Defaults.Width, recipe.Defaults.Height));
        // Only what the pipeline applies is declared.
        Assert.Equal(ImageFeatures.SeamlessTiling | ImageFeatures.VariationSeed, recipe.Supports);
        Assert.Equal("separate", recipe.Prompt!.Negative);
    }

    [Fact]
    public void TheCatalogEntryPinsEveryAssetFromTheComfyRepack()
    {
        CatalogEntry entry = ModelCatalog.Find("ovis-image")!;

        Assert.Equal(ModelStatus.ValidationPending, entry.Status);
        Assert.True(entry.CliDrivable);
        ModelAsset transformer = entry.Assets.Single(a => a.Role == "transformer");
        Assert.Equal("Comfy-Org/Ovis-Image", transformer.Repo);
        Assert.Equal("eb3d9e1b201412b3b527472cf82a2c5add6b5a40a37e94d99f11c381f18a9e2b", transformer.Sha256);
        Assert.Contains(entry.Assets, a => a.Role == "text encoder"
            && a.Sha256 == "f453ee5e7a25cb23cf2adf7aae3e5b405f22097cb67f2cfcca029688cb3f740d");
        Assert.Contains(entry.Assets, a => a.Role == "vae"
            && a.Sha256 == "afc8e28272cd15db3919bacdb6918ce9c1ed22e96cb12c4d5ed0fba823529e38");
        Assert.All(entry.Assets, a => Assert.False(string.IsNullOrEmpty(a.Sha256)));
    }

    [Fact]
    public void TheIdentityCatalogNamesTheSwarmClassAndTheLicence()
    {
        ArtifactIdentity identity = ModelIdentityCatalog.All.Values.Single(i => i.EngineId == "ovis-image");

        Assert.Equal("ovis", identity.SwarmClassId);
        Assert.Equal("apache-2.0", identity.License);
        Assert.Equal("1024x1024", identity.StandardResolution);
    }

    [Theory]
    [InlineData("")]
    [InlineData("model.diffusion_model.")]
    public void TheComfyLayoutIsToldApartFromFlux1ByTheGatedMlpAndTheTextNorm(string prefix)
    {
        string[] common =
        [
            "double_blocks.0.img_attn.qkv.weight", "single_blocks.0.linear1.weight", "img_in.weight", "final_layer.linear.weight",
        ];
        string[] ovis = [.. common, "double_blocks.0.img_mlp.gate_proj.weight", "double_blocks.0.img_mlp.up_proj.weight", "txt_norm.scale"];
        string[] flux1 = [.. common, "double_blocks.0.img_mlp.0.weight", "double_blocks.0.img_mlp.2.weight", "vector_in.in_layer.weight"];

        Assert.Equal(ModelArchitecture.OvisImage, ModelArchitectureDetector.Detect(ovis.Select(k => prefix + k)));
        Assert.Equal(ModelArchitecture.Flux1, ModelArchitectureDetector.Detect(flux1.Select(k => prefix + k)));
    }
}
