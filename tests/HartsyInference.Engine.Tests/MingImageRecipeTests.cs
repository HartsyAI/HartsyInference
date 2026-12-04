using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Recipes.Image;
using HartsyInference.Engine.Requests;
using Xunit;

namespace HartsyInference.Engine.Tests;

/// <summary>The Ming-Image recipe's ledger: its registry entry, its upstream defaults, and the refusals by name.</summary>
public sealed class MingImageRecipeTests
{
    [Fact]
    public void Registry_ResolvesTheMingImageRecipe_WithUpstreamTextToImageDefaults()
    {
        IArchitectureRecipe? recipe = RecipeRegistry.Resolve("ming-image");

        Assert.IsType<MingImageRecipe>(recipe);
        Assert.Equal("ming-image", recipe!.Name);
        Assert.Equal(12, recipe.Defaults.Steps);
        Assert.Equal(1.0f, recipe.Defaults.CfgScale);
        Assert.Equal(2048, recipe.Defaults.Width);
        Assert.Equal(2048, recipe.Defaults.Height);
        Assert.Equal(ImageFeatures.None, recipe.Supports);
        Assert.Same(MingImageVariants.Catalog, recipe.Variants);
    }

    [Fact]
    public void Plain_TextToImageRequest_IsAccepted()
    {
        MingImageRecipe.RefuseUnsupported(new ImageRequest { Prompt = "a red apple on a white table" });
        MingImageRecipe.RefuseUnsupported(new ImageRequest
        {
            Prompt = "a red apple",
            Extra = new Dictionary<string, object>
            {
                ["image_gen_image_cfg"] = 1.0,
                ["cfg_normalization"] = false,
                ["cfg_truncation"] = 1.0,
            },
        });
    }

    [Theory]
    [InlineData("negative prompt")]
    [InlineData("sampler")]
    [InlineData("scheduler")]
    [InlineData("sigma shift")]
    [InlineData("seamless")]
    [InlineData("lora")]
    [InlineData("img2img")]
    [InlineData("batch")]
    [InlineData("reference images")]
    [InlineData("image_gen_image_cfg")]
    [InlineData("cfg_normalization")]
    [InlineData("cfg_truncation")]
    [InlineData("audio")]
    [InlineData("image_edit")]
    [InlineData("layer_decompose")]
    public void UnsupportedFields_AreRefusedByName(string field)
    {
        ImageRequest request = field switch
        {
            "negative prompt" => new ImageRequest { Prompt = "p", NegativePrompt = "blurry" },
            "sampler" => new ImageRequest { Prompt = "p", Sampler = "dpm++" },
            "scheduler" => new ImageRequest { Prompt = "p", Scheduler = "karras" },
            "sigma shift" => new ImageRequest { Prompt = "p", SigmaShift = 3.0 },
            "seamless" => new ImageRequest { Prompt = "p", SeamlessTiling = "x" },
            "lora" => new ImageRequest { Prompt = "p", Loras = new LoraStack { Entries = [] } },
            "img2img" => new ImageRequest { Prompt = "p", Img2Img = new Img2Img { InitImage = OneByOne() } },
            "batch" => new ImageRequest { Prompt = "p", Batch = 2 },
            "reference images" => new ImageRequest { Prompt = "p", ReferenceImages = [OneByOne()] },
            "image_gen_image_cfg" => new ImageRequest { Prompt = "p", Extra = new Dictionary<string, object> { ["image_gen_image_cfg"] = 2.0 } },
            "cfg_normalization" => new ImageRequest { Prompt = "p", Extra = new Dictionary<string, object> { ["cfg_normalization"] = true } },
            "cfg_truncation" => new ImageRequest { Prompt = "p", Extra = new Dictionary<string, object> { ["cfg_truncation"] = 0.5 } },
            "audio" => new ImageRequest { Prompt = "p", Extra = new Dictionary<string, object> { ["audio_input"] = "x.wav" } },
            "image_edit" => new ImageRequest { Prompt = "p", Extra = new Dictionary<string, object> { ["image_edit"] = true } },
            _ => new ImageRequest { Prompt = "p", Extra = new Dictionary<string, object> { ["layer_decompose"] = true } },
        };

        NotSupportedException error = Assert.Throws<NotSupportedException>(() => MingImageRecipe.RefuseUnsupported(request));
        Assert.Contains("Ming-Image", error.Message);
    }

    private static ImageData OneByOne() => new() { Rgb = new byte[3], Width = 1, Height = 1 };
}
