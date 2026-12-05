using System.Text.Json;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Recipes.Image;
using HartsyInference.Engine.Requests;
using Xunit;

namespace HartsyInference.Engine.Tests;

/// <summary>The Ming-Image recipe's ledger: its registry entry, its upstream defaults, and the refusals by name (each assertion names
/// the field the refusal is about).</summary>
public sealed class MingImageRecipeTests
{
    private const int W = 2048;
    private const int H = 2048;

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

    [Theory]
    [InlineData(1024)]
    [InlineData(2048)]
    [InlineData(1536)]
    public void PlainTextToImage_AtAnyAcceptedSize_DoesNotThrow(int size)
    {
        MingImageRecipe.RefuseUnsupported(new ImageRequest { Prompt = "a red apple on a white table" }, size, size);
        MingImageRecipe.RefuseUnsupported(new ImageRequest
        {
            Prompt = "a red apple",
            Sampler = "euler",
            Extra = new Dictionary<string, object>
            {
                ["image_gen_image_cfg"] = 1.0,
                ["cfg_normalization"] = false,
                ["cfg_truncation"] = 1.0,
            },
        }, size, size);
    }

    [Theory]
    [InlineData(4200, 1000)]
    [InlineData(1000, 4200)]
    public void SizesOutsideTheOneToFourRatio_AreRefusedByTheirFullName(int width, int height)
    {
        NotSupportedException error = Assert.Throws<NotSupportedException>(() =>
            MingImageRecipe.RefuseUnsupported(new ImageRequest { Prompt = "p" }, width, height));
        Assert.Contains("(Width/Height)", error.Message);
    }

    [Theory]
    [InlineData("NegativePrompt", "blurry")]
    [InlineData("Scheduler", "karras")]
    [InlineData("Sampler", "dpmpp_2m")]
    [InlineData("SigmaShift", "3")]
    [InlineData("SeamlessTiling", "x")]
    [InlineData("Loras", "lora")]
    [InlineData("Img2Img", "img2img")]
    [InlineData("Batch", "2")]
    [InlineData("ReferenceImages", "refs")]
    [InlineData("Tcfg", "true")]
    [InlineData("TrueCfgScale", "2")]
    [InlineData("CfgRescale", "0.5")]
    [InlineData("FluxGuidance", "3.5")]
    [InlineData("EndStepsEarly", "0.5")]
    [InlineData("ClipSkip", "2")]
    [InlineData("InstructPix2PixCfg", "1.5")]
    [InlineData("RemoveBackground", "true")]
    [InlineData("Components.Vae", "vae.safetensors")]
    [InlineData("Components.Qwen", "qwen.safetensors")]
    [InlineData("Components.Llama", "llama.safetensors")]
    [InlineData("Components.Gemma", "gemma.safetensors")]
    [InlineData("Components.TextEncoderVision", "vision.safetensors")]
    public void UnsupportedRequestFields_AreRefusedByTheirFullName(string field, string value)
    {
        ImageRequest request = Request(field, value);
        NotSupportedException error = Assert.Throws<NotSupportedException>(() => MingImageRecipe.RefuseUnsupported(request, W, H));
        string token = field is "Sampler" or "Scheduler" ? "Sampler/Scheduler" : field;
        Assert.Contains($"({token})", error.Message);
    }

    [Theory]
    [InlineData("image_gen_image_cfg", 2.0)]
    [InlineData("cfg_normalization", true)]
    [InlineData("cfg_truncation", 0.5)]
    [InlineData("image_gen_audio", "x.wav")]
    [InlineData("image_edit", true)]
    [InlineData("layer_decompose", true)]
    [InlineData("some_unknown_parameter", 1)]
    public void UnsupportedOrUnknownExtraKeys_AreRefusedByTheirFullExtraKey(string key, object value)
    {
        ImageRequest request = new() { Prompt = "p", Extra = new Dictionary<string, object> { [key] = value } };
        NotSupportedException error = Assert.Throws<NotSupportedException>(() => MingImageRecipe.RefuseUnsupported(request, W, H));
        Assert.Contains($"Extra['{key}']", error.Message);
    }

    [Theory]
    [InlineData("1.0")]
    [InlineData("1")]
    public void DefaultExtraValues_InStringAndJsonForms_DoNotThrow(string text)
    {
        JsonElement number = JsonSerializer.Deserialize<JsonElement>(text);
        JsonElement falseValue = JsonSerializer.Deserialize<JsonElement>("false");
        ImageRequest request = new()
        {
            Prompt = "p",
            Extra = new Dictionary<string, object>
            {
                ["image_gen_image_cfg"] = number,
                ["cfg_truncation"] = text,
                ["cfg_normalization"] = falseValue,
            },
        };
        MingImageRecipe.RefuseUnsupported(request, W, H);
    }

    [Fact]
    public void NonDefaultExtraValues_InJsonOrStringForm_AreRefusedByTheirFullExtraKey()
    {
        ImageRequest json = new()
        {
            Prompt = "p",
            Extra = new Dictionary<string, object> { ["cfg_truncation"] = JsonSerializer.Deserialize<JsonElement>("0.5") },
        };
        NotSupportedException error = Assert.Throws<NotSupportedException>(() => MingImageRecipe.RefuseUnsupported(json, W, H));
        Assert.Contains("Extra['cfg_truncation']", error.Message);

        ImageRequest text = new()
        {
            Prompt = "p",
            Extra = new Dictionary<string, object> { ["cfg_normalization"] = "true" },
        };
        error = Assert.Throws<NotSupportedException>(() => MingImageRecipe.RefuseUnsupported(text, W, H));
        Assert.Contains("Extra['cfg_normalization']", error.Message);
    }

    [Theory]
    [InlineData("euler")]
    [InlineData("Euler")]
    public void AnExplicitEulerSampler_DoesNotThrow(string sampler)
    {
        MingImageRecipe.RefuseUnsupported(new ImageRequest { Prompt = "p", Sampler = sampler }, W, H);
    }

    [Fact]
    public void ComponentsLing_IsTheOneComponentOverride_DoesNotThrow()
    {
        MingImageRecipe.RefuseUnsupported(new ImageRequest
        {
            Prompt = "p",
            Components = new ComponentOverrides { Ling = "ling.safetensors" },
        }, W, H);
    }

    private static ImageRequest Request(string field, string value) => field switch
    {
        "NegativePrompt" => new ImageRequest { Prompt = "p", NegativePrompt = value },
        "Scheduler" => new ImageRequest { Prompt = "p", Scheduler = value },
        "Sampler" => new ImageRequest { Prompt = "p", Sampler = value },
        "SigmaShift" => new ImageRequest { Prompt = "p", SigmaShift = 3.0 },
        "SeamlessTiling" => new ImageRequest { Prompt = "p", SeamlessTiling = value },
        "Loras" => new ImageRequest { Prompt = "p", Loras = new LoraStack { Entries = [] } },
        "Img2Img" => new ImageRequest { Prompt = "p", Img2Img = new Img2Img { InitImage = OneByOne() } },
        "Batch" => new ImageRequest { Prompt = "p", Batch = 2 },
        "ReferenceImages" => new ImageRequest { Prompt = "p", ReferenceImages = [OneByOne()] },
        "Tcfg" => new ImageRequest { Prompt = "p", Tcfg = true },
        "TrueCfgScale" => new ImageRequest { Prompt = "p", TrueCfgScale = 2f },
        "CfgRescale" => new ImageRequest { Prompt = "p", CfgRescale = 0.5f },
        "FluxGuidance" => new ImageRequest { Prompt = "p", FluxGuidance = 3.5f },
        "EndStepsEarly" => new ImageRequest { Prompt = "p", EndStepsEarly = 0.5 },
        "ClipSkip" => new ImageRequest { Prompt = "p", ClipSkip = 2 },
        "InstructPix2PixCfg" => new ImageRequest { Prompt = "p", InstructPix2PixCfg = 1.5 },
        "RemoveBackground" => new ImageRequest { Prompt = "p", RemoveBackground = true },
        "Components.Vae" => new ImageRequest { Prompt = "p", Components = new ComponentOverrides { Vae = value } },
        "Components.Qwen" => new ImageRequest { Prompt = "p", Components = new ComponentOverrides { Qwen = value } },
        "Components.Llama" => new ImageRequest { Prompt = "p", Components = new ComponentOverrides { Llama = value } },
        "Components.Gemma" => new ImageRequest { Prompt = "p", Components = new ComponentOverrides { Gemma = value } },
        "Components.TextEncoderVision" => new ImageRequest { Prompt = "p", Components = new ComponentOverrides { TextEncoderVision = value } },
        _ => throw new ArgumentOutOfRangeException(nameof(field), field, null),
    };

    private static ImageData OneByOne() => new() { Rgb = new byte[3], Width = 1, Height = 1 };
}
