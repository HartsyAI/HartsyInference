using System.Text;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Catalog;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Recipes.Image;
using HartsyInference.Engine.Registry;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Variants;
using Xunit;

namespace HartsyInference.Engine.Tests;

/// <summary>Qwen-Image-Layered's recipe wiring: it proves itself from the header, declares layered output and an init image, and refuses
/// what it does not apply by name.</summary>
public sealed class QwenImageLayeredRecipeTests
{
    private static ImageRequest Request(Action<Dictionary<string, object>>? extra = null, Func<ImageRequest, ImageRequest>? edit = null)
    {
        Dictionary<string, object> bag = new();
        extra?.Invoke(bag);
        ImageRequest request = new()
        {
            Prompt = "",
            Img2Img = new Img2Img { InitImage = new ImageData { Rgb = new byte[2 * 2 * 3], Width = 2, Height = 2 } },
            Extra = bag,
        };
        return edit is null ? request : edit(request);
    }

    private static string HeaderOnlyCheckpoint(params string[] keys)
    {
        string folder = Path.Combine(Path.GetTempPath(), "qwen-layered-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(folder);
        string path = Path.Combine(folder, "model.safetensors");
        StringBuilder header = new("{");
        long offset = 0;
        for (int i = 0; i < keys.Length; i++)
        {
            header.Append(i > 0 ? "," : "").Append($"\"{keys[i]}\":{{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[{offset},{offset + 4}]}}");
            offset += 4;
        }
        header.Append('}');
        byte[] json = Encoding.UTF8.GetBytes(header.ToString());
        using FileStream file = File.Create(path);
        file.Write(BitConverter.GetBytes((long)json.Length));
        file.Write(json);
        file.Write(new byte[offset]);
        return path;
    }

    [Fact]
    public void TheAdditionalTimestepEmbedding_ProvesTheLayeredVariant_FromTheHeader()
    {
        string layered = HeaderOnlyCheckpoint("img_in.weight", QwenImageVariants.AdditionalTCondMarker);
        string plain = HeaderOnlyCheckpoint("img_in.weight");
        try
        {
            ResolvedModelVariant withMarker = ModelVariantResolver.Resolve(QwenImageVariants.Catalog, new ModelVariantEvidence(layered, []));
            Assert.True(withMarker.Is(QwenImageVariants.Layered));
            Assert.Equal(ModelVariantSource.Structure, withMarker.Source);
            Assert.True(ModelVariantResolver.Resolve(QwenImageVariants.Catalog, new ModelVariantEvidence(plain, [])).Is(QwenImageVariants.Base));
        }
        finally
        {
            Directory.Delete(Path.GetDirectoryName(layered)!, recursive: true);
            Directory.Delete(Path.GetDirectoryName(plain)!, recursive: true);
        }
    }

    /// <summary><c>-m qwen-image-layered</c> resolved its family to the catalog id, which no recipe matched, so generation stopped
    /// with "has no registered image recipe" before loading anything.</summary>
    [Fact]
    public void TheCatalogId_ResolvesToTheQwenImageRecipe_AndTheHeaderPicksTheLayeredVariant()
    {
        string layered = HeaderOnlyCheckpoint("img_in.weight", QwenImageVariants.AdditionalTCondMarker);
        try
        {
            ModelSpec spec = new()
            {
                Requested = QwenImageVariants.LayeredCatalogId,
                Modality = Modality.Image,
                Catalog = ModelCatalog.Find(QwenImageVariants.LayeredCatalogId),
                LocalPath = layered,
            };

            Assert.NotNull(spec.Catalog);
            Assert.IsType<QwenImageRecipe>(RecipeRegistry.Resolve(InferenceEngine.ResolveFamilyId(spec)));
            ResolvedModelVariant? variant = RecipeResolution.ResolveVariant(spec);
            Assert.NotNull(variant);
            Assert.True(variant.Is(QwenImageVariants.Layered));
            Assert.Equal(ModelVariantSource.Structure, variant.Source);

            ImageModelDescriptor descriptor = Assert.IsType<ImageModelDescriptor>(new RecipeCatalog().Describe(spec));
            Assert.Equal(ImageFeatures.Img2Img | ImageFeatures.LayeredOutput | ImageFeatures.PromptWeighting, descriptor.Features);
            Assert.Equal(ImageInputLimits.SingleInitImage, descriptor.InputLimits);
            Assert.Equal("separate", descriptor.Prompt!.Negative);
        }
        finally
        {
            Directory.Delete(Path.GetDirectoryName(layered)!, recursive: true);
        }
    }

    [Fact]
    public void OnlyTheLayeredVariant_DeclaresLayeredOutput()
    {
        QwenImageRecipe recipe = new();
        ResolvedModelVariant layered = new("qwen-image", QwenImageVariants.Layered, ModelVariantSource.CallerHint, "test");
        ResolvedModelVariant basic = new("qwen-image", QwenImageVariants.Base, ModelVariantSource.CallerHint, "test");
        ResolvedModelVariant edit = new("qwen-image", QwenImageVariants.Edit, ModelVariantSource.CallerHint, "test");

        Assert.Equal(ImageFeatures.Img2Img | ImageFeatures.LayeredOutput, recipe.SupportsFor(layered));
        Assert.Equal(ImageInputLimits.SingleInitImage, recipe.InputLimitsFor(layered));
        Assert.Equal(ImageFeatures.None, recipe.SupportsFor(basic) & ImageFeatures.LayeredOutput);
        Assert.Equal(ImageFeatures.None, recipe.SupportsFor(edit) & ImageFeatures.LayeredOutput);
    }

    [Fact]
    public void DefaultsAreTheModelCardsFourLayersAt640_WithCfgNormalizeOn()
    {
        Assert.Equal((4, 640, true), QwenImageRecipePipeline.RefuseUnsupportedLayered(Request()));
        Assert.Equal((8, 1024, false), QwenImageRecipePipeline.RefuseUnsupportedLayered(Request(extra: e =>
        {
            e["layered.layers"] = 8.0;
            e["layered.resolution"] = 1024.0;
            e["layered.cfg_normalize"] = false;
        })));
    }

    [Fact]
    public void NoInitImage_IsRefused()
    {
        Assert.Throws<InvalidOperationException>(() =>
            QwenImageRecipePipeline.RefuseUnsupportedLayered(Request(edit: r => r with { Img2Img = null })));
    }

    [Theory]
    [InlineData("layered.layers", 0.0)]
    [InlineData("layered.layers", 2.5)]
    [InlineData("layered.resolution", 768.0)]
    public void OutOfRangeExtras_AreRefusedByKey(string key, double value)
    {
        ArgumentOutOfRangeException error = Assert.Throws<ArgumentOutOfRangeException>(() =>
            QwenImageRecipePipeline.RefuseUnsupportedLayered(Request(extra: e => e[key] = value)));
        Assert.Equal(key, error.ParamName);
    }

    [Fact]
    public void UnknownExtras_AreRefusedByName()
    {
        Assert.Contains("Extra['mystery']", Assert.Throws<NotSupportedException>(() =>
            QwenImageRecipePipeline.RefuseUnsupportedLayered(Request(extra: e => e["mystery"] = 1))).Message);
    }

    [Theory]
    [InlineData("ReferenceImages")]
    [InlineData("Img2Img.Creativity")]
    [InlineData("Tcfg")]
    [InlineData("TrueCfgScale")]
    [InlineData("CfgRescale")]
    [InlineData("Components.Vae")]
    [InlineData("Components.Qwen")]
    public void FieldsThePathDoesNotApply_AreRefusedByName_NotIgnored(string field)
    {
        ImageData extra = new() { Rgb = new byte[12], Width = 2, Height = 2 };
        ImageRequest request = field switch
        {
            "ReferenceImages" => Request(edit: r => r with { ReferenceImages = [extra] }),
            "Img2Img.Creativity" => Request(edit: r => r with { Img2Img = r.Img2Img! with { Creativity = 0.9 } }),
            "Tcfg" => Request(edit: r => r with { Tcfg = true }),
            "TrueCfgScale" => Request(edit: r => r with { TrueCfgScale = 4f }),
            "CfgRescale" => Request(edit: r => r with { CfgRescale = 0.5f }),
            "Components.Vae" => Request(edit: r => r with { Components = new ComponentOverrides { Vae = "x.safetensors" } }),
            "Components.Qwen" => Request(edit: r => r with { Components = new ComponentOverrides { Qwen = "x.safetensors" } }),
            _ => throw new ArgumentOutOfRangeException(nameof(field), field, null),
        };

        NotSupportedException error = Assert.Throws<NotSupportedException>(() => QwenImageRecipePipeline.RefuseUnsupportedLayered(request));
        Assert.Contains($"({field})", error.Message);
    }

    [Fact]
    public void ConditionImage_IsRgbaInMinusOneToOne_OpaqueWithoutAlpha()
    {
        ImageData source = new()
        {
            Rgb = [0, 0, 0, 255, 255, 255, 255, 0, 0, 0, 255, 0],
            Width = 2,
            Height = 2,
        };

        using Tensor tensor = QwenImageRecipePipeline.ConditionImage(source, 2, 2);

        Assert.Equal(new TensorShape(1, 4, 2, 2), tensor.Shape);
        ReadOnlySpan<float> v = tensor.AsSpan<float>();
        Assert.Equal(-1f, v[0]);          // R of pixel 0 (black)
        Assert.Equal(1f, v[1]);           // R of pixel 1 (white)
        Assert.Equal(1f, v[2]);           // R of pixel 2 (red)
        Assert.Equal(-1f, v[3]);          // R of pixel 3 (green)
        for (int i = 12; i < 16; i++)
            Assert.Equal(1f, v[i]);       // alpha plane: opaque
    }

    [Fact]
    public void ConditionImage_KeepsTheInputAlpha()
    {
        ImageData source = new() { Rgb = new byte[12], Alpha = [0, 255, 0, 255], Width = 2, Height = 2 };
        using Tensor tensor = QwenImageRecipePipeline.ConditionImage(source, 2, 2);
        ReadOnlySpan<float> alpha = tensor.AsSpan<float>()[12..];
        Assert.Equal(new[] { -1f, 1f, -1f, 1f }, alpha.ToArray());
    }
}
