using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Requests;
using Xunit;

namespace HartsyInference.Engine.Tests.Services;

/// <summary>What Klein 9B does not do on the edit pipeline, where Klein 4B does it on the plain one: each request is refused at the service
/// entry point by the feature's name, before a checkpoint is looked for, and never dropped.</summary>
public sealed class Klein9BRefusalTests
{
    private static readonly ImageData Photo = new() { Rgb = new byte[16 * 16 * 3], Width = 16, Height = 16 };

    public static TheoryData<string, ImageFeatures> Refused()
    {
        TheoryData<string, ImageFeatures> data = new();
        foreach (string variant in new[] { "klein-9b", "klein-base-9b" })
        {
            foreach (ImageFeatures feature in new[] { ImageFeatures.Img2Img, ImageFeatures.Inpaint, ImageFeatures.Regional, ImageFeatures.Refiner,
                ImageFeatures.VariationSeed, ImageFeatures.SeamlessTiling })
            {
                data.Add(variant, feature);
            }
        }
        return data;
    }

    [Theory]
    [MemberData(nameof(Refused))]
    public void AFeatureOnlyKleinFourBHasIsRefusedByName(string variant, ImageFeatures feature)
    {
        using InferenceEngine engine = new("cpu");
        ImageRequest request = With(feature);

        NotSupportedException refused = Assert.Throws<NotSupportedException>(() => { _ = engine.Images.GenerateAsync(Spec(variant), request); });

        Assert.Contains(feature.ToString(), refused.Message, StringComparison.Ordinal);
        Assert.Equal(feature, engine.SupportedFeatures(Spec("klein-4b")) & feature);
        Assert.Equal(ImageFeatures.None, engine.SupportedFeatures(Spec(variant)) & feature);
    }

    /// <summary>Thrown by the call itself, before the generation task starts, so nothing has loaded and no picture has been made.</summary>
    [Theory]
    [InlineData("klein-9b", "a man in a coat <segment:face>a smiling face", "<segment:>")]
    [InlineData("klein-base-9b", "a man in a coat <segment:face>a smiling face", "<segment:>")]
    [InlineData("klein-9b", "a street <region:0,0,0.5,1>a red car", "regional")]
    [InlineData("klein-base-9b", "a street <object:0,0,0.5,1>a red car", "regional")]
    [InlineData("open-vision-banana-9b", "Estimate depth. <segment:face>a face", "<segment:>")]
    public void ARefusedPromptTagFailsBeforeAnythingLoads(string variant, string prompt, string named)
    {
        using InferenceEngine engine = new("cpu");

        NotSupportedException refused = Assert.Throws<NotSupportedException>(
            () => { _ = engine.Images.GenerateAsync(Spec(variant), new ImageRequest { Prompt = prompt }); });

        Assert.Contains(named, refused.Message, StringComparison.Ordinal);
    }

    /// <summary>The builds that can run a tag, and prompts without one, are not refused.</summary>
    [Theory]
    [InlineData("flux2:klein-4b", "a man in a coat <segment:face>a smiling face")]
    [InlineData("flux2:klein-4b", "a street <region:0,0,0.5,1>a red car")]
    [InlineData("flux2:open-vision-banana-4b", "a street <region:0,0,0.5,1>a red car")]
    [InlineData("flux2:klein-9b", "a (red:1.2) car at 5 < 6 <alternate:day,night>")]
    [InlineData("sdxl", "a man in a coat <segment:face>a smiling face")]
    public void APromptTheModelCanRunIsNotRefused(string model, string prompt)
    {
        using InferenceEngine engine = new("cpu");

        Assert.Null(engine.PromptRefusalFor(new ModelSpec { Requested = model, Modality = Modality.Image }, prompt));
    }

    /// <summary>The whole difference, so a feature added to or dropped from either build has to be decided here and in the docs.</summary>
    [Fact]
    public void TheDifferenceFromKleinFourBIsExactlyTheDocumentedList()
    {
        using InferenceEngine engine = new("cpu");
        ImageFeatures four = engine.SupportedFeatures(Spec("klein-4b")), nine = engine.SupportedFeatures(Spec("klein-9b"));

        Assert.Equal(ImageFeatures.Img2Img | ImageFeatures.Inpaint | ImageFeatures.Regional | ImageFeatures.SeamlessTiling
            | ImageFeatures.VariationSeed | ImageFeatures.Refiner | ImageFeatures.PromptScheduling, four & ~nine);
        Assert.Equal(ImageFeatures.RefEdit, nine & ~four);
        Assert.Equal(nine, engine.SupportedFeatures(Spec("klein-base-9b")));
    }

    private static ModelSpec Spec(string variant) => new() { Requested = $"flux2:{variant}", Modality = Modality.Image };

    private static ImageRequest With(ImageFeatures feature)
    {
        ImageRequest request = new() { Prompt = "a red fox" };
        return feature switch
        {
            ImageFeatures.Img2Img => request with { Img2Img = new Img2Img { InitImage = Photo, Mode = Img2ImgMode.Denoise } },
            ImageFeatures.Inpaint => request with { Inpaint = new Inpaint { Mask = Photo } },
            ImageFeatures.Regional => request with { Regional = new Regional() },
            ImageFeatures.Refiner => request with { Refiner = new Refiner { Model = "sdxl" } },
            ImageFeatures.VariationSeed => request with { VariationSeed = new VariationSeed { Seed = 1, Strength = 0.5 } },
            ImageFeatures.SeamlessTiling => request with { SeamlessTiling = "true" },
            _ => throw new ArgumentOutOfRangeException(nameof(feature)),
        };
    }
}
