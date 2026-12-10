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
