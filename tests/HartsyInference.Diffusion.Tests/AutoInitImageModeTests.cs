using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Recipes.Image;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>An init image sent under <see cref="Img2ImgMode.Auto"/> reaches a reference-edit-only family as its reference photo,
/// rather than being dropped by a pipeline that reads the init image only under <see cref="Img2ImgMode.Reference"/>.</summary>
public sealed class AutoInitImageModeTests
{
    private static readonly ImageData Photo = new() { Rgb = new byte[2 * 2 * 3], Width = 2, Height = 2 };

    private static ImageRequest WithInit(Img2ImgMode mode) => new()
    {
        Prompt = "Estimate a dense relative inverse-depth map for the input image.",
        Img2Img = new Img2Img { InitImage = Photo, Mode = mode, Creativity = 0.4 },
    };

    public static TheoryData<string> ReferenceOnlyFamilies => new() { "open-vision-banana", "iris-z" };

    private static ImageFeatures SupportsOf(string family) => family switch
    {
        "open-vision-banana" => Flux2Recipe.OpenVisionBananaSupports,
        "iris-z" => Flux2Recipe.IrisZSupports,
        _ => throw new ArgumentOutOfRangeException(nameof(family)),
    };

    [Theory]
    [MemberData(nameof(ReferenceOnlyFamilies))]
    public void AnAutoInitImageBecomesTheReferenceForAReferenceOnlyFamily(string family)
    {
        ImageRequest request = WithInit(Img2ImgMode.Auto);

        ImageRequest resolved = ImagesService.ResolveAutoInitMode(request, SupportsOf(family));

        Assert.Equal(Img2ImgMode.Reference, resolved.Img2Img!.Mode);
        Assert.Same(Photo, resolved.Img2Img.InitImage);
        Assert.Equal(0.4, resolved.Img2Img.Creativity);
        Assert.Equal(request.Prompt, resolved.Prompt);
        // The input limits now count the photo as a reference, as they do when the caller sends Reference.
        Assert.Equal(0, ImageInputLimits.CountReferences(request));
        Assert.Equal(1, ImageInputLimits.CountReferences(resolved));
    }

    [Theory]
    [InlineData(Img2ImgMode.Reference)]
    [InlineData(Img2ImgMode.Denoise)]
    public void AnExplicitModeIsLeftAsWritten(Img2ImgMode mode)
    {
        ImageRequest request = WithInit(mode);

        // Denoise stays Denoise, so the feature check still refuses it for OVB with the mode the caller asked for.
        Assert.Same(request, ImagesService.ResolveAutoInitMode(request, Flux2Recipe.OpenVisionBananaSupports));
    }

    [Theory]
    [InlineData(ImageFeatures.Img2Img)]
    [InlineData(ImageFeatures.Img2Img | ImageFeatures.RefEdit)]
    [InlineData(ImageFeatures.None)]
    public void AFamilyWithClassicImg2ImgOrNoImagePathKeepsAuto(ImageFeatures supported)
    {
        ImageRequest request = WithInit(Img2ImgMode.Auto);

        Assert.Same(request, ImagesService.ResolveAutoInitMode(request, supported));
    }

    [Fact]
    public void ARequestWithoutAnInitImageIsUntouched()
    {
        ImageRequest request = new() { Prompt = "a cat" };

        Assert.Same(request, ImagesService.ResolveAutoInitMode(request, Flux2Recipe.OpenVisionBananaSupports));
    }
}
