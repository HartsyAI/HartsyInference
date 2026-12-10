using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Recipes.Image;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using Xunit;

namespace HartsyInference.Engine.Tests.Services;

/// <summary>An init image sent under <see cref="Img2ImgMode.Auto"/> reaches a family whose only init-image path is reference
/// editing as <see cref="Img2ImgMode.Reference"/>. Open Vision Banana is the family this changes: its pipeline reads the init
/// image only under Reference, so the photo was dropped before. Iris-Z, Boogu, MageFlow and OmniGen2 have the same feature set and
/// are rewritten too, but they read the init image in any mode, so their output does not change.</summary>
public sealed class AutoInitImageModeTests
{
    private static readonly ImageData Photo = new() { Rgb = new byte[2 * 2 * 3], Width = 2, Height = 2 };

    private static ModelSpec Ovb4B => new() { Requested = "open-vision-banana-4b", Modality = Modality.Image };

    private static ImageRequest WithInit(Img2ImgMode mode) => new()
    {
        Prompt = "Estimate a dense relative inverse-depth map for the input image.",
        Img2Img = new Img2Img { InitImage = Photo, Mode = mode, Creativity = 0.4 },
    };

    [Fact]
    public void ARealOvbSpecResolvesToReferenceEditingOnlyAndItsAutoInitBecomesTheReference()
    {
        using InferenceEngine engine = new InferenceEngine("cpu");

        ImageFeatures supported = engine.SupportedFeatures(Ovb4B);
        ImageRequest request = WithInit(Img2ImgMode.Auto);
        ImageRequest resolved = ImagesService.ResolveAutoInitMode(request, supported);

        Assert.Equal(Flux2Recipe.OpenVisionBananaSupports, supported);
        Assert.Equal(Img2ImgMode.Reference, resolved.Img2Img!.Mode);
        Assert.Same(Photo, resolved.Img2Img.InitImage);
        Assert.Equal(0.4, resolved.Img2Img.Creativity);
        Assert.Equal(request.Prompt, resolved.Prompt);
        // The input limits now count the photo as a reference, as they do when the caller sends Reference.
        Assert.Equal(0, ImageInputLimits.CountReferences(request));
        Assert.Equal(1, ImageInputLimits.CountReferences(resolved));
    }

    [Fact]
    public void TheKleinBaseItWasTunedFromKeepsAutoBecauseItAlsoDenoises()
    {
        using InferenceEngine engine = new InferenceEngine("cpu");
        ImageRequest request = WithInit(Img2ImgMode.Auto);

        Assert.Same(request, ImagesService.ResolveAutoInitMode(request,
            engine.SupportedFeatures(new ModelSpec { Requested = "flux2:klein-4b", Modality = Modality.Image })));
    }

    [Fact]
    public void ADenoiseInitImageIsStillRefusedForOvbAtTheServiceEntryPoint()
    {
        using InferenceEngine engine = new InferenceEngine("cpu");

        // Thrown before the generation task starts, so the call itself throws rather than the task it would return.
        NotSupportedException refused = Assert.Throws<NotSupportedException>(
            () => { _ = engine.Images.GenerateAsync(Ovb4B, WithInit(Img2ImgMode.Denoise)); });

        Assert.Contains(nameof(ImageFeatures.Img2Img), refused.Message, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData(Img2ImgMode.Reference)]
    [InlineData(Img2ImgMode.Denoise)]
    public void AnExplicitModeIsLeftAsWritten(Img2ImgMode mode)
    {
        ImageRequest request = WithInit(mode);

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

    /// <summary>Through <see cref="IImagesService.GenerateAsync"/>: the request the pipeline receives carries Reference for a
    /// family with OVB's feature set, and Auto for one that also denoises.</summary>
    [Theory]
    [InlineData(Flux2Recipe.OpenVisionBananaSupports, Img2ImgMode.Reference)]
    [InlineData(ImageFeatures.Img2Img | ImageFeatures.RefEdit | ImageFeatures.Lora, Img2ImgMode.Auto)]
    public async Task ThePipelineReceivesTheModeTheServiceResolved(ImageFeatures supports, Img2ImgMode expected)
    {
        string family = $"auto-init-probe-{(int)supports}";
        CapturingRecipe recipe = new(family, supports);
        if (RecipeRegistry.Resolve(family) is null)
        {
            RecipeRegistry.Register(recipe);
        }
        recipe = (CapturingRecipe)RecipeRegistry.Resolve(family)!;
        string checkpoint = Path.Combine(Path.GetTempPath(), $"{family}-{Guid.NewGuid():N}.safetensors");
        await File.WriteAllBytesAsync(checkpoint, []);
        try
        {
            using InferenceEngine engine = new InferenceEngine("cpu");
            ModelSpec spec = new() { Requested = family, Modality = Modality.Image, LocalPath = checkpoint };

            await engine.Images.GenerateAsync(spec, WithInit(Img2ImgMode.Auto));

            Img2Img received = Assert.IsType<Img2Img>(recipe.Pipeline.Received?.Img2Img);
            Assert.Equal(expected, received.Mode);
            Assert.Same(Photo, received.InitImage);
        }
        finally
        {
            File.Delete(checkpoint);
        }
    }

    private sealed class CapturingRecipe(string name, ImageFeatures supports) : IArchitectureRecipe
    {
        public CapturingPipeline Pipeline { get; } = new();

        public string Name => name;

        public bool Matches(string familyId) => familyId == name;

        public IRecipePipeline Construct(RecipeContext context) => Pipeline;

        public ImageFeatures Supports => supports;

        public ImageDefaults Defaults { get; } = new() { Steps = 1, CfgScale = 1f, Width = 64, Height = 64 };
    }

    private sealed class CapturingPipeline : IRecipePipeline
    {
        public ImageRequest? Received { get; private set; }

        public ImageResult Generate(ImageRequest request, ImageEffectiveSettings settings, IProgress<StepPreview>? progress,
            CancellationToken cancel)
        {
            Received = request;
            return new ImageResult { Rgb = new byte[2 * 2 * 3], Width = 2, Height = 2, Seed = 0 };
        }

        // The engine's cache owns the pipeline; nothing to release in a capture.
        public void Dispose()
        {
        }
    }
}
