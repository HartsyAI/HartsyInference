using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using Xunit;

namespace HartsyInference.Engine.Tests.Services;

/// <summary>Through <see cref="IImagesService.GenerateAsync"/>: a size taken from the input images
/// (<see cref="IRecipePipeline.DefaultSize"/>) applies only when the request names neither side. A request that names one gets the family's
/// default for the other.</summary>
public sealed class InputImageSizeTests
{
    private const string Family = "input-size-probe";

    [Theory]
    [InlineData(null, null, 1000, 700)]
    [InlineData(640, null, 640, 64)]
    [InlineData(null, 480, 64, 480)]
    [InlineData(640, 480, 640, 480)]
    public async Task TheInputImagesSize_IsUsedOnlyWhenNeitherSideIsNamed(int? width, int? height, int expectedWidth, int expectedHeight)
    {
        if (RecipeRegistry.Resolve(Family) is null)
            RecipeRegistry.Register(new SizedRecipe());
        string checkpoint = Path.Combine(Path.GetTempPath(), $"{Family}-{Guid.NewGuid():N}.safetensors");
        await File.WriteAllBytesAsync(checkpoint, []);
        try
        {
            using InferenceEngine engine = new("cpu");
            ModelSpec spec = new() { Requested = Family, Modality = Modality.Image, LocalPath = checkpoint };
            ImageResult result = await engine.Images.GenerateAsync(spec, new ImageRequest { Prompt = "make it blue", Width = width, Height = height });
            Assert.Equal((expectedWidth, expectedHeight), (result.Width, result.Height));
        }
        finally
        {
            File.Delete(checkpoint);
        }
    }

    private sealed class SizedRecipe : IArchitectureRecipe
    {
        public string Name => Family;

        public bool Matches(string familyId) => familyId == Family;

        public IRecipePipeline Construct(RecipeContext context) => new SizedPipeline();

        public ImageFeatures Supports => ImageFeatures.None;

        public ImageDefaults Defaults { get; } = new() { Steps = 1, CfgScale = 1f, Width = 64, Height = 64 };
    }

    /// <summary>Answers with a blank image of the size it was asked for.</summary>
    private sealed class SizedPipeline : IRecipePipeline
    {
        public (int Width, int Height)? DefaultSize(ImageRequest request) => (1000, 700);

        public ImageResult Generate(ImageRequest request, ImageEffectiveSettings settings, IProgress<StepPreview>? progress, CancellationToken cancel) =>
            new() { Rgb = new byte[settings.Width * settings.Height * 3], Width = settings.Width, Height = settings.Height, Seed = 0 };

        public void Dispose()
        {
        }
    }
}
