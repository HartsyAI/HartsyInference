using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Engine.Planning;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.Engine.Registry;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The PixVid recipe's declarations, and what it refuses before it loads a weight or resolves the text encoder.</summary>
public sealed class PixVidRecipeTests
{
    [Fact]
    public void TheWorldModelIsRefusedByName()
    {
        NotSupportedException refused = Assert.Throws<NotSupportedException>(() => Construct(Config("pixvid-world-model", "world-model-5b")));

        Assert.Contains("world-model-5b", refused.Message);
        Assert.Contains("world model", refused.Message);
    }

    [Fact]
    public void AnUnknownModelTypeIsRefused() =>
        Assert.Contains("pixvid-next", Assert.Throws<NotSupportedException>(() => Construct(Config("pixvid-next", "x"))).Message);

    [Fact]
    public void AModelThatPoolsItsInputIsRefused() =>
        Assert.Contains("2x2", Assert.Throws<NotSupportedException>(() => Construct(Config("pixvid-t2v", "t2v-14b-960p", pool: 2))).Message);

    [Fact]
    public void AMissingConfigIsNamed() =>
        Assert.Contains("config.json", Assert.Throws<FileNotFoundException>(() => Construct(null)).Message);

    [Fact]
    public void AConfigWithoutItsFieldsIsRefused() =>
        Assert.Throws<InvalidDataException>(() => Construct("""{ "model_type": "pixvid-t2v", "model_name": "x", "config": { "pool": 1 } }"""));

    [Fact]
    public void TheReleasesOwnValuesAreRead()
    {
        PixVidRelease? release = null;
        InFolder(Config("pixvid-t2v", "t2v-1p3b-480p"), path => release = PixVidRelease.ReadBeside(path));

        Assert.Equal(new PixVidRelease("t2v-1p3b-480p", 15.0, 0.05f, 832, 480, 21), release);
    }

    [Fact]
    public void ItServesTheCatalogueRowAndNotTheWorldModel()
    {
        HartsyInference.Engine.CatalogEntry? row = ModelCatalog.Find("pixvid-t2v-1p3b-480p");

        Assert.NotNull(row);
        Assert.IsType<PixVidRecipe>(VideoRecipeRegistry.Resolve(row.Id));
        Assert.Contains(row.Assets, asset => asset.TargetName == PixVidRelease.FileName);
        Assert.Single(row.Assets.Select(asset => asset.TargetSubdir).Distinct());
        Assert.False(new PixVidRecipe().Matches("pixvid-world-model-5b"));
        Assert.Same(SamplingCapabilities.ForVideo("wan"), ((IVideoRecipe)new PixVidRecipe()).SamplingSupportFor(row.Id, null));
    }

    [Fact]
    public void ASizeThePatchesDoNotCoverIsRefused()
    {
        PixVidRelease release = new("t2v-1p3b-480p", 15, 0.05f, 832, 480, 21);

        PixVidRecipePipeline.CheckSize(Settings(832, 480), release, 16);
        Assert.Throws<NotSupportedException>(() => PixVidRecipePipeline.CheckSize(Settings(840, 480), release, 16));
    }

    private static string Config(string type, string name, int pool = 1) =>
        $$"""
        { "model_type": "{{type}}", "model_name": "{{name}}",
          "config": { "pool": {{pool}}, "shift": 15.0, "sigma_min": 0.05, "width": 832, "height": 480, "num_frames": 21 } }
        """;

    // The weights do not exist, so reaching them would be another exception.
    private static void Construct(string? config) => InFolder(config, path =>
    {
        using CpuBackend backend = new();
        new PixVidRecipe().Construct(new RecipeContext { CheckpointPath = path, Backend = backend });
    });

    private static void InFolder(string? config, Action<string> use)
    {
        string folder = Path.Combine(Path.GetTempPath(), $"pixvid-recipe-{Guid.NewGuid():N}");
        Directory.CreateDirectory(folder);
        try
        {
            if (config is not null) File.WriteAllText(Path.Combine(folder, PixVidRelease.FileName), config);
            use(Path.Combine(folder, "model.safetensors"));
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    private static VideoEffectiveSettings Settings(int width, int height) => new()
    {
        Width = width, Height = height, Frames = 21, Fps = 16, Steps = 50, CfgScale = 4f, Seed = 1,
        ReferenceSizing = VideoReferenceSizing.Native, LockedFields = default,
    };
}
