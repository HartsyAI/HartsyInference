using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Planning;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.Engine.Registry;
using HartsyInference.Engine.Variants;
using HartsyInference.ModelAssets.Checkpoints;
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
    public void ThePoolingOfThe960pModelMultipliesItsCalibration()
    {
        PixVidRelease? release = null;
        InFolder(Config("pixvid-t2v", "t2v-14b-960p", pool: 2), path => release = PixVidRelease.ReadBeside(path));
        using Tensor scale = Values(2.85f), mean = Values(0, 0, 0), std = Values(1, 1, 1);
        Dictionary<string, Tensor> weights = new() { ["lift.scale"] = scale, ["lift.mean"] = mean, ["lift.std"] = std };

        Assert.Equal(2, release!.Pool);
        Assert.Equal(5.7f, PixVidRecipe.ConfigFor(release, weights).Calibration.Scale, 5);
        Assert.Equal(2.85f, PixVidRecipe.ConfigFor(release with { Pool = 1 }, weights).Calibration.Scale, 5);
    }

    [Fact]
    public void AConfigWithoutPoolingIsRefused() =>
        Assert.Throws<InvalidDataException>(() => Construct(Config("pixvid-t2v", "x", pool: 0)));

    [Theory]
    [InlineData(5120, 32, 1664, 960)]
    [InlineData(5120, 16, 832, 480)]
    [InlineData(1536, 16, 832, 480)]
    [InlineData(3072, 32, 832, 480)]   // the world model, which the config refuses
    public void ThePatchSizePicksTheDefaultSize(int inner, int patch, int width, int height)
    {
        CheckpointProbe probe = CheckpointProbe.Empty with
        {
            Shapes = new Dictionary<string, TensorShape> { ["w_x.weight"] = new([inner, 3, 1, patch, patch]) },
        };
        PixVidRecipe recipe = new();

        VideoDefaults defaults = recipe.DefaultsFor(ModelVariantResolver.Classify(recipe.Variants!, probe, ["pixvid-t2v-14b-480p"]));

        Assert.Equal((width, height), (defaults.Width, defaults.Height));
    }

    [Theory]
    [InlineData("pixvid-t2v-14b-480p")]
    [InlineData("pixvid-t2v-14b-960p")]
    public void AShardedReleaseDownloadsEveryShardItsIndexAndItsConfig(string id)
    {
        HartsyInference.Engine.CatalogEntry row = ModelCatalog.Find(id)!;

        Assert.IsType<PixVidRecipe>(VideoRecipeRegistry.Resolve(row.Id));
        Assert.Equal(7, row.Assets.Count(asset => asset.Role == "transformer"));
        Assert.Contains(row.Assets, asset => asset.TargetName == PixVidRelease.FileName);
        Assert.Contains(row.Assets, asset => asset.TargetName == HfCheckpointDirectory.IndexFileName);
        Assert.Single(row.Assets.Select(asset => asset.TargetSubdir).Distinct());
        Assert.All(row.Assets, asset => Assert.Equal(64, asset.Sha256!.Length));
    }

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

    private static Tensor Values(params float[] values)
    {
        Tensor tensor = new(new TensorShape(values.Length), DType.F32);
        values.CopyTo(tensor.AsSpan<float>());
        return tensor;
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
