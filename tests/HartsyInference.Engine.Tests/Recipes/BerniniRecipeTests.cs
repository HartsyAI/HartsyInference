using System.Text.Json;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.Engine.Registry;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Variants;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.Video.Pipelines;
using Xunit;

namespace HartsyInference.Engine.Tests;

/// <summary>Bernini-R's request rules against ByteDance's code (<c>tests/python-reference/dump_bernini.py tiny</c>), how its
/// checkpoints are told from plain Wan, and what it refuses.</summary>
public sealed class BerniniRecipeTests
{
    private static readonly JsonElement Meta = JsonDocument.Parse(
        File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "Fixtures", "bernini_tiny", "meta.json"))).RootElement;

    private static readonly ImageData Picture = new() { Rgb = new byte[3], Width = 1, Height = 1 };
    private static readonly ReferenceVideo Clip = new() { Video = new VideoClip { Data = [0] } };

    [Fact]
    public void SourceSizesAreTheReferences()
    {
        foreach (JsonElement size in Meta.GetProperty("sizes").EnumerateArray())
        {
            (int width, int height) = BerniniRequestRules.FitSize(size.GetProperty("width").GetInt32(), size.GetProperty("height").GetInt32(),
                size.GetProperty("max").GetInt32());
            Assert.Equal(size.GetProperty("fit").EnumerateArray().Select(side => side.GetInt32()), [width, height]);
        }
    }

    [Fact]
    public void SampledFramesAreTheReferences()
    {
        foreach (JsonElement sample in Meta.GetProperty("samples").EnumerateArray())
        {
            int[] frames = BerniniRequestRules.SampleFrames(sample.GetProperty("total").GetInt32(), sample.GetProperty("rate").GetDouble(),
                sample.GetProperty("fps").GetInt32(), sample.GetProperty("max").GetInt32());
            Assert.Equal(sample.GetProperty("frames").EnumerateArray().Select(frame => frame.GetInt32()), frames);
        }
    }

    [Theory]
    [InlineData(BerniniTask.TextToImage, "t2i")]
    [InlineData(BerniniTask.TextToVideo, "t2v")]
    [InlineData(BerniniTask.ImageEdit, "i2i")]
    [InlineData(BerniniTask.ReferenceToImage, "r2i")]
    [InlineData(BerniniTask.ReferenceToVideo, "r2v")]
    [InlineData(BerniniTask.VideoEdit, "v2v")]
    [InlineData(BerniniTask.VideoEditWithReferences, "rv2v")]
    [InlineData(BerniniTask.VideoInsertion, "ads2v")]
    internal void ThePromptStartsWithTheReferencesSentence(BerniniTask task, string upstream) =>
        Assert.Equal(Meta.GetProperty("prefixes").GetProperty(upstream).GetString() + "a red car",
            BerniniRequestRules.BuildPrompt(task, "  a &#32; red\n&amp;#32;car "));

    [Theory]
    [InlineData(0, 0, false, 81, BerniniTask.TextToVideo)]
    [InlineData(0, 0, false, 1, BerniniTask.TextToImage)]
    [InlineData(0, 0, true, 1, BerniniTask.ImageEdit)]
    [InlineData(0, 2, false, 81, BerniniTask.ReferenceToVideo)]
    [InlineData(0, 2, false, 1, BerniniTask.ReferenceToImage)]
    [InlineData(1, 0, false, 81, BerniniTask.VideoEdit)]
    [InlineData(1, 1, false, 81, BerniniTask.VideoEditWithReferences)]
    [InlineData(2, 0, false, 81, BerniniTask.VideoInsertion)]
    internal void TheTaskFollowsTheMedia(int videos, int images, bool initImage, int frames, BerniniTask expected) =>
        Assert.Equal(expected, BerniniRequestRules.TaskFor(Request(videos, images, initImage), frames));

    [Theory]
    [InlineData(0, 0, true, 81)]
    [InlineData(1, 0, true, 1)]
    [InlineData(0, 1, true, 1)]
    public void AnInitImageThatWouldBeMisreadIsRefused(int videos, int images, bool initImage, int frames) =>
        Assert.NotNull(BerniniRequestRules.Refusal(Request(videos, images, initImage), frames));

    [Fact]
    public void AnImageEditAndPlainReferencesAreNotRefused()
    {
        Assert.Null(BerniniRequestRules.Refusal(Request(0, 0, true), 1));
        Assert.Null(BerniniRequestRules.Refusal(Request(1, 2, false), 81));
    }

    [Fact]
    public void AGuidanceScaleOfOneRunsOneFullyConditionedForward()
    {
        using Tensor latent = new(new TensorShape([1L, 1, 1, 2, 2]), DType.F32);
        WanInContextGuidance guidance = BerniniRequestRules.BuildGuidance(BerniniTask.VideoEditWithReferences, [latent], [latent], 1f);

        WanGuidanceBranch branch = Assert.Single(guidance.Branches);
        Assert.True(branch.UsesPrompt);
        Assert.Equal([1f, 2f], branch.Context.Select(stream => stream.SourceId));
    }

    [Theory]
    [InlineData("bernini_1.3b", "model.safetensors", "bernini-r")]
    [InlineData("bernini_high", "model.safetensors", "bernini-r")]
    [InlineData(null, "wan2.2_bernini_r_low_noise_Q4.gguf", "bernini-r")]
    [InlineData(null, "wan2.1_t2v_1.3B_fp16.safetensors", "base")]
    public void ItIsToldFromPlainWanByItsMetadataOrItsName(string? modelType, string fileName, string expected)
    {
        Dictionary<string, TensorShape> shapes = new() { ["patch_embedding.weight"] = new TensorShape([1536L, 16, 1, 2, 2]) };
        Dictionary<string, string> metadata = modelType is null ? [] : new() { ["model_type"] = modelType };
        CheckpointProbe probe = new(new HashSet<string>(shapes.Keys, StringComparer.Ordinal), shapes, metadata, [fileName]);

        Assert.Equal(expected, ModelVariantResolver.Classify(WanVideoVariants.Catalog, probe, ["wan-21-1_3b"]).Id);
    }

    [Theory]
    [InlineData("bernini-r-1.3b", 1)]
    [InlineData("bernini-r-a14b", 2)]
    public void TheCatalogEntriesResolveToTheRecipe(string id, int files)
    {
        Assert.Equal(files, ModelCatalog.Find(id)!.Assets.Count());
        Assert.IsType<BerniniRecipe>(VideoRecipeRegistry.Resolve(id));
    }

    private static VideoRequest Request(int videos, int images, bool initImage) => new()
    {
        Prompt = "p", InitImage = initImage ? Picture : null, ReferenceVideos = [.. Enumerable.Repeat(Clip, videos)],
        ReferenceImages = [.. Enumerable.Repeat(Picture, images)],
    };
}
