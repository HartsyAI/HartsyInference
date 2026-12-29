using HartsyInference.Core.Memory.Vram;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.ModelAssets.Metadata;
using Xunit;

namespace HartsyInference.Engine.Tests.MemoryAdmission;

/// <summary>CPU probes exercise the real recipe cache, lease accounting and eviction without loading a checkpoint.</summary>
public sealed class RecipeRetentionTests : IDisposable
{
    private const string ImageName = "retention-test-image";
    private const string VideoName = "retention-test-video";
    private readonly ModelSpec _image = new() { Requested = ImageName, Modality = Modality.Image, LocalPath = Path.GetTempFileName() };
    private readonly ModelSpec _video = new() { Requested = VideoName, Modality = Modality.Video, LocalPath = Path.GetTempFileName() };

    static RecipeRetentionTests()
    {
        RecipeRegistry.Register(new ImageRecipe());
        VideoRecipeRegistry.Register(new VideoRecipe());
    }

    public void Dispose()
    {
        File.Delete(_image.LocalPath!);
        File.Delete(_video.LocalPath!);
    }

    [Fact]
    public void ReplacingACheckpointAtTheSamePathRetiresOnlyTheOldVersion()
    {
        using InferenceEngine engine = new("cpu");
        ImageRequest request = new() { Prompt = "", Memory = new MemoryPolicy { Retention = "keep" } };
        Probe original = Assert.IsType<Probe>(engine.GetOrConstructRecipe(_image, request));
        Assert.Same(original, engine.GetOrConstructRecipe(_image, request));

        File.WriteAllBytes(_image.LocalPath!, [1, 2, 3]);
        Probe replacement = Assert.IsType<Probe>(engine.GetOrConstructRecipe(_image, request));

        Assert.NotSame(original, replacement);
        Assert.Equal(1, original.Disposals);
        Assert.Same(replacement, engine.GetOrConstructRecipe(_image, request));
        Assert.Equal(0, replacement.Disposals);
    }

    [Fact]
    public async Task MissingRestoreEmbeddingPreservesTheResidentImage()
    {
        using InferenceEngine engine = new("cpu");
        LeasedRecipe image = engine.GetOrConstructRecipeLeased(_image, new ImageRequest { Prompt = "" });
        image.Lease.Dispose();
        Probe resident = Assert.IsType<Probe>(image.Pipeline);
        string folder = Directory.CreateTempSubdirectory("hartsy-restore-missing-").FullName;
        try
        {
            string path = Path.Combine(folder, "dit.safetensors");
            File.WriteAllBytes(path, [1]);
            File.WriteAllBytes(Path.Combine(folder, "vae.safetensors"), [1]);
            File.WriteAllBytes(Path.Combine(folder, "neg_emb.pt"), [1]);
            ModelSpec spec = new() { Modality = Modality.Restore, Requested = path, LocalPath = path };
            RestoreRequest request = new() { Image = new ImageData { Width = 16, Height = 16, Rgb = new byte[16 * 16 * 3] } };
            await Assert.ThrowsAsync<FileNotFoundException>(async () =>
            {
                await foreach (VideoFrame _ in engine.Restore.RestoreAsync(spec, request)) { }
            });
            Assert.Equal(0, resident.Disposals);
            Assert.Single(engine.LoadedPipelineKeys);
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    [Fact]
    public void UnloadWaitsForFinalImageLeaseAndRebuildsOnNextRequest()
    {
        using InferenceEngine engine = new("cpu");
        ImageRequest request = new() { Prompt = "", Memory = new MemoryPolicy { Retention = "unload" } };
        LeasedRecipe first = engine.GetOrConstructRecipeLeased(_image, request);
        LeasedRecipe second = engine.GetOrConstructRecipeLeased(_image, request);
        Probe pipeline = Assert.IsType<Probe>(first.Pipeline);
        Assert.Same(pipeline, second.Pipeline);
        first.Lease.Dispose();
        first.Lease.Dispose();
        Assert.Equal(0, pipeline.Disposals);
        Assert.Single(engine.LoadedPipelineKeys);
        second.Lease.Dispose();
        Assert.Equal(1, pipeline.Disposals);
        Assert.Empty(engine.LoadedPipelineKeys);
        LeasedRecipe next = engine.GetOrConstructRecipeLeased(_image, request);
        Assert.NotSame(pipeline, next.Pipeline);
        next.Lease.Dispose();
        Assert.Equal(1, Assert.IsType<Probe>(next.Pipeline).Disposals);
    }

    [Fact]
    public void EngineUnloadAppliesToVideoAfterFailedGeneration()
    {
        using InferenceEngine engine = new("cpu", new EngineOptions { Memory = new MemoryPolicy { Retention = "unload" } });
        LeasedVideoRecipe loaded = engine.GetOrConstructVideoRecipeLeased(_video);
        Probe pipeline = Assert.IsType<Probe>(loaded.Pipeline);
        Assert.Throws<InvalidOperationException>(() =>
        {
            using IDisposable lease = loaded.Lease;
            engine.GenerateWithVramCleanup<int>(() => throw new InvalidOperationException("generation failed"));
        });
        Assert.Equal(1, pipeline.Disposals);
        Assert.Empty(engine.LoadedPipelineKeys);
        Assert.Throws<NotSupportedException>(() => engine.GetOrConstructVideoRecipe(_video));
    }

    [Fact]
    public void KeepSurvivesCheckpointSwitchAndIdleSweepUntilExplicitFree()
    {
        using InferenceEngine engine = new("cpu");
        MemoryPolicy keep = new() { Retention = "keep" };
        LeasedRecipe image = engine.GetOrConstructRecipeLeased(_image, new ImageRequest { Prompt = "", Memory = keep });
        image.Lease.Dispose();
        LeasedVideoRecipe video = engine.GetOrConstructVideoRecipeLeased(_video, new VideoRequest { Prompt = "", Memory = keep });
        video.Lease.Dispose();
        engine.GenerateWithIdlePipelinesReleased(static () => true, CancellationToken.None);
        Probe a = Assert.IsType<Probe>(image.Pipeline);
        Probe b = Assert.IsType<Probe>(video.Pipeline);
        Assert.Equal(0, a.Disposals);
        Assert.Equal(0, b.Disposals);
        engine.FreeMemory();
        Assert.Equal(1, a.Disposals);
        Assert.Equal(1, b.Disposals);
    }

    [Fact]
    public void ExplicitRetentionHasSeparateIdentityFromEquivalentLegacyLevers()
    {
        VramOverrides? legacy = RecipeMemoryAdmission.Overrides(null, new MemoryPolicy { Retention = "unload" }, null);
        Assert.NotEqual(RecipeMemoryAdmission.CacheSuffix(legacy), RecipeMemoryAdmission.CacheSuffix(legacy, "unload"));
    }

    [Fact]
    public void SessionThatOwnsTheDeviceGateCannotReenterItOnUnload()
    {
        using InferenceEngine engine = new("cpu");
        VideoRequest request = new()
        {
            Prompt = "",
            Extra = new Dictionary<string, object> { [DuoRecipePipeline.ConversationKey] = "1" },
            Memory = new MemoryPolicy { Retention = "unload" },
        };
        Assert.Throws<NotSupportedException>(() => engine.GetOrConstructVideoRecipeLeased(_video, request));
    }

    private sealed class ImageRecipe : IArchitectureRecipe
    {
        public string Name => ImageName;
        public bool Matches(string familyId) => familyId == Name;
        public ImageDefaults Defaults { get; } = new() { Steps = 1, CfgScale = 1f, Width = 64, Height = 64 };
        public PromptProfile? Prompt => null;
        public IRecipePipeline Construct(RecipeContext context) => new Probe();
    }

    private sealed class VideoRecipe : IVideoRecipe
    {
        public string Name => VideoName;
        public bool Matches(string familyId) => familyId == Name;
        public VideoDefaults Defaults { get; } = new() { Steps = 1, CfgScale = 1f, Width = 64, Height = 64, Frames = 5, Fps = 16 };
        public VideoConstraints Constraints { get; } = new() { Frames = FrameGrid.StepPlusOne(4, FrameNormalization.SnapNearest) };
        public PromptProfile? Prompt => null;
        public IVideoRecipePipeline Construct(RecipeContext context) => new Probe();
    }

    private sealed class Probe : IRecipePipeline, IVideoRecipePipeline
    {
        public int Disposals { get; private set; }

        public ImageResult Generate(ImageRequest request, ImageEffectiveSettings settings, IProgress<StepPreview>? progress,
            CancellationToken cancel) => throw new NotSupportedException();

        public VideoGenerationResult Generate(VideoRequest request, VideoEffectiveSettings settings, IProgress<StepPreview>? progress,
            CancellationToken cancel) => throw new NotSupportedException();

        public void Dispose() => Disposals++;
    }
}
