using System.Reflection;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.Engine.Tests.Services;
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
    public void DriverOomRetiresTheCacheBeforeSweepingAfterTheFinalLease()
    {
        IBackend backend = DispatchProxy.Create<IBackend, AudioRuntimeRetryTests.SweepBackend>();
        using InferenceEngine engine = new(backend, "cpu");
        AudioRuntimeRetryTests.SweepBackend device = (AudioRuntimeRetryTests.SweepBackend)backend;
        LeasedRecipe first = engine.GetOrConstructRecipeLeased(_image);
        LeasedRecipe other = engine.GetOrConstructRecipeLeased(_image);
        Probe model = Assert.IsType<Probe>(first.Pipeline);
        Assert.Same(model, other.Pipeline);
        OutOfVramException failure = new(4096, 0);
        Assert.Same(failure, Assert.Throws<OutOfVramException>(() => engine.GenerateWithVramCleanup<int>(() => throw failure)));
        first.Lease.Dispose();
        Assert.Equal(0, model.Disposals);
        Assert.Equal(0, device.Sweeps);
        other.Lease.Dispose();
        Assert.Equal(1, model.Disposals);
        Assert.Equal(1, device.Sweeps);
        Assert.Empty(engine.LoadedPipelineKeys);
        LeasedRecipe retry = engine.GetOrConstructRecipeLeased(_image);
        Assert.NotSame(model, retry.Pipeline);
        retry.Lease.Dispose();
        Assert.Equal(1, device.Sweeps);
    }

    [Fact]
    public void LastReleaseWhileTheDeviceIsBusyRetriesOnTheNextLookup()
    {
        using IDisposable profile = KnobProfileScope.Push(KnobProfile.Create("recovery").With(EngineKnobs.SameGpuConcurrent, false));
        IBackend backend = DispatchProxy.Create<IBackend, AudioRuntimeRetryTests.SweepBackend>();
        using InferenceEngine engine = new(backend, "cpu");
        AudioRuntimeRetryTests.SweepBackend device = (AudioRuntimeRetryTests.SweepBackend)backend;
        LeasedRecipe first = engine.GetOrConstructRecipeLeased(_image);
        Assert.Throws<OutOfVramException>(() => engine.GenerateWithVramCleanup<int>(() => throw new OutOfVramException(4096, 0)));
        device.Device = DeviceKind.Cuda(61249);
        using (DeviceGate.Acquire(backend))
        {
            first.Lease.Dispose();
            Assert.Equal(0, device.Sweeps);
            Assert.Equal(0, Assert.IsType<Probe>(first.Pipeline).Disposals);
        }
        device.Device = DeviceKind.Cpu;
        LeasedRecipe retry = engine.GetOrConstructRecipeLeased(_image);
        Assert.NotSame(first.Pipeline, retry.Pipeline);
        Assert.Equal(1, device.Sweeps);
        retry.Lease.Dispose();
        Assert.Equal(1, device.Sweeps);
    }

    [Fact]
    public void LastReleaseDuringConstructionRetriesBeforeReusingVideo()
    {
        using InferenceEngine engine = new("cpu");
        LeasedVideoRecipe first = engine.GetOrConstructVideoRecipeLeased(_video);
        Assert.Throws<OutOfVramException>(() => engine.GenerateWithVramCleanup<int>(() => throw new OutOfVramException(4096, 0)));
        // The idle-pipeline path owns the construction turn here. Abort before it removes any victims.
        engine.ActivationCopyFailureForTests = () =>
        {
            first.Lease.Dispose();
            throw new InvalidOperationException("injected copy failure");
        };
        Assert.Throws<InvalidOperationException>(() => engine.GenerateWithIdlePipelinesReleased(static () => true, default));
        engine.ActivationCopyFailureForTests = null;
        Assert.Equal(0, Assert.IsType<Probe>(first.Pipeline).Disposals);
        LeasedVideoRecipe retry = engine.GetOrConstructVideoRecipeLeased(_video);
        Assert.NotSame(first.Pipeline, retry.Pipeline);
        Assert.Equal(1, Assert.IsType<Probe>(first.Pipeline).Disposals);
        retry.Lease.Dispose();
        Assert.Equal(0, Assert.IsType<Probe>(retry.Pipeline).Disposals);
    }

    [Fact]
    public void ABackendResetCannotCarryRecoveryIntoTheReplacementCache()
    {
        using InferenceEngine engine = new("cpu");
        LeasedRecipe failed = engine.GetOrConstructRecipeLeased(_image);
        Assert.Throws<OutOfVramException>(() => engine.GenerateWithVramCleanup<int>(() => throw new OutOfVramException(4096, 0)));
        engine.SetBackend("cpu");
        LeasedRecipe fresh = engine.GetOrConstructRecipeLeased(_image);
        Assert.NotSame(failed.Pipeline, fresh.Pipeline);
        failed.Lease.Dispose();
        fresh.Lease.Dispose();
        Assert.Single(engine.LoadedPipelineKeys);
        Assert.Equal(0, Assert.IsType<Probe>(fresh.Pipeline).Disposals);
    }

    [Fact]
    public void OomEvictsAnIdleVideoEvenWhenDisposalFailsAndPreservesTheGenerationError()
    {
        using InferenceEngine engine = new("cpu");
        LeasedVideoRecipe video = engine.GetOrConstructVideoRecipeLeased(_video);
        Probe model = Assert.IsType<Probe>(video.Pipeline);
        video.Lease.Dispose();
        model.FailDispose = true;
        AggregateException failure = new(new OutOfVramException(4096, 0));
        Assert.Same(failure, Assert.Throws<AggregateException>(() => engine.GenerateWithVramCleanup<int>(() => throw failure)));
        Assert.Equal(1, model.Disposals);
        Assert.Empty(engine.LoadedPipelineKeys);
        LeasedVideoRecipe retry = engine.GetOrConstructVideoRecipeLeased(_video);
        Assert.NotSame(model, retry.Pipeline);
        retry.Lease.Dispose();
    }

    [Fact]
    public void ExplicitKeepBlocksOomSweepAndWarmRequestsRemainUsable()
    {
        IBackend backend = DispatchProxy.Create<IBackend, AudioRuntimeRetryTests.SweepBackend>();
        using InferenceEngine engine = new(backend, "cpu");
        ImageRequest request = new() { Prompt = "", Memory = new MemoryPolicy { Retention = "keep" } };
        LeasedRecipe image = engine.GetOrConstructRecipeLeased(_image, request);
        Assert.Throws<OutOfVramException>(() => engine.GenerateWithVramCleanup<int>(() => throw new OutOfVramException(4096, 0)));
        image.Lease.Dispose();
        LeasedRecipe next = engine.GetOrConstructRecipeLeased(_image, request);
        Assert.Same(image.Pipeline, next.Pipeline);
        next.Lease.Dispose();
        Assert.Equal(0, ((AudioRuntimeRetryTests.SweepBackend)backend).Sweeps);
        Assert.Equal(0, Assert.IsType<Probe>(image.Pipeline).Disposals);
    }

    [Fact]
    public void UnloadOnTheLastLeaseCompletesPendingOomRecoveryOnce()
    {
        using InferenceEngine engine = new("cpu");
        VideoRequest request = new() { Prompt = "", Memory = new MemoryPolicy { Retention = "unload" } };
        LeasedVideoRecipe video = engine.GetOrConstructVideoRecipeLeased(_video, request);
        Assert.Throws<OutOfVramException>(() => engine.GenerateWithVramCleanup<int>(() => throw new OutOfVramException(4096, 0)));
        video.Lease.Dispose();
        Assert.Equal(1, Assert.IsType<Probe>(video.Pipeline).Disposals);
        Assert.Empty(engine.LoadedPipelineKeys);
        LeasedRecipe next = engine.GetOrConstructRecipeLeased(_image);
        next.Lease.Dispose();
        Assert.Equal(0, Assert.IsType<Probe>(next.Pipeline).Disposals);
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
        internal bool FailDispose { get; set; }

        public ImageResult Generate(ImageRequest request, ImageEffectiveSettings settings, IProgress<StepPreview>? progress,
            CancellationToken cancel) => throw new NotSupportedException();

        public VideoGenerationResult Generate(VideoRequest request, VideoEffectiveSettings settings, IProgress<StepPreview>? progress,
            CancellationToken cancel) => throw new NotSupportedException();

        public void Dispose()
        {
            Disposals++;
            if (FailDispose) throw new IOException("Injected release failure.");
        }
    }
}
