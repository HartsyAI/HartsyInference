using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.Engine.Tests.Features;

/// <summary>What <see cref="PromptUpsamplingStage"/> does to image pipelines an earlier request left cached: an idle one is disposed before the
/// upsampler runs, and one another request still holds keeps everything it has on the device.</summary>
public sealed class PromptUpsamplingStageTests
{
    private const string Family = "upsampling-stage-probe";
    private static readonly ProbeRecipe Probe = new();

    [Fact]
    public Task AnIdlePipeline_IsDisposedBeforeTheUpsamplerRuns() => WithEngine("cpu", async (engine, spec) =>
    {
        ImageResult first = await engine.Images.GenerateAsync(spec, new ImageRequest { Prompt = "a cat" });
        ProbePipeline kept = Assert.Single(Probe.Built);
        ImageResult upsampled = await engine.Images.GenerateAsync(spec, Upsampled("a cat"));
        Assert.Equal([true], Probe.KeptWereDisposed);
        Assert.True(kept.Disposed);
        Assert.Equal(2, Probe.Built.Count);
        Assert.Equal((ProbePipeline.Value, "caption of a cat"), (first.Rgb[0], Probe.Built[1].LastPrompt));
        Assert.Equal(first.Rgb, upsampled.Rgb);
    });

    [Fact]
    public Task APipelineAnotherRequestHolds_IsKept() => WithEngine("cpu", HoldsItsPipeline);

    /// <summary>The held pipeline's tensor has no host copy when the stage starts, and the upsampler ends with an activation sweep, as
    /// <see cref="Flux3PromptUpsampler"/> does. Either the stage's own release or that sweep could turn the tensor into zeros.</summary>
    [CudaDeviceFact]
    [Trait("Category", "GpuIntegration")]
    public Task OnCuda_APipelineAnotherRequestHolds_KeepsItsDeviceMemory() => WithEngine("cuda", HoldsItsPipeline);

    [CudaDeviceFact]
    [Trait("Category", "GpuIntegration")]
    public async Task OnCuda_AHeldPipelineSurvivesAnIdleOneBeingReleased()
    {
        if (RecipeRegistry.Resolve(Family) is null)
            RecipeRegistry.Register(Probe);
        Probe.Built.Clear();
        Probe.KeptWereDisposed.Clear();
        string idleFile = Path.Combine(Path.GetTempPath(), $"{Family}-idle-{Guid.NewGuid():N}.safetensors");
        string heldFile = Path.Combine(Path.GetTempPath(), $"{Family}-held-{Guid.NewGuid():N}.safetensors");
        await File.WriteAllBytesAsync(idleFile, []);
        await File.WriteAllBytesAsync(heldFile, []);
        try
        {
            using InferenceEngine engine = new("cuda");
            ModelSpec idle = new() { Requested = Family, Modality = Modality.Image, LocalPath = idleFile };
            ModelSpec held = new() { Requested = Family, Modality = Modality.Image, LocalPath = heldFile };
            // The idle one is built and its lease released; the held one is built keeping the idle one cached, so both are in the cache.
            LeasedRecipe idleLeased = engine.GetOrConstructRecipeLeased(idle);
            idleLeased.Lease.Dispose();
            ProbePipeline idlePipeline = (ProbePipeline)idleLeased.Pipeline;
            LeasedRecipe leased = engine.GetOrConstructRecipeLeased(held, alsoKeepPath: idleFile);
            using IDisposable lease = leased.Lease;
            ProbePipeline heldPipeline = (ProbePipeline)leased.Pipeline;
            heldPipeline.Prepare();
            // The idle one is really cached before the release: a cache hit returns the same instance.
            LeasedRecipe cachedIdle = engine.GetOrConstructRecipeLeased(idle);
            Assert.Same(idlePipeline, cachedIdle.Pipeline);
            cachedIdle.Lease.Dispose();
            Assert.False(idlePipeline.Disposed);
            // The stage's order of work: idle pipelines are released, then the upsampler's sweep runs.
            engine.GenerateWithIdlePipelinesReleased(() =>
            {
                engine.Backend.FreeActivations();
                return true;
            }, CancellationToken.None);
            Assert.Equal((float)ProbePipeline.Value, heldPipeline.ReadKept());
            Assert.True(idlePipeline.Disposed, "the idle pipeline was not released");
        }
        finally
        {
            File.Delete(idleFile);
            File.Delete(heldFile);
        }
    }

    /// <summary>A failed copy of a held pipeline's activations: nothing is removed, so the idle pipeline stays cached and undisposed.</summary>
    [Fact]
    public async Task AFailedActivationCopy_LeavesTheIdlePipelineCached()
    {
        if (RecipeRegistry.Resolve(Family) is null)
            RecipeRegistry.Register(Probe);
        Probe.Built.Clear();
        string idleFile = Path.Combine(Path.GetTempPath(), $"{Family}-cp-idle-{Guid.NewGuid():N}.safetensors");
        string heldFile = Path.Combine(Path.GetTempPath(), $"{Family}-cp-held-{Guid.NewGuid():N}.safetensors");
        await File.WriteAllBytesAsync(idleFile, []);
        await File.WriteAllBytesAsync(heldFile, []);
        try
        {
            using InferenceEngine engine = new("cpu");
            ModelSpec idle = new() { Requested = Family, Modality = Modality.Image, LocalPath = idleFile };
            ModelSpec held = new() { Requested = Family, Modality = Modality.Image, LocalPath = heldFile };
            LeasedRecipe idleLeased = engine.GetOrConstructRecipeLeased(idle);
            idleLeased.Lease.Dispose();
            ProbePipeline idlePipeline = (ProbePipeline)idleLeased.Pipeline;
            LeasedRecipe leased = engine.GetOrConstructRecipeLeased(held, alsoKeepPath: idleFile);
            using IDisposable lease = leased.Lease;
            engine.ActivationCopyFailureForTests = () => throw new InvalidOperationException("the copy failed");
            Assert.Throws<InvalidOperationException>(() => engine.GenerateWithIdlePipelinesReleased(() => true, CancellationToken.None));
            Assert.False(idlePipeline.Disposed);
            LeasedRecipe cachedIdle = engine.GetOrConstructRecipeLeased(idle);
            Assert.Same(idlePipeline, cachedIdle.Pipeline);
            cachedIdle.Lease.Dispose();
        }
        finally
        {
            File.Delete(idleFile);
            File.Delete(heldFile);
        }
    }

    private static async Task HoldsItsPipeline(InferenceEngine engine, ModelSpec spec)
    {
        LeasedRecipe held = engine.GetOrConstructRecipeLeased(spec);
        using IDisposable lease = held.Lease;
        ProbePipeline pipeline = (ProbePipeline)held.Pipeline;
        pipeline.Prepare();
        ImageResult upsampled = await engine.Images.GenerateAsync(spec, Upsampled("a cat"));
        Assert.Equal([false], Probe.KeptWereDisposed);
        Assert.Same(pipeline, Assert.Single(Probe.Built));
        Assert.All(upsampled.Rgb, static value => Assert.Equal(ProbePipeline.Value, value));
    }

    private static ImageRequest Upsampled(string prompt) =>
        new() { Prompt = prompt, Extra = new Dictionary<string, object> { [RequestExtras.PromptUpsampler] = Path.GetTempPath() } };

    private static async Task WithEngine(string backend, Func<InferenceEngine, ModelSpec, Task> test)
    {
        if (RecipeRegistry.Resolve(Family) is null)
            RecipeRegistry.Register(Probe);
        Probe.Built.Clear();
        Probe.KeptWereDisposed.Clear();
        string checkpoint = Path.Combine(Path.GetTempPath(), $"{Family}-{Guid.NewGuid():N}.safetensors");
        await File.WriteAllBytesAsync(checkpoint, []);
        try
        {
            using InferenceEngine engine = new(backend);
            await test(engine, new ModelSpec { Requested = Family, Modality = Modality.Image, LocalPath = checkpoint });
        }
        finally
        {
            File.Delete(checkpoint);
        }
    }

    private sealed class ProbeRecipe : IArchitectureRecipe
    {
        public List<ProbePipeline> Built { get; } = [];

        /// <summary>Per upsampler run, whether the first pipeline was disposed by then.</summary>
        public List<bool> KeptWereDisposed { get; } = [];

        public string Name => Family;

        public bool Matches(string familyId) => familyId == Family;

        public IRecipePipeline Construct(RecipeContext context)
        {
            ProbePipeline pipeline = new(context.Backend);
            Built.Add(pipeline);
            return pipeline;
        }

        public ImageFeatures Supports => ImageFeatures.None;

        public ImageDefaults Defaults { get; } = new() { Steps = 1, CfgScale = 1f, Width = 64, Height = 64 };

        public string? PromptUpsamplerRepo => "nobody/nothing";

        public IPromptUpsampler OpenPromptUpsampler(string folder, IBackend backend, string? precision) => new ProbeUpsampler(this);
    }

    private sealed class ProbeUpsampler(ProbeRecipe recipe) : IPromptUpsampler
    {
        public string Upsample(IBackend backend, string prompt, IReadOnlyList<ImageData> references, CancellationToken cancel = default)
        {
            recipe.KeptWereDisposed.Add(recipe.Built[0].Disposed);
            backend.FreeActivations();
            return $"caption of {prompt}";
        }

        public void Dispose()
        {
        }
    }

    /// <summary>Keeps one tensor on the device between runs, as a pipeline that believes its weights are resident does, and paints with it.</summary>
    private sealed class ProbePipeline(IBackend backend) : IRecipePipeline
    {
        public const byte Value = 42;

        private Tensor? _kept;

        public bool Disposed { get; private set; }

        public string? LastPrompt { get; private set; }

        public void Prepare()
        {
            if (_kept is not null)
                return;
            using Tensor source = new(new TensorShape(1, 16), DType.F32);
            source.AsSpan<float>().Fill(Value - 1);
            _kept = new Tensor(source.Shape, DType.F32);
            backend.AddScalar(_kept, source, 1f);
        }

        public ImageResult Generate(ImageRequest request, ImageEffectiveSettings settings, IProgress<StepPreview>? progress, CancellationToken cancel)
        {
            LastPrompt = request.Prompt;
            Prepare();
            byte[] rgb = new byte[settings.Width * settings.Height * 3];
            rgb.AsSpan().Fill((byte)_kept!.AsReadOnlySpan<float>()[0]);
            return new ImageResult { Rgb = rgb, Width = settings.Width, Height = settings.Height, Seed = 0 };
        }

        /// <summary>The kept value, read back from the device or from the host copy.</summary>
        public float ReadKept() => _kept!.AsReadOnlySpan<float>()[0];

        public void Dispose()
        {
            Disposed = true;
            _kept?.Dispose();
            backend.FreeActivations();
        }
    }
}
