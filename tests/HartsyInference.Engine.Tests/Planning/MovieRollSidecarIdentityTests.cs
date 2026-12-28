using System.Reflection;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;
using Sidecars = HartsyInference.Engine.Planning.VideoProfileResolver.MovieRollSidecars;

namespace HartsyInference.Engine.Tests.MemoryAdmission;

public sealed class MovieRollSidecarIdentityTests : IDisposable
{
    private readonly DirectoryInfo _root = Directory.CreateTempSubdirectory("movieroll-identity-");
    private readonly IDisposable _scope;
    private readonly string _vae;
    private readonly string _text;

    public MovieRollSidecarIdentityTests()
    {
        _scope = KnobProfile.Create("movieroll-identity").With(EngineKnobs.ModelsRoot, _root.FullName)
            .With(EngineKnobs.SideModelAutofetch, false).Push();
        _vae = ModelDownloader.TargetPath(SideModels.MovieRollVae);
        _text = ModelDownloader.TargetPath(SideModels.Qwen25Vl7BHunyuan);
        foreach (string path in new[] { _vae, _text })
        {
            Assert.StartsWith(_root.FullName, path);
            Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        }
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ReplacingEitherSidecarInvalidatesTheWarmKey(bool vae)
    {
        File.WriteAllBytes(_vae, [1]);
        File.WriteAllBytes(_text, [2]);
        Sidecars warm = Sidecars.Capture();
        Assert.Equal(warm.Suffix, warm.Refresh(requireBoth: true).Suffix);
        Assert.DoesNotContain(_root.FullName, warm.Suffix);
        string path = vae ? _vae : _text;
        DateTime initial = File.GetLastWriteTimeUtc(path);
        File.SetLastWriteTimeUtc(path, initial.AddMinutes(-5));
        Assert.NotEqual(warm.Suffix, Sidecars.Capture().Suffix);
        Assert.Throws<InvalidOperationException>(() => warm.Refresh(requireBoth: false));
        File.WriteAllBytes(path, [3, 4]);
        File.SetLastWriteTimeUtc(path, initial);
        Assert.NotEqual(warm.Suffix, Sidecars.Capture().Suffix);
        Assert.Throws<InvalidOperationException>(() => warm.Refresh(requireBoth: true));
        File.Delete(path);
        Assert.Throws<InvalidOperationException>(() => warm.Refresh(requireBoth: false));
    }

    [Fact]
    public void MovingToAnotherModelRootWithIdenticalFileSizesAndTimesRequiresANewPipeline()
    {
        File.WriteAllBytes(_vae, [1]);
        File.WriteAllBytes(_text, [2]);
        Sidecars original = Sidecars.Capture();
        string other = _root.CreateSubdirectory("other").FullName;
        using IDisposable scope = KnobProfile.Create("other-models").With(EngineKnobs.ModelsRoot, other).Push();
        foreach ((string source, string target) in new[]
        {
            (_vae, ModelDownloader.TargetPath(SideModels.MovieRollVae)),
            (_text, ModelDownloader.TargetPath(SideModels.Qwen25Vl7BHunyuan)),
        })
        {
            Assert.StartsWith(other, target);
            Directory.CreateDirectory(Path.GetDirectoryName(target)!);
            File.Copy(source, target);
            File.SetLastWriteTimeUtc(target, File.GetLastWriteTimeUtc(source));
        }
        Assert.NotEqual(original.Suffix, Sidecars.Capture().Suffix);
        Assert.Throws<InvalidOperationException>(() => original.Refresh(requireBoth: true));
    }

    [Fact]
    public void FirstConstructionPublishesOnlyTheCompleteIdentity()
    {
        Sidecars initial = Sidecars.Capture();
        File.WriteAllBytes(_vae, [1]);
        Sidecars waiting = initial.Refresh(requireBoth: false);
        Assert.Throws<InvalidOperationException>(() => waiting.Refresh(requireBoth: true));
        File.WriteAllBytes(_text, [2]);
        string published = waiting.Refresh(requireBoth: true).Suffix;
        Assert.NotEqual(initial.Suffix, published);
        Assert.NotEqual(waiting.Suffix, published);
        Assert.Equal(initial.Refresh(requireBoth: true).Suffix, published);
        Assert.Equal(Sidecars.Capture().Suffix, published);
    }

    [Fact]
    public void ChangedDuringAdmissionStopsBeforeReadingTheCheckpointPayload()
    {
        File.WriteAllBytes(_vae, [1]);
        File.WriteAllBytes(_text, [2]);
        string dit = Path.Combine(_root.FullName, "dit.safetensors");
        File.WriteAllBytes(dit, [0]);
        ModelSpec spec = new() { Modality = Modality.Video, Requested = "movieroll", LocalPath = dit };
        using InferenceEngine engine = new("cpu");
        engine.HostMemoryProbe = () =>
        {
            File.Delete(_text);
            return new HostMemoryReading(64L << 30, 32L << 30, 32L << 30);
        };
        InvalidOperationException changed = Assert.Throws<InvalidOperationException>(() => engine.GetOrConstructVideoRecipeLeased(spec));
        Assert.Contains("MovieRoll", changed.Message);
        Assert.DoesNotContain(_root.FullName, changed.Message);
        Assert.Empty(engine.LoadedPipelineKeys);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void OfflineColdLoadRequiresBothHeadersBeforeTakingAReservation(bool hasVae)
    {
        if (hasVae) File.WriteAllBytes(_vae, [1]);
        string dit = Path.Combine(_root.FullName, "dit.safetensors");
        File.WriteAllBytes(dit, [0]);
        ModelSpec spec = new() { Modality = Modality.Video, Requested = "movieroll", LocalPath = dit };
        using InferenceEngine engine = new("cpu");
        engine.HostMemoryProbe = () => throw new InvalidOperationException("Partial sidecar admission.");
        FileNotFoundException missing = Assert.Throws<FileNotFoundException>(() => engine.GetOrConstructVideoRecipeLeased(spec));
        Assert.Contains(Path.GetFileName(hasVae ? _text : _vae), missing.Message);
        Assert.Empty(engine.LoadedPipelineKeys);
    }

    [Fact]
    public async Task WarmPreviewCreditsTheLoadedHostCopiesOnlyForTheSamePipeline()
    {
        ModelSpec spec = TinyMovieRoll();
        MemoryEstimateRequest work = new(480, 272, 17);
        using InferenceEngine engine = new("cpu");
        long bytes = CheckpointMemoryProfile.For(spec).HostEstimate(false).StagedBytes;
        Assert.True(bytes > 0);
        HostMemoryReading machine = new(16L << 30, 8L << 30, bytes - 1);
        engine.HostMemoryProbe = () => machine;
        MemoryFit cold = await engine.MemoryEstimation.AssessAsync(spec, work);
        Assert.Equal(MemoryFitVerdict.Infeasible, cold.Verdict);
        Assert.Equal(bytes, cold.Host!.Load!.CommitBytes);

        // Seed the default recipe identity without constructing the production sized DiT.
        VideoRequest request = new() { Prompt = "test" };
        VideoPlan plan = await engine.VideoPlanning.PlanAsync(spec, request);
        string key = $"video-recipe:{spec.LocalPath}|{plan.CacheIdentity}{engine.Placement.CacheKey()}{Sidecars.Capture().Suffix}";
        FieldInfo field = typeof(InferenceEngine).GetField("_videoRecipePipelines", BindingFlags.NonPublic | BindingFlags.Instance)!;
        Dictionary<string, IVideoRecipePipeline> pipelines = Assert.IsType<Dictionary<string, IVideoRecipePipeline>>(field.GetValue(engine));
        Probe pipeline = new();
        pipelines.Add(key, pipeline);
        LeasedVideoRecipe hit = engine.GetOrConstructVideoRecipeLeased(spec, request, plan);
        using (hit.Lease) Assert.Same(pipeline, hit.Pipeline);
        MemoryFit warm = await engine.MemoryEstimation.AssessAsync(spec, work);
        Assert.Equal(MemoryFitVerdict.Unknown, warm.Verdict);
        Assert.True(warm.Host!.Load!.Cached);
        Assert.Equal(0, warm.Host.Load.CommitBytes);
        Assert.Equal(bytes, warm.Host.Estimate.StagedBytes);
        Assert.Equal(MemoryFitVerdict.Infeasible,
            (await engine.MemoryEstimation.AssessAsync(spec, work with { Memory = new MemoryPolicy { RamLimit = "1" } })).Verdict);
        Assert.Null(engine.CachedMovieRollKey(spec, work with { Components = new ComponentOverrides() }, new()));
        Assert.Null(engine.CachedMovieRollKey(spec, work, new MemoryPolicy { Retention = "keep" }));
        engine.HostMemoryProbe = () =>
        {
            File.SetLastWriteTimeUtc(_text, File.GetLastWriteTimeUtc(_text).AddMinutes(-5));
            return machine;
        };
        MemoryFit replaced = await engine.MemoryEstimation.AssessAsync(spec, work);
        Assert.Equal(MemoryFitVerdict.Infeasible, replaced.Verdict);
        Assert.False(replaced.Host!.Load!.Cached);
    }

    private ModelSpec TinyMovieRoll()
    {
        string dit = Path.Combine(_root.FullName, "dit.safetensors");
        using Tensor tiny = new(new TensorShape(2, 2), DType.F16);
        SafeTensorsWriter.Save(dit, new Dictionary<string, Tensor> { ["transformer_blocks.0.attn.to_q.weight"] = tiny });
        SafeTensorsWriter.Save(_vae, new Dictionary<string, Tensor> { ["encoder.norm_out.gamma"] = tiny, ["decoder.norm_out.gamma"] = tiny });
        Dictionary<string, Tensor> weights = new() { ["embed_tokens.weight"] = tiny, ["norm.weight"] = tiny };
        for (int i = 0; i < LlamaStyleEncoderConfig.Qwen2_5_VL_7B.NumLayers; i++)
        {
            foreach (string name in new[] { "input_layernorm", "post_attention_layernorm", "self_attn.q_proj", "self_attn.k_proj",
                "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj" })
                weights[$"layers.{i}.{name}.weight"] = tiny;
        }
        SafeTensorsWriter.Save(_text, weights);
        return new ModelSpec { Modality = Modality.Video, Requested = "movieroll", LocalPath = dit };
    }

    private sealed class Probe : IVideoRecipePipeline
    {
        public VideoGenerationResult Generate(VideoRequest request, VideoEffectiveSettings settings, IProgress<StepPreview>? progress,
            CancellationToken cancel) => throw new NotSupportedException();
        public void Dispose() { }
    }

    [Fact]
    public void WarmHostReuseStillRequiresDeviceRoomForTheNextQwenUpload()
    {
        using IBackend backend = DispatchProxy.Create<IBackend, PixVidMemoryTests.EncoderBackend>();
        MemoryPolicy policy = new() { VramReserve = "20" };
        VramPolicy vram = VramPolicy.For(VramTier.Auto) with { PhaseUnload = LeverState.On };
        HostMemoryReading machine = new(16L << 30, 8L << 30, 39);
        HostMemoryEstimate copies = new() { OwnedBytes = 40, StagedBytes = 40, MappedBytes = 0, Declared = true, Parts = [] };
        HostMemoryFit host = new() { Estimate = copies, Verdict = HostMemoryVerdict.Tight, Reason = "cold" };
        MemoryEstimate primary = new()
        {
            FamilyId = "movieroll", Accuracy = MemoryEstimateAccuracy.HeaderOnly,
            Phases = [new(MemoryComponent.TextEncoder, 80, 10, 0, false), new(MemoryComponent.Denoiser, 5, 70, 0, false)],
        };
        long expected = RecipeMemoryAdmission.GenerationDeviceBytes(primary, swapExpert: false);
        Assert.Equal(90, expected);
        void Check(long free, bool cached)
        {
            ((PixVidMemoryTests.EncoderBackend)backend).Free = free;
            long room = RecipeMemoryAdmission.DeviceRoom(backend, policy, 0)!.Value;
            HostMemoryDevice device = new(false, room, static _ => true, vram, false);
            RecipeMemoryAdmission.Preview(machine, device, backend, policy, host, primary, false, room, cached: cached);
        }
        Assert.Throws<OutOfHostMemoryException>(() => Check(110, cached: false));
        Check(110, cached: true);
        Assert.Throws<OutOfVramException>(() => Check(109, cached: true));
        Assert.Equal(70, RecipeMemoryAdmission.GenerationDeviceBytes(primary with { FamilyId = "other" }, swapExpert: false));
    }

    public void Dispose()
    {
        _scope.Dispose();
        _root.Delete(recursive: true);
    }
}
