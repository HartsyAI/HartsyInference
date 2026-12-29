using HartsyInference.Core.Configuration;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Diffusion.Pipelines.MovieRoll;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Recipes.Image;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Variants;
using HartsyInference.Engine.Services;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;

namespace HartsyInference.Engine.Tests.HostMemory;

/// <summary>The host-memory term: what a run holds on the host, how it is judged against a machine given as plain numbers, and that
/// the check refuses before any weight loads, warns when tight, and claims nothing when the machine's memory is unknown.</summary>
[Collection(HartsyInference.Engine.Tests.Services.HostMemoryCountersCollection.Name)]
public sealed class HostMemoryPlanningTests : IDisposable
{
    private const long GiB = 1L << 30;
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "host-memory-" + Guid.NewGuid().ToString("N"));
    // Side-model lookups must not reach the network; with the encoder absent the estimate holds the DiT, the runtime and the staging.
    private readonly IDisposable _knobs = KnobProfile.Create("host-memory").With(EngineKnobs.SideModelAutofetch, false)
        .With(EngineKnobs.ModelsRoot, Path.Combine(Path.GetTempPath(), "host-memory-no-models")).Push();

    public HostMemoryPlanningTests() => Directory.CreateDirectory(_dir);

    [Theory]
    [InlineData(1, 1, "auto")]
    [InlineData(81, 5, "auto")]
    [InlineData(81, 5, "f16")]
    [InlineData(816, 51, "f32")]
    public void MovieRollPreviewAndCapUseTheActualRollingWindowAndEmittedFrames(int requested, int chunks, string storage)
    {
        using IDisposable knobs = KnobProfile.Create("movie-roll-profile").With(EngineKnobs.MovieRollKv, storage).Push();
        ModelSpec spec = new() { Requested = "movieroll", Modality = Modality.Video, LocalPath = WriteTinyTransformer(DType.BF16, out _) };
        CheckpointMemoryProfile profile = CheckpointMemoryProfile.For(spec);
        MemoryEstimate forecast = profile.Estimate(new(865, 481, requested), static _ => true);
        Assert.Equal(MemoryEstimateAccuracy.HeaderOnly, forecast.Accuracy);
        MemoryPhase denoiser = forecast.Phases.Single(static p => p.Component == MemoryComponent.Denoiser);
        MemoryPhase decoder = forecast.Phases.Single(static p => p.Component == MemoryComponent.Vae);
        HunyuanVideo15Config dit = HunyuanVideo15Config.Full;
        MovieRollSamplerOptions options = MovieRollRecipe.SamplerOptions(chunks);
        MovieRollMemoryPlan.Estimate actual = MovieRollMemoryPlan.Plan(options, MovieRollRecipe.DenoisingSteps.Length, dit.NumBlocks,
            30, 54, dit.HiddenSize, dit.MlpDim, storage == "f16" ? DType.F16 : DType.F32);
        Assert.Equal(actual.HeadroomBytes, denoiser.ActivationBytes);
        using HunyuanVideo15Vae vae = new(HunyuanVideo15VaeConfig.Default);
        Assert.Equal(MovieRollDecodePlan.For(vae, 0, 30, 54, options.OutputLatentFrames).MinimumBytes, decoder.ActivationBytes);
        if (chunks == 5 && storage == "auto")
        {
            Assert.True(actual.KvBytes > 13 * GiB);
            long cap = denoiser.ResidentBytes - 1;
            MemoryPolicy memory = new() { VramLimit = FormattableString.Invariant($"{cap}") };
            OutOfVramException error = Assert.Throws<OutOfVramException>(() =>
                RecipeMemoryAdmission.DeviceClaimBytes(forecast, VramPolicy.For(VramTier.Auto), memory, streamed: false, cap));
            Assert.True(error.RequestedBytes > cap);
        }
    }

    [Fact]
    public void MovieRollRechecksBothSidecarStampsAndOnlyUploadsTheF32Decoder()
    {
        string root = Path.Combine(_dir, "movie-assets");
        using IDisposable knobs = KnobProfile.Create("movie-roll-sidecars").With(EngineKnobs.ModelsRoot, root)
            .With(EngineKnobs.SideModelAutofetch, false).Push();
        ModelSpec spec = new() { Requested = "movieroll", Modality = Modality.Video, LocalPath = WriteTinyTransformer(DType.BF16, out _) };
        string path = ModelDownloader.TargetPath(SideModels.MovieRollVae);
        string text = ModelDownloader.TargetPath(SideModels.Qwen25Vl7BHunyuan);
        Assert.StartsWith(root, path);
        Assert.StartsWith(root, text);
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        Directory.CreateDirectory(Path.GetDirectoryName(text)!);
        void WriteVae(int elements)
        {
            using Tensor encoder = new(new TensorShape(5), DType.F32);
            using Tensor decoder = new(new TensorShape(elements), DType.F16);
            SafeTensorsWriter.Save(path, new Dictionary<string, Tensor>
            {
                ["encoder.norm_out.gamma"] = encoder,
                ["decoder.norm_out.gamma"] = decoder,
            });
        }
        Assert.Contains("VAE", CheckpointMemoryProfile.For(spec).MissingStagedComponent);
        WriteVae(7);
        Assert.Contains("text encoder", CheckpointMemoryProfile.For(spec).MissingStagedComponent);
        using Tensor embedding = new(new TensorShape(4, 2), DType.BF16);
        using Tensor final = new(new TensorShape(2), DType.F32);
        using Tensor scale = new(new TensorShape(2), DType.F16);
        using Tensor projection = new(new TensorShape(2, 2), DType.F8E4M3);
        Dictionary<string, Tensor> tensors = new()
        {
            ["model.embed_tokens.weight"] = embedding,
            ["model.norm.weight"] = final,
            ["visual.patch_embed.proj.weight"] = projection,
            ["lm_head.weight"] = embedding,
            ["model.layers.0.self_attn.k_proj.bias"] = scale,
        };
        SafeTensorsWriter.Save(text, tensors);
        Assert.Contains("text encoder", CheckpointMemoryProfile.For(spec).MissingStagedComponent);
        LlamaStyleEncoderConfig config = LlamaStyleEncoderConfig.Qwen2_5_VL_7B;
        for (int i = 0; i < config.NumLayers; i++)
        {
            string layer = $"model.layers.{i}.";
            tensors[layer + "input_layernorm.weight"] = scale;
            tensors[layer + "post_attention_layernorm.weight"] = scale;
            foreach (string key in new[] { "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj" })
                tensors[layer + key + ".weight"] = projection;
        }
        SafeTensorsWriter.Save(text, tensors);
        CheckpointMemoryProfile first = CheckpointMemoryProfile.For(spec);
        Assert.Null(first.MissingStagedComponent);
        MemoryPhase Decoder(CheckpointMemoryProfile profile) => profile.Estimate(new(480, 272, 17), static _ => true)
            .Phases.Single(static entry => entry.Component == MemoryComponent.Vae);
        Assert.Equal(28, Decoder(first).WeightBytes);
        long preload = first.Estimate(new(480, 272, 17), static _ => true)
            .Phases.Single(static entry => entry.Component == MemoryComponent.TextEncoder).WeightBytes;
        using (SafeTensorsLoader loader = new())
        using (LlamaStyleEncoder model = new(config))
        {
            loader.Load(text);
            model.LoadWeights(loader.GetAllTensors());
            Assert.Equal(model.EnumerateWeights().Sum(static t => Tensor.ComputeByteSize(t.Shape, t.DType)), preload);
        }
        HostMemoryEstimate host = first.HostEstimate(streamed: false);
        HostMemoryPart vae = host.Parts.Single(static entry => entry.Name == "VAE");
        Assert.Equal(48, vae.OwnedBytes);
        Assert.Equal(34, vae.MappedBytes);
        Assert.Equal(32 + 16 * config.NumLayers, host.Parts.Single(static entry => entry.Name == "text encoder").OwnedBytes);
        Assert.Equal(host.Parts.Sum(static part => part.MappedBytes) - vae.MappedBytes, host.AdditionalMappedBytes(cached: true));
        // Cold admission includes both live F32 copies even on a fully resident GPU path. The source
        // VAE mapping closed before the larger text sidecar opened. Neither copy is charged twice on reuse.
        Assert.Equal(host.AdditionalMappedBytes(cached: true), host.AdditionalMappedBytes(cached: false));
        foreach (bool streamed in new[] { false, true })
        {
            HostMemoryEstimate estimate = first.HostEstimate(streamed);
            long minimum = 48 + 32 + 16 * config.NumLayers;
            Assert.Equal(minimum, estimate.StagedBytes);
            HostMemoryReading machine = new(8 * GiB, 6 * GiB, minimum - 1);
            OutOfHostMemoryException refused = Assert.Throws<OutOfHostMemoryException>(() =>
                MemoryReservation.Acquire(RecipeMemoryAdmission.HostClaims(machine, new(), false, estimate, streamed)));
            Assert.Equal(minimum, refused.RequiredBytes);
            Assert.Contains("commit", refused.Message, StringComparison.OrdinalIgnoreCase);
            Assert.Empty(RecipeMemoryAdmission.HostClaims(machine, new(), true, estimate, streamed));
        }
        WriteVae(9);
        Assert.Equal(36, Decoder(CheckpointMemoryProfile.For(spec)).WeightBytes);
        File.Delete(text);
        Assert.Contains("text encoder", CheckpointMemoryProfile.For(spec).MissingStagedComponent);
        File.Delete(path);
        Assert.Contains("VAE", CheckpointMemoryProfile.For(spec).MissingStagedComponent);
    }

    [Fact]
    public void UnknownCommitDoesNotEraseOwnedBytesBeforeAnotherLoadGetsAReading()
    {
        using (MemoryReservation pending = MemoryReservation.AcquireHost(new HostMemoryReading(8 * GiB, 6 * GiB, null), GiB, default))
        {
            Assert.Equal(GiB, MemoryReservation.Available("commit", 2 * GiB));
            Assert.Throws<OutOfHostMemoryException>(() => pending.Recheck("commit", 0));
            OutOfHostMemoryException refusal = Assert.Throws<OutOfHostMemoryException>(() =>
                MemoryReservation.AcquireHost(new HostMemoryReading(8 * GiB, 6 * GiB, GiB), 1, default));
            Assert.True(refusal.BlockedByReservation);
        }
        Assert.Equal(2 * GiB, MemoryReservation.Available("commit", 2 * GiB));
    }

    public void Dispose()
    {
        _knobs.Dispose();
        Directory.Delete(_dir, recursive: true);
    }

    [Fact]
    public void AnOvbFp32DenoiserIsHeldAsF16CopiesAndStreamingAddsItsWindow()
    {
        CheckpointMemoryProfile profile = CheckpointMemoryProfile.For(OvbSpec(WriteTinyTransformer(DType.F32, out long stored)));

        HostMemoryEstimate resident = profile.HostEstimate(streamed: false);
        HostMemoryEstimate streamed = profile.HostEstimate(streamed: true);

        HostMemoryPart dit = resident.Parts.Single(part => part.Name == "denoiser");
        Assert.True(resident.Declared);
        Assert.Equal(stored / 2, dit.OwnedBytes);
        Assert.Equal(0, dit.MappedBytes);
        Assert.Contains(resident.Parts, part => part.Name == "runtime" && part.OwnedBytes == CheckpointMemoryProfile.HostRuntimeBytes);
        HostMemoryPart staging = streamed.Parts.Single(part => part.Name == "streaming staging");
        Assert.True(staging.OwnedBytes > 0 && staging.OwnedBytes < dit.OwnedBytes);
        Assert.Equal(resident.OwnedBytes + staging.OwnedBytes, streamed.OwnedBytes);
    }

    [Fact]
    public void TheHostTermLeavesTheVramEstimateAlone()
    {
        CheckpointMemoryProfile profile = CheckpointMemoryProfile.For(OvbSpec(WriteTinyTransformer(DType.F32, out long stored)));

        MemoryPhase denoiser = profile.Estimate(new MemoryEstimateRequest(1024, 1024), _ => true).Phases
            .Single(phase => phase.Component == MemoryComponent.Denoiser);

        Assert.Equal(stored / 2, denoiser.WeightBytes);
    }

    [Fact]
    public void Nvfp4GroupsAndEmbeddingTablesAreCountedAsTheLoadersCopyThem()
    {
        CheckpointWeightInventory inventory = CheckpointWeightInventory.FromDescriptors(
        [
            Descriptor("model.embed_tokens.weight", DType.BF16, 1000, 64),
            Descriptor("model.layers.0.mlp.up_proj.weight", DType.U8, 256, 32),
            Descriptor("model.layers.0.mlp.up_proj.weight_scale", DType.F8E4M3, 256, 4),
            Descriptor("model.layers.0.mlp.down_proj.weight", DType.U8, 64, 128),
            Descriptor("model.layers.0.self_attn.q_proj.weight", DType.BF16, 64, 64),
        ], MemoryComponent.TextEncoder);

        // Only the U8 weight with a block-scale companion is an NVFP4 group; the other U8 tensor stays as stored.
        Assert.Equal(256L * 32, inventory.Nvfp4PackedBytes(MemoryComponent.TextEncoder));
        (long owned, long mapped) = inventory.HostBytes(MemoryComponent.TextEncoder, null, DType.F8E4M3, embeddingToF32: true);
        long embeddingF32 = 1000L * 64 * 4;
        long unpackedFp8 = 2L * 256 * 32;
        Assert.Equal(embeddingF32 + unpackedFp8, owned);
        long storedTotal = 1000L * 64 * 2 + 256L * 32 + 256L * 4 + 64L * 128 + 64L * 64 * 2;
        Assert.Equal(storedTotal - 256L * 32, mapped);
    }

    [Fact]
    public void AFamilyThatDeclaresNothingIsCountedWithItsDenoiserMapped()
    {
        CheckpointWeightInventory inventory = CheckpointWeightInventory.FromDescriptors(
            [Descriptor("blocks.0.weight", DType.BF16, 512, 512)]);

        (long owned, long mapped) = inventory.HostBytes(MemoryComponent.Denoiser, null, null, embeddingToF32: false);

        Assert.Equal(0, owned);
        Assert.Equal(512L * 512 * 2, mapped);
    }

    [Fact]
    public void FourFamiliesDeclareTheirHostCopies()
    {
        IArchitectureRecipe flux2 = new Flux2Recipe();
        Assert.Equal(DType.F16, flux2.DescribeHostMemoryFor(null)!.DenoiserCopiedAs!(DType.BF16));
        Assert.Equal(DType.F32, flux2.DescribeHostMemoryFor(null)!.DenoiserCopiedAs!(DType.F32));
        Assert.Equal(DType.F16, ((IVideoRecipe)new HunyuanVideoRecipe()).DescribeHostMemory!.DenoiserCopiedAs!(DType.BF16));
        Assert.Equal(DType.F16, ((IVideoRecipe)new MovieRollRecipe()).DescribeHostMemory!.DenoiserCopiedAs!(DType.F32));
        Assert.Equal(DType.BF16, ((IVideoRecipe)new LongCatVideoRecipe()).DescribeHostMemory!.DenoiserCopiedAs!(DType.F32));
        Assert.Null(((IArchitectureRecipe)new Flux1Recipe()).DescribeHostMemoryFor(null));
    }

    [Fact]
    public void CopiesBeyondTheMachinesRamLessTheReserveAreInfeasible()
    {
        HostMemoryEstimate need = Estimate(owned: 27 * GiB, mapped: 1 * GiB);

        HostMemoryFit fit = HostMemoryJudge.Judge(need, totalBytes: 24 * GiB, availableBytes: 20 * GiB, availableCommitBytes: null, 0);

        Assert.Equal(HostMemoryVerdict.Infeasible, fit.Verdict);
        Assert.Contains("at least 27.0 GB of host RAM", fit.Reason);
        Assert.Contains("24.0 GB", fit.Reason);
    }

    /// <summary>Memory this process holds page-locked (another clip's offloaded frame cache) cannot be paged out, so it comes off the machine's
    /// RAM: copies that fit 24 GB less the reserve are refused once 6 GB is locked.</summary>
    [Fact]
    public void PageLockedMemoryComesOffTheMachinesRam()
    {
        HostMemoryEstimate need = Estimate(owned: 16 * GiB, mapped: 0);
        Assert.Equal(HostMemoryVerdict.Fits, HostMemoryJudge.Judge(need, 24 * GiB, 20 * GiB, null, 0).Verdict);

        HostMemoryFit fit = HostMemoryJudge.Judge(need, 24 * GiB, 20 * GiB, null, 0, pinnedBytes: 6 * GiB);

        Assert.Equal(HostMemoryVerdict.Infeasible, fit.Verdict);
        Assert.Contains("6.0 GB is page-locked by another run", fit.Reason);
    }

    [Fact]
    public void CopiesThatAreNotFirmOnlyWarn()
    {
        // An undeclared family, an unmeasured declaration, the runtime and the staging are allowances: they never refuse.
        HostMemoryFit fit = HostMemoryJudge.Judge(Estimate(owned: 27 * GiB, mapped: 0, firm: false), 24 * GiB, 20 * GiB, null, 0);

        Assert.Equal(HostMemoryVerdict.Tight, fit.Verdict);
    }

    [Fact]
    public void OnlyTheMeasuredDeclarationIsFirmNotTheRuntimeOrTheStaging()
    {
        CheckpointMemoryProfile profile = CheckpointMemoryProfile.For(OvbSpec(WriteTinyTransformer(DType.F32, out long stored)));

        HostMemoryEstimate streamed = profile.HostEstimate(streamed: true);

        Assert.Equal(stored / 2, streamed.FirmBytes);
        Assert.True(streamed.OwnedBytes > streamed.FirmBytes + CheckpointMemoryProfile.HostRuntimeBytes);
        Assert.False(((IVideoRecipe)new HunyuanVideoRecipe()).DescribeHostMemory!.Refuses);
        Assert.False(((IVideoRecipe)new MovieRollRecipe()).DescribeHostMemory!.Refuses);
        Assert.False(((IVideoRecipe)new LongCatVideoRecipe()).DescribeHostMemory!.Refuses);
    }

    [Fact]
    public void TheEngineRefusesBeforeConstructionWhenTheMachineCannotHoldTheCopies()
    {
        using InferenceEngine engine = new("cpu");
        engine.HostMemoryProbe = () => new HostMemoryReading(TotalBytes: 1 * GiB, AvailableBytes: 1 * GiB, AvailableCommitBytes: null);
        engine.HostDeviceProbe = (_, _) => Streaming;
        ModelSpec spec = OvbSpec(WriteTinyTransformer(DType.F32, out _));

        // The tiny checkpoint cannot be constructed; only a check that runs first gives this exception.
        OutOfHostMemoryException refused = Assert.Throws<OutOfHostMemoryException>(() => engine.GetOrConstructRecipe(spec));

        Assert.IsAssignableFrom<HartsyInferenceException>(refused);
        Assert.Contains("of host RAM for the weight copies it holds", refused.Message);
        Assert.Contains("vram.hostRamRefuse=false", refused.Message);
        Assert.Contains("numerics.flux2Qwen8bEncoder=fp8", refused.Message);
        Assert.Equal(1 * GiB, refused.TotalBytes);
        Assert.True(refused.RequiredBytes > 0);
    }

    [Fact]
    public void TheEngineRechecksFreshHostRoomAndRollsBackItsColdReservation()
    {
        using InferenceEngine engine = new("cpu");
        int reads = 0;
        engine.HostMemoryProbe = () => new HostMemoryReading(64 * GiB, ++reads == 1 ? 32 * GiB : 0, 64 * GiB);
        engine.HostDeviceProbe = (_, _) => Streaming;
        ModelSpec spec = OvbSpec(WriteTinyTransformer(DType.F32, out _));
        // The simulated streaming route already has a firm host claim. Do not ask an unprofiled CPU
        // forward pass to enforce an explicit generation limit just to exercise the construction recheck.
        ImageRequest request = new() { Prompt = "" };

        OutOfHostMemoryException error = Assert.Throws<OutOfHostMemoryException>(() => engine.GetOrConstructRecipe(spec, request));

        Assert.Equal(2, reads);
        Assert.Equal(0L, error.AvailableBytes);
        Assert.Empty(engine.LoadedPipelineKeys);
        Assert.Equal(32 * GiB, MemoryReservation.Available("host", 32 * GiB));
        Assert.Equal(64 * GiB, MemoryReservation.Available("commit", 64 * GiB));
    }

    [Fact]
    public async Task CpuRecipePreviewReportsPartialLoadWithoutClaimingAGenerationFit()
    {
        using InferenceEngine engine = new("cpu");
        engine.HostMemoryProbe = () => new HostMemoryReading(64 * GiB, 32 * GiB, 64 * GiB);
        ModelSpec spec = OvbSpec(WriteTinyTransformer(DType.F32, out _));
        MemoryEstimateRequest work = new(512, 512);
        MemoryFit preview = await engine.MemoryEstimation.AssessAsync(spec, work);
        Assert.Equal(MemoryFitVerdict.Unknown, preview.Verdict);
        Assert.Contains("generation peak", preview.Reason);
        Assert.Contains("host RAM available", preview.Reason);
        Assert.NotNull(preview.Host);
        Assert.NotEqual(0, preview.Host.Estimate.OwnedBytes);

        engine.HostMemoryProbe = () => new HostMemoryReading(64 * GiB, null, null);
        MemoryFit missing = await engine.MemoryEstimation.AssessAsync(spec, work);
        Assert.Equal(MemoryFitVerdict.Unknown, missing.Verdict);
        Assert.Contains("Available host RAM is unknown", missing.Reason);
    }

    [Theory]
    [InlineData(false, "limit")]
    [InlineData(false, "reserve")]
    [InlineData(false, "storage")]
    [InlineData(true, "limit")]
    [InlineData(true, "reserve")]
    [InlineData(true, "storage")]
    public async Task CpuLoadAloneCannotAuthorizeAHostBoundGeneration(bool video, string constraint)
    {
        MemoryPolicy memory = constraint switch
        {
            "limit" => new() { RamLimit = "32 GiB" },
            "reserve" => new() { RamReserve = "1 GiB" },
            _ => new() { StorageOffload = "off" },
        };
        using InferenceEngine engine = new("cpu", new EngineOptions { Memory = memory });
        HostMemoryReading machine = new(64 * GiB, 32 * GiB, 64 * GiB);
        engine.HostMemoryProbe = () => machine;
        string path = WriteTinyTransformer(DType.F32, out _);
        ModelSpec spec = video ? new ModelSpec { Requested = "hunyuan-video", Modality = Modality.Video, LocalPath = path } : OvbSpec(path);
        MemoryEstimateRequest work = new(512, 512);
        MemoryFit preview = await engine.MemoryEstimation.AssessAsync(spec, work);
        Assert.Equal(MemoryFitVerdict.Unknown, preview.Verdict);
        Assert.Contains("host memory policy cannot be guaranteed", preview.Reason);
        NotSupportedException refusal = video
            ? Assert.Throws<NotSupportedException>(() => engine.GetOrConstructVideoRecipe(spec))
            : Assert.Throws<NotSupportedException>(() => engine.GetOrConstructRecipe(spec));
        Assert.Equal(preview.Reason, refusal.Message);
        Assert.Empty(engine.LoadedPipelineKeys);

        HostMemoryDevice cpu = HostMemoryDevice.Of(engine.Backend, 0, VramPolicy.For(VramTier.Auto));
        NotSupportedException warm = Assert.Throws<NotSupportedException>(() =>
            RecipeMemoryAdmission.Admit(spec, work, machine, cpu, engine.Backend, memory, engine.Placement,
                cached: true, idleBytes: 0, CancellationToken.None, _ => engine.Backend));
        Assert.Equal(preview.Reason, warm.Message);
    }

    [Fact]
    public async Task ExplicitHostLimitIsCheckedEvenForResidentConstruction()
    {
        using InferenceEngine engine = new("cpu", new EngineOptions { Memory = new MemoryPolicy { RamLimit = "1MiB" } });
        engine.HostMemoryProbe = () => new HostMemoryReading(64 * GiB, 32 * GiB, 64 * GiB);
        engine.HostDeviceProbe = (_, _) => Resident;
        ModelSpec spec = OvbSpec(WriteTinyTransformer(DType.F32, out _));

        MemoryFit preview = await engine.MemoryEstimation.AssessAsync(spec, new MemoryEstimateRequest(512, 512));
        OutOfHostMemoryException error = Assert.Throws<OutOfHostMemoryException>(() => engine.GetOrConstructRecipe(spec));

        Assert.Equal(MemoryFitVerdict.Infeasible, preview.Verdict);
        Assert.Equal(error.Message, preview.Reason);
        Assert.Equal(1L << 20, error.TotalBytes);
        Assert.Empty(engine.LoadedPipelineKeys);
    }

    [Fact]
    public void ARefusedRequestEvictsNoCachedPipeline()
    {
        const string family = "host-memory-cached-probe";
        if (RecipeRegistry.Resolve(family) is null)
            RecipeRegistry.Register(new FakeRecipe(family));
        string checkpoint = Path.Combine(_dir, "cached.safetensors");
        File.WriteAllBytes(checkpoint, []);
        using InferenceEngine engine = new("cpu");
        engine.HostMemoryProbe = () => new HostMemoryReading(TotalBytes: 1 * GiB, AvailableBytes: 1 * GiB, AvailableCommitBytes: null);
        engine.HostDeviceProbe = (_, _) => Streaming;
        IRecipePipeline cached = engine.GetOrConstructRecipe(new ModelSpec { Requested = family, Modality = Modality.Image, LocalPath = checkpoint });
        string[] before = [.. engine.LoadedPipelineKeys];

        Assert.Throws<OutOfHostMemoryException>(() => engine.GetOrConstructRecipe(OvbSpec(WriteTinyTransformer(DType.F32, out _))));

        Assert.Single(before);
        Assert.Equal(before, engine.LoadedPipelineKeys);
        Assert.False(((FakePipeline)cached).Disposed);
    }

    [Fact]
    public void AResidentPlacementIsWarnedNotRefused()
    {
        ModelSpec spec = OvbSpec(WriteTinyTransformer(DType.F32, out _));
        HostMemoryReading small = new(TotalBytes: 4 * GiB, AvailableBytes: 3 * GiB, AvailableCommitBytes: null);

        HostMemoryFit? resident = HostMemoryPreflight.Check(spec, Resident, small, refusalOn: true);
        HostMemoryFit? noStreamingCache = HostMemoryPreflight.Check(spec, Streaming with { CanStream = false }, small, refusalOn: true);

        Assert.Equal(HostMemoryVerdict.Tight, resident!.Verdict);
        Assert.Contains("the placement is resident", resident.Reason);
        Assert.DoesNotContain(resident.Estimate.Parts, part => part.Name == "streaming staging");
        Assert.Equal(HostMemoryVerdict.Tight, noStreamingCache!.Verdict);
    }

    [Fact]
    public void APolicyThatForcesStreamingIsJudgedAsStreamed()
    {
        ModelSpec spec = OvbSpec(WriteTinyTransformer(DType.F32, out _));
        HostMemoryDevice forced = Resident with { Policy = VramPolicy.For(VramTier.Aggressive) };

        Assert.Throws<OutOfHostMemoryException>(() =>
            HostMemoryPreflight.Check(spec, forced, new HostMemoryReading(4 * GiB, 3 * GiB, null), refusalOn: true));
    }

    [Fact]
    public void TheSettingTurnsTheRefusalIntoAWarning()
    {
        ModelSpec spec = OvbSpec(WriteTinyTransformer(DType.F32, out _));
        HostMemoryReading small = new(TotalBytes: 4 * GiB, AvailableBytes: 3 * GiB, AvailableCommitBytes: null);

        HostMemoryFit? warned = HostMemoryPreflight.Check(spec, Streaming, small, refusalOn: false);

        Assert.Equal(HostMemoryVerdict.Tight, warned!.Verdict);
        Assert.Contains("vram.hostRamRefuse is off", warned.Reason);
        using InferenceEngine engine = new("cpu");
        engine.HostMemoryProbe = () => small;
        engine.HostDeviceProbe = (_, _) => Streaming;
        using (KnobProfile.Create("host-memory-off").With(EngineKnobs.HostRamRefuse, false).Push())
        {
            // The check now only warns, so the tiny checkpoint reaches construction and fails there instead.
            Exception? failed = Record.Exception(() => engine.GetOrConstructRecipe(spec));
            Assert.NotNull(failed);
            Assert.IsNotType<OutOfHostMemoryException>(failed);
        }
    }

    [Fact]
    public void OnlyOpenVisionBananaRefusesOtherFlux2BuildsWarn()
    {
        IArchitectureRecipe flux2 = new Flux2Recipe();
        foreach (ModelVariant variant in Flux2Variants.Catalog.Variants)
        {
            ResolvedModelVariant resolved = new("flux2", variant, ModelVariantSource.Structure, "test");
            Assert.Equal(Flux2Variants.IsOpenVisionBanana(resolved), flux2.DescribeHostMemoryFor(resolved)!.Refuses);
        }
        ModelSpec klein = new() { Requested = "flux2:klein-4b", Modality = Modality.Image, LocalPath = WriteTinyTransformer(DType.BF16, out _) };

        HostMemoryFit? warned = HostMemoryPreflight.Check(klein, Streaming, new HostMemoryReading(2 * GiB, 1 * GiB, null), refusalOn: true);

        Assert.Equal(HostMemoryVerdict.Tight, warned!.Verdict);
        Assert.Equal(0, warned.Estimate.FirmBytes);
    }

    [Fact]
    public void ANativeNvfp4DeviceKeepsTheEncoderGroupsPacked()
    {
        CheckpointWeightInventory inventory = CheckpointWeightInventory.FromDescriptors(
        [
            Descriptor("model.layers.0.mlp.up_proj.weight", DType.U8, 256, 32),
            Descriptor("model.layers.0.mlp.up_proj.weight_scale", DType.F8E4M3, 256, 4),
        ], MemoryComponent.TextEncoder);

        (long unpacked, _) = inventory.HostBytes(MemoryComponent.TextEncoder, null, DType.F8E4M3, embeddingToF32: false);
        (long packed, long mapped) = inventory.HostBytes(MemoryComponent.TextEncoder, null, null, embeddingToF32: false);

        Assert.Equal(2L * 256 * 32, unpacked);
        Assert.Equal(0, packed);
        Assert.Equal(256L * 32 + 256L * 4, mapped);
    }

    [Fact]
    public void ATotalOfZeroOrATinyTotalIsUnknown()
    {
        HostMemoryEstimate need = Estimate(owned: 27 * GiB, mapped: 0);

        Assert.Equal(HostMemoryVerdict.Unknown, HostMemoryJudge.Judge(need, totalBytes: 0, availableBytes: 0, null, 0).Verdict);
        Assert.Equal(HostMemoryVerdict.Unknown, HostMemoryJudge.Judge(need, totalBytes: 64L << 20, availableBytes: 0, null, 0).Verdict);
        Assert.Equal(HostMemoryVerdict.Infeasible, HostMemoryJudge.Judge(need, totalBytes: 16 * GiB, availableBytes: 8 * GiB, null, 0).Verdict);
    }

    [Fact]
    public void AnIndexFilePathIsCheckedAsItsShardFolder()
    {
        ModelSpec index = OvbSpec(Path.Combine(_dir, "diffusion_pytorch_model.safetensors.index.json"));
        ModelSpec shard = OvbSpec(Path.Combine(_dir, "diffusion_pytorch_model-00001-of-00002.safetensors"));

        Assert.Equal(_dir, HostMemoryPreflight.ShardSetSpec(index).LocalPath);
        Assert.Same(shard, HostMemoryPreflight.ShardSetSpec(shard));
    }

    [Fact]
    public void CopiesThatFitTheMachineButNotWhatIsFreeAreTight()
    {
        HostMemoryEstimate need = Estimate(owned: 27 * GiB, mapped: 1 * GiB);

        HostMemoryFit fit = HostMemoryJudge.Judge(need, totalBytes: 48 * GiB, availableBytes: 20 * GiB, availableCommitBytes: null, 0);

        Assert.Equal(HostMemoryVerdict.Tight, fit.Verdict);
        Assert.Contains("20.0 GB is free now", fit.Reason);
    }

    [Fact]
    public void ACommitShortfallIsTightNeverInfeasible()
    {
        HostMemoryEstimate need = Estimate(owned: 27 * GiB, mapped: 0);

        HostMemoryFit fit = HostMemoryJudge.Judge(need, totalBytes: 48 * GiB, availableBytes: 40 * GiB, availableCommitBytes: 21 * GiB, 10 * GiB);

        Assert.Equal(HostMemoryVerdict.Tight, fit.Verdict);
        Assert.Contains("37.0 GB", fit.Reason);
    }

    [Fact]
    public void RoomToSpareFits()
    {
        HostMemoryFit fit = HostMemoryJudge.Judge(Estimate(owned: 10 * GiB, mapped: 2 * GiB), 48 * GiB, 30 * GiB, 40 * GiB, 8 * GiB);

        Assert.Equal(HostMemoryVerdict.Fits, fit.Verdict);
    }

    [Fact]
    public void UnknownHostMemoryIsNeverRefused()
    {
        HostMemoryFit fit = HostMemoryJudge.Judge(Estimate(owned: 500 * GiB, mapped: 0), totalBytes: null, availableBytes: 1, 1, 0);

        Assert.Equal(HostMemoryVerdict.Unknown, fit.Verdict);
    }

    [Fact]
    public void ThePreflightRefusesBeforeAnyWeightLoadsAndNamesTheRequirement()
    {
        ModelSpec spec = OvbSpec(WriteTinyTransformer(DType.F32, out _));

        OutOfHostMemoryException refused = Assert.Throws<OutOfHostMemoryException>(() =>
            HostMemoryPreflight.Check(spec, Streaming, new HostMemoryReading(TotalBytes: 4 * GiB, AvailableBytes: 3 * GiB, null), refusalOn: true));

        Assert.Contains("of host RAM for the weight copies it holds", refused.Message);
        Assert.Contains("runtime", refused.Message);
    }

    [Fact]
    public void ThePreflightWarnsWhenTightAndClaimsNothingWhenUnknown()
    {
        ModelSpec spec = OvbSpec(WriteTinyTransformer(DType.F32, out _));

        HostMemoryFit? tight = HostMemoryPreflight.Check(spec, Streaming, new HostMemoryReading(64 * GiB, 1 * GiB, null), refusalOn: true);
        HostMemoryFit? unknown = HostMemoryPreflight.Check(spec, Streaming, new HostMemoryReading(null, null, null), refusalOn: true);

        Assert.Equal(HostMemoryVerdict.Tight, tight!.Verdict);
        Assert.Equal(HostMemoryVerdict.Unknown, unknown!.Verdict);
    }

    [Fact]
    public void ThePreflightSkipsAModelWhoseHeadersCannotBeRead()
    {
        ModelSpec missing = OvbSpec(Path.Combine(_dir, "absent.safetensors"));

        Assert.Null(HostMemoryPreflight.Check(missing, Streaming, new HostMemoryReading(1, 1, null), refusalOn: true));
    }

    [Fact]
    public void AnInfeasibleHostMakesTheWholeFitInfeasible()
    {
        MemoryFit device = new() { Verdict = MemoryFitVerdict.Resident, EffectiveTier = VramTier.Auto, Reason = "Fits resident." };
        HostMemoryFit infeasible = HostMemoryJudge.Judge(Estimate(owned: 40 * GiB, mapped: 0), 16 * GiB, 8 * GiB, null, 0);
        HostMemoryFit fits = HostMemoryJudge.Judge(Estimate(owned: 4 * GiB, mapped: 0), 64 * GiB, 32 * GiB, null, 0);

        MemoryFit refused = MemoryEstimationService.WithHost(device, infeasible);
        MemoryFit kept = MemoryEstimationService.WithHost(device, fits);

        Assert.Equal(MemoryFitVerdict.Infeasible, refused.Verdict);
        Assert.Equal(infeasible.Reason, refused.Reason);
        Assert.Equal(MemoryFitVerdict.Resident, kept.Verdict);
        Assert.Same(fits, kept.Host);
    }

    /// <summary>A device too small to hold the tiny model resident, so its placement streams.</summary>
    private static HostMemoryDevice Streaming =>
        new(CanStream: true, UsableBytes: 1L << 20, _ => true, VramPolicy.For(VramTier.Auto), NativeNvfp4: false);

    /// <summary>A device that holds the tiny model resident.</summary>
    private static HostMemoryDevice Resident => Streaming with { UsableBytes = 1024 * GiB };

    private static HostMemoryEstimate Estimate(long owned, long mapped, bool firm = true) => new()
    {
        OwnedBytes = owned,
        MappedBytes = mapped,
        Declared = true,
        Parts = [new HostMemoryPart("denoiser", owned, mapped, firm)],
    };

    [Fact]
    public async Task SdxlChargesOwnedF32CopiesAndPinnedUnetDuringDecode()
    {
        string path = Path.Combine(_dir, "sdxl-mixed.safetensors");
        using Tensor unet = new(new TensorShape(8, 8), DType.F16);
        using Tensor clipL = new(new TensorShape(4, 8), DType.BF16);
        using Tensor clipG = new(new TensorShape(8), DType.F32);
        using Tensor vae = new(new TensorShape(2, 1, 3, 3), DType.F16);
        SafeTensorsWriter.Save(path, new Dictionary<string, Tensor>
        {
            ["model.diffusion_model.input_blocks.0.0.weight"] = unet,
            ["conditioner.embedders.0.transformer.text_model.embeddings.token_embedding.weight"] = clipL,
            ["conditioner.embedders.1.model.text_projection"] = clipG,
            ["first_stage_model.decoder.conv_in.weight"] = vae,
        });
        ModelSpec spec = new() { Modality = Modality.Image, Requested = "sdxl", LocalPath = path };
        CheckpointMemoryProfile profile = CheckpointMemoryProfile.For(spec);
        HostMemoryEstimate host = profile.HostEstimate(streamed: false);
        Assert.Equal((64 + 32 + 8 + 18) * 4, host.StagedBytes);
        Assert.Equal(host.StagedBytes + CheckpointMemoryProfile.HostRuntimeBytes, host.OwnedBytes);
        Assert.Equal((64 + 32 + 18) * 2 + 8 * 4, host.MappedBytes);
        VramPolicy policy = VramPolicy.For(VramTier.Auto) with { KeepResident = LeverState.Off };
        MemoryEstimate ordinary = profile.Estimate(new(512, 512), static _ => false, policy);
        Assert.Equal(256, ordinary.Phases.Single(phase => phase.Component == MemoryComponent.Denoiser).WeightBytes);
        Assert.Equal(160, ordinary.Phases.Single(phase => phase.Component == MemoryComponent.TextEncoder).WeightBytes);
        MemoryPhase decode = ordinary.Phases.Single(phase => phase.Component == MemoryComponent.Vae);
        Assert.Equal(72, decode.WeightBytes);
        Assert.True(decode.ActivationBytes >= 2 * GiB);
        Assert.Equal(decode.ResidentBytes, ordinary.PeakResidentBytes);
        VramPolicy keep = policy with { KeepResident = LeverState.On };
        MemoryEstimate retained = profile.Estimate(new(512, 512), static _ => false, keep);
        Assert.Equal(decode.ResidentBytes + 256, retained.PeakResidentBytes);
        Assert.Equal(decode.ResidentBytes, retained.PeakBytes(true, static role => role == MemoryComponent.Vae));
        Assert.Equal(MemoryFitVerdict.Infeasible, MemoryFitJudge.Judge(retained, keep, false,
            ordinary.PeakResidentBytes, ordinary.PeakResidentBytes, static _ => true).Verdict);

        using InferenceEngine engine = new("cpu");
        engine.HostMemoryProbe = () => new HostMemoryReading(16 * GiB, 8 * GiB, 12 * GiB);
        MemoryFit fit = await engine.MemoryEstimation.AssessAsync(spec, new(512, 512));
        Assert.Equal(MemoryFitVerdict.Resident, fit.Verdict);
        Assert.Equal(decode.ActivationBytes + host.StagedBytes, fit.Host!.Estimate.OwnedBytes);
        engine.HostMemoryProbe = () => new HostMemoryReading(16 * GiB, 8 * GiB, 1);
        MemoryFit refused = await engine.MemoryEstimation.AssessAsync(spec, new(512, 512));
        Assert.Equal(MemoryFitVerdict.Infeasible, refused.Verdict);
        Assert.Contains("commit", refused.Reason);
        Assert.Throws<OutOfHostMemoryException>(() =>
            engine.GetOrConstructRecipe(spec, new ImageRequest { Prompt = "test", Width = 512, Height = 512 }));
        Assert.Equal(1L, MemoryReservation.Available("commit", 1));
    }

    private static ModelSpec OvbSpec(string path) =>
        new() { Requested = "flux2:open-vision-banana-4b", Modality = Modality.Image, LocalPath = path };

    private static SafeTensorDescriptor Descriptor(string name, DType dtype, long rows, long cols) => new()
    {
        Name = name,
        DType = dtype,
        Shape = new TensorShape(rows, cols),
        DataOffset = 0,
        ByteLength = dtype.ComputeByteCount(rows * cols),
    };

    private sealed class FakePipeline : IRecipePipeline
    {
        public bool Disposed { get; private set; }

        public ImageResult Generate(ImageRequest request, ImageEffectiveSettings settings, IProgress<StepPreview>? progress,
            CancellationToken cancel) => throw new NotSupportedException();

        public void Dispose() => Disposed = true;
    }

    private sealed class FakeRecipe(string name) : IArchitectureRecipe
    {
        public string Name => name;

        public ImageDefaults Defaults { get; } = new() { Steps = 1, CfgScale = 1f, Width = 64, Height = 64 };

        public bool Matches(string familyId) => familyId == name;

        public IRecipePipeline Construct(RecipeContext context) => new FakePipeline();
    }

    /// <summary>A file with FLUX.2's diffusers block names in <paramref name="dtype"/>: two double blocks, six single blocks, one shared tensor.</summary>
    private string WriteTinyTransformer(DType dtype, out long storedBytes)
    {
        string path = Path.Combine(_dir, $"transformer-{dtype.Name}.safetensors");
        string[] names =
        [
            "x_embedder.weight",
            "transformer_blocks.0.attn.to_q.weight", "transformer_blocks.1.attn.to_q.weight",
            .. Enumerable.Range(0, 6).Select(block => $"single_transformer_blocks.{block}.attn.to_out.weight"),
        ];
        Dictionary<string, Tensor> tensors = [];
        try
        {
            foreach (string name in names)
                tensors[name] = new Tensor(new TensorShape(8, 8), dtype);
            SafeTensorsWriter.Save(path, tensors);
            storedBytes = names.Length * dtype.ComputeByteCount(64);
        }
        finally
        {
            foreach (Tensor tensor in tensors.Values) tensor.Dispose();
        }
        return path;
    }
}
