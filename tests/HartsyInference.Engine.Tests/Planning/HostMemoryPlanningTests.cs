using HartsyInference.Core.Configuration;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Recipes.Image;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.Engine.Services;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;

namespace HartsyInference.Engine.Tests.HostMemory;

/// <summary>The host-memory term: what a run holds on the host, how it is judged against a machine given as plain numbers, and that
/// the check refuses before any weight loads, warns when tight, and claims nothing when the machine's memory is unknown.</summary>
public sealed class HostMemoryPlanningTests : IDisposable
{
    private const long GiB = 1L << 30;
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "host-memory-" + Guid.NewGuid().ToString("N"));
    // Side-model lookups must not reach the network; with the encoder absent the estimate holds the DiT, the runtime and the staging.
    private readonly IDisposable _knobs = KnobProfile.Create("host-memory").With(EngineKnobs.SideModelAutofetch, false)
        .With(EngineKnobs.ModelsRoot, Path.Combine(Path.GetTempPath(), "host-memory-no-models")).Push();

    public HostMemoryPlanningTests() => Directory.CreateDirectory(_dir);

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
        ModelSpec spec = OvbSpec(WriteTinyTransformer(DType.F32, out _));

        // The tiny checkpoint cannot be constructed; only a check that runs first gives this message.
        HartsyInferenceException refused = Assert.Throws<HartsyInferenceException>(() => engine.GetOrConstructRecipe(spec));

        Assert.Contains("of host RAM for the weight copies it holds", refused.Message);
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

        HartsyInferenceException refused = Assert.Throws<HartsyInferenceException>(() =>
            HostMemoryPreflight.Check(spec, backendStreams: true, deviceBytes: 0, _ => true, totalBytes: 4 * GiB, availableBytes: 3 * GiB, null));

        Assert.Contains("of host RAM for the weight copies it holds", refused.Message);
        Assert.Contains("runtime", refused.Message);
    }

    [Fact]
    public void ThePreflightWarnsWhenTightAndClaimsNothingWhenUnknown()
    {
        ModelSpec spec = OvbSpec(WriteTinyTransformer(DType.F32, out _));

        HostMemoryFit? tight = HostMemoryPreflight.Check(spec, true, 0, _ => true, totalBytes: 64 * GiB, availableBytes: 1 * GiB, null);
        HostMemoryFit? unknown = HostMemoryPreflight.Check(spec, true, 0, _ => true, totalBytes: null, availableBytes: null, null);

        Assert.Equal(HostMemoryVerdict.Tight, tight!.Verdict);
        Assert.Equal(HostMemoryVerdict.Unknown, unknown!.Verdict);
    }

    [Fact]
    public void ThePreflightSkipsAModelWhoseHeadersCannotBeRead()
    {
        ModelSpec missing = OvbSpec(Path.Combine(_dir, "absent.safetensors"));

        Assert.Null(HostMemoryPreflight.Check(missing, true, 0, _ => true, totalBytes: 1, availableBytes: 1, null));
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

    private static HostMemoryEstimate Estimate(long owned, long mapped, bool firm = true) => new()
    {
        OwnedBytes = owned,
        MappedBytes = mapped,
        Declared = true,
        Parts = [new HostMemoryPart("denoiser", owned, mapped, firm)],
    };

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
