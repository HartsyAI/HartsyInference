using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.Engine.Registry;
using HartsyInference.Engine.Tests.PlacementChecks;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Tests;

namespace HartsyInference.Engine.Tests.MemoryAdmission;

[Collection(GlobalLogSink.Name)]
public sealed class PixVidMemoryTests : IDisposable
{
    private const string Id = "pixvid-t2v-1p3b-480p";
    private const long Mapped = 6_735_906_897;
    private const long ThroughPrompt = 5_812_207_616;
    private const long CpuCast = 160L << 20;
    private readonly string _root = Directory.CreateTempSubdirectory("pixvid-memory-").FullName;
    private readonly IDisposable _knobs;
    private readonly ModelSpec _spec;
    private readonly MemoryEstimateRequest _work = new(128, 96, 3);

    public PixVidMemoryTests()
    {
        _knobs = KnobProfile.Create("pixvid-memory").With(EngineKnobs.ModelsRoot, _root)
            .With(EngineKnobs.SideModelAutofetch, false).Push();
        string path = Path.Combine(_root, "model-00001-of-00002.safetensors");
        using Tensor weight = new(new TensorShape(4, 4), DType.F32);
        SafeTensorsWriter.Save(path, new Dictionary<string, Tensor> { ["blocks.0.weight"] = weight });
        SafeTensorsWriter.Save(Path.Combine(_root, "model-00002-of-00002.safetensors"),
            new Dictionary<string, Tensor> { ["blocks.1.weight"] = weight });
        _spec = new ModelSpec { Modality = Modality.Video, Requested = Id, Catalog = ModelCatalog.Find(Id), LocalPath = path };
    }

    public void Dispose()
    {
        _knobs.Dispose();
        Directory.Delete(_root, recursive: true);
    }

    [RealWeightsFact("HARTSY_PIXVID_WEIGHTS")]
    [Trait("Category", "Integration")]
    public async Task InstalledPixVidWithScaledUmT5ChecksThePromptBeforeOpeningTheDiT()
    {
        string root = Environment.GetEnvironmentVariable("HARTSYINFERENCE_MODELS_DIR")
            ?? throw new InvalidOperationException("Set HARTSYINFERENCE_MODELS_DIR to the parent of text_encoders.");
        using IDisposable scope = KnobProfile.Create("pixvid-local").With(EngineKnobs.ModelsRoot, root)
            .With(EngineKnobs.SideModelAutofetch, false).Push();
        ModelSpec spec = _spec with { LocalPath = Environment.GetEnvironmentVariable("HARTSY_PIXVID_WEIGHTS")! };
        Assert.True(File.Exists(spec.LocalPath));
        Assert.True(File.Exists(ModelDownloader.TargetPath(SideModels.Umt5Xxl)));
        MemoryEstimateRequest work = new(512, 512, 21);
        CheckpointMemoryProfile profile = CheckpointMemoryProfile.For(HostMemoryPreflight.ShardSetSpec(spec));
        Assert.True(profile.UsesPixVidEncoder);
        Assert.Null(profile.MissingStagedComponent);
        MemoryEstimate device = profile.Estimate(work, static _ => true);
        Assert.Equal(9_905_848_320, device.PeakResidentBytes);
        Assert.Equal(8_832_106_496, device.Phases[0].WeightBytes);

        using InferenceEngine engine = new("cpu");
        const long privateBytes = ThroughPrompt + CpuCast;
        HostMemoryReading shortByOne = new(32L << 30, 16L << 30, privateBytes - 1);
        engine.HostMemoryProbe = () => shortByOne;
        MemoryFit fit = await engine.MemoryEstimation.AssessAsync(spec, work);
        Assert.Equal(MemoryFitVerdict.Infeasible, fit.Verdict);
        Assert.Equal(privateBytes, fit.Host!.Load!.RequiredBytes);
        Assert.True(fit.Host.Estimate.MappedBytes >= Mapped + 2_950_000_000L);
        Assert.Contains("commit", fit.Reason, StringComparison.OrdinalIgnoreCase);
        Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
    }

    private CheckpointMemoryProfile Resolved()
    {
        T5TextEncoderConfig config = T5TextEncoderConfig.Umt5Xxl;
        FastFramesEncoder encoder = Assert.IsType<FastFramesEncoder>(
            FastFramesEncoder.FromDescriptors(FastFramesEncoderTests.Layout(config), Mapped, config));
        return CheckpointMemoryProfile.For(_spec).WithPixVidEncoder(encoder);
    }

    [Fact]
    public void EncoderIsASeparatePreloadPhaseAndBothDenoiserShardsRunWithoutAVae()
    {
        CheckpointMemoryProfile profile = Resolved();
        MemoryEstimate estimate = profile.Estimate(_work, static _ => true);
        Assert.Equal(MemoryEstimateAccuracy.HeaderOnly, estimate.Accuracy);
        Assert.Null(profile.MissingStagedComponent);
        Assert.Equal(2, estimate.Phases.Count);
        MemoryPhase text = estimate.Phases[0];
        Assert.Equal(MemoryComponent.TextEncoder, text.Component);
        Assert.Equal(8_832_106_496L, text.WeightBytes);
        Assert.Equal(PixVidRecipePipeline.EncoderActivationBytes, text.ActivationBytes);
        Assert.False(text.Streamable);
        Assert.Equal(text.ResidentBytes, estimate.PeakResidentBytes);
        Assert.Equal(MemoryComponent.Denoiser, estimate.Phases[1].Component);
        Assert.Equal(128, estimate.Phases[1].WeightBytes);
        RecipeDevicePlan split = RecipeDevicePlan.Create(estimate, new PlacementConfig { TextEncoderDevice = "cuda:1" },
            profile.Capabilities, "cuda:0");
        Assert.Equal(text.ResidentBytes, split.Secondary["cuda:1"].PeakResidentBytes);
        Assert.Equal(estimate.Phases[1].ResidentBytes, split.Primary.PeakResidentBytes);
    }

    [Theory]
    [InlineData(true, null, ThroughPrompt + CpuCast)]
    [InlineData(false, null, ThroughPrompt)]
    [InlineData(false, "cpu", ThroughPrompt + CpuCast)]
    [InlineData(true, "cuda:1", ThroughPrompt)]
    public void BothPromptRowsShareBiasStorageAndOnlyCpuTextWidensAProjection(bool cpu, string? textDevice, long required)
    {
        HostMemoryDevice target = new(false, 0, static _ => true, VramPolicy.For(VramTier.Auto), false)
        {
            IsCpu = cpu, Placement = new PlacementConfig { TextEncoderDevice = textDevice },
        };
        HostMemoryReading machine = new(16L << 30, required, required);
        HostMemoryEstimate estimate = HostMemoryPreflight.Assess(Resolved(), target, machine, true, _work).Estimate;
        Assert.Equal(1_610_612_736, estimate.FirstPromptBytes);
        Assert.Equal(Mapped + 128, estimate.MappedBytes);
        Assert.Equal(required, estimate.StagedBytes);
        Assert.Equal(required, estimate.FirmBytes);
        Assert.Equal(required + (cpu ? 0 : CheckpointMemoryProfile.HostRuntimeBytes), estimate.OwnedBytes);
        MemoryFit shortCommit = RecipeMemoryAdmission.PreviewHostLoad(machine with { AvailableCommitBytes = required - 1 },
            new(), VramTier.Auto, estimate, "Unknown peak.");
        Assert.Equal(MemoryFitVerdict.Infeasible, shortCommit.Verdict);
        Assert.Equal(required, shortCommit.Host!.Load!.RequiredBytes);
        Assert.Empty(RecipeMemoryAdmission.HostClaims(machine, new(), cached: true, estimate, streamed: false));
        using MemoryReservation lease = MemoryReservation.Acquire(
            RecipeMemoryAdmission.HostClaims(machine, new(), cached: false, estimate, streamed: false));
        Assert.Equal((required, required), MemoryReservation.PendingHost());
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task MissingOrUnrecognizedEncoderCannotGiveAFalseFit(bool unrecognized)
    {
        string sidecar = ModelDownloader.TargetPath(SideModels.Umt5Xxl);
        Assert.StartsWith(_root + Path.DirectorySeparatorChar, sidecar);
        if (unrecognized)
        {
            Directory.CreateDirectory(Path.GetDirectoryName(sidecar)!);
            using Tensor marker = new(new TensorShape(1), DType.F32);
            SafeTensorsWriter.Save(sidecar, new Dictionary<string, Tensor> { ["not_umt5"] = marker });
        }
        using InferenceEngine engine = new("cpu");
        HostMemoryReading machine = new(32L << 30, 16L << 30, 16L << 30);
        engine.HostMemoryProbe = () => machine;
        MemoryPolicy limit = new() { RamLimit = "16GiB" };
        MemoryFit fit = await engine.MemoryEstimation.AssessAsync(_spec, _work with { Memory = limit });
        Assert.Equal(MemoryFitVerdict.Unknown, fit.Verdict);
        Assert.Contains("umT5", fit.Reason);
        await Assert.ThrowsAsync<NotSupportedException>(() => engine.MemoryEstimation.EstimateAsync(_spec, _work));
        HostMemoryDevice cpu = HostMemoryDevice.Of(engine.Backend, 0, VramPolicy.For(VramTier.Auto));
        NotSupportedException refusal = Assert.Throws<NotSupportedException>(() =>
            RecipeMemoryAdmission.Admit(_spec, _work, machine, cpu, engine.Backend, limit, PlacementConfig.Single,
                cached: false, idleBytes: 0, CancellationToken.None, _ => engine.Backend));
        Assert.Equal(fit.Reason, refusal.Message);
        Assert.Equal(unrecognized, File.Exists(sidecar));
    }
}
