using System.Reflection;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Placement;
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

        using IBackend gpu = DispatchProxy.Create<IBackend, EncoderBackend>();
        EncoderBackend probe = (EncoderBackend)gpu;
        HostMemoryReading roomy = new(64L << 30, 48L << 30, 48L << 30);
        foreach (bool secondary in new[] { false, true })
        {
            PlacementConfig placement = new() { TextEncoderDevice = secondary ? gpu.DeviceKey : null };
            HostMemoryDevice target = new(true, 14L << 30, static _ => true, VramPolicy.For(VramTier.Auto), false) { IsCpu = secondary };
            MemoryReservation? Admit() => RecipeMemoryAdmission.Admit(spec, work, roomy, target, secondary ? engine.Backend : gpu,
                new(), placement, false, 0, CancellationToken.None, _ => gpu);
            probe.Free = device.PeakResidentBytes + (secondary ? PlacementPlanner.PerDeviceReserveBytes : 0) - 1;
            Assert.Throws<OutOfVramException>(() => Admit());
            probe.Free++;
            using (Admit()) Assert.Equal(0, MemoryReservation.Available(gpu.DeviceKey, device.PeakResidentBytes));
            Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
        }
    }

    private CheckpointMemoryProfile Resolved()
    {
        T5TextEncoderConfig config = T5TextEncoderConfig.Umt5Xxl;
        FastFramesEncoder encoder = Assert.IsType<FastFramesEncoder>(
            FastFramesEncoder.FromDescriptors(FastFramesEncoderTests.Layout(config), Mapped, config));
        return CheckpointMemoryProfile.For(_spec).WithPixVidEncoder(encoder);
    }

    public class EncoderBackend : DispatchProxy
    {
        internal long? Free { get; set; }
        internal Tensor? Resident { get; set; }

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args) => targetMethod?.Name switch
        {
            "get_Device" => DeviceKind.Cuda(61065),
            "get_DeviceKey" => "cuda:61065",
            nameof(IBackend.GetVramInfo) => (Free ?? 0L, Free.HasValue ? 16L << 30 : 0L),
            nameof(IBackend.IsWeightResident) => ReferenceEquals(Resident, args![0]),
            nameof(IBackend.TrimMemoryPool) or nameof(IDisposable.Dispose) => null,
            _ => throw new NotSupportedException(targetMethod?.Name),
        };
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AutoChecksOnlyTheEncoderGpuInBothPreviewAndColdAdmission(bool secondary)
    {
        const long required = 9_905_848_320;
        using IBackend backend = DispatchProxy.Create<IBackend, EncoderBackend>();
        string key = secondary ? "cuda:61066" : backend.DeviceKey;
        PlacementConfig placement = new() { TextEncoderDevice = secondary ? key : null };
        CheckpointMemoryProfile profile = Resolved();
        VramPolicy policy = VramPolicy.For(VramTier.Auto);
        RecipeDevicePlan plan = RecipeDevicePlan.Create(profile.Estimate(_work, static _ => true), placement,
            profile.Capabilities, backend.DeviceKey);
        HostMemoryReading machine = new(64L << 30, 48L << 30, 48L << 30);
        MemoryReservation? Check(long? free, bool preview)
        {
            long? primary = secondary ? 4L << 30 : free;
            HostMemoryDevice device = new(true, primary ?? 0, static _ => true, policy, false)
            {
                Placement = placement, Primary = backend.DeviceKey,
            };
            HostMemoryFit host = HostMemoryPreflight.Assess(profile, device, machine, true, _work);
            IEnumerable<MemoryClaim> other = plan.SecondaryClaims(policy, selector => (selector, free), false);
            if (preview)
            {
                RecipeMemoryAdmission.Preview(machine, device, backend, new(), host, plan.Primary, true, primary, other, profile.UsesPixVidEncoder);
                return null;
            }
            return MemoryReservation.Acquire(RecipeMemoryAdmission.Claims(machine, device, backend, new(), false, host,
                plan.Primary, true, primary, profile.UsesPixVidEncoder, other));
        }

        foreach (long free in new[] { 0L, required - 1 })
        {
            string reason = Assert.Throws<OutOfVramException>(() => Check(free, true)).Message;
            Assert.Contains(key, reason);
            Assert.Equal(reason, Assert.Throws<OutOfVramException>(() => Check(free, false)).Message);
        }
        Assert.Throws<NotSupportedException>(() => Check(null, true));
        // Uncapped Auto records an unverified pending claim even without a free reading.
        using (Check(null, false)) Assert.Equal(0, MemoryReservation.Available(key, required));
        Check(required, true);
        using (Check(required, false))
        {
            Assert.Equal(0, MemoryReservation.Available(key, required));
            if (secondary) Assert.Equal(required, MemoryReservation.Available(backend.DeviceKey, required));
            Assert.Throws<OutOfVramException>(() => Check(required, false));
        }
        Assert.Equal(required, MemoryReservation.Available(key, required));
        Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
    }

    [Fact]
    public void EveryPromptRechecksAfterMakeRoomAndChargesOnlyMissingWeights()
    {
        using IBackend gpu = DispatchProxy.Create<IBackend, EncoderBackend>();
        EncoderBackend probe = (EncoderBackend)gpu;
        using Tensor cached = new(new TensorShape(16), DType.F32);
        using Tensor upload = new(new TensorShape(4), DType.F32);
        probe.Resident = cached;
        const long phase = PixVidRecipePipeline.EncoderActivationBytes + 16;
        MemoryReservation? Reserve(Action<long>? makeRoom = null, MemoryPolicy? policy = null) =>
            PixVidRecipePipeline.ReservePreload(gpu, [cached, upload], makeRoom ?? (_ => { }), policy, CancellationToken.None);
        probe.Free = 0;
        Assert.Throws<OutOfVramException>(() => Reserve());
        using (Reserve(bytes => probe.Free = bytes))
        {
            Assert.Equal(phase, probe.Free);
            Assert.Equal(0, MemoryReservation.Available(gpu.DeviceKey, phase));
        }
        Assert.Equal(phase, MemoryReservation.Available(gpu.DeviceKey, phase));
        probe.Free = phase - 1;
        Assert.Throws<OutOfVramException>(() => Reserve());
        probe.Free = phase + PlacementPlanner.PerDeviceReserveBytes - 1;
        Assert.Throws<OutOfVramException>(() => PixVidRecipePipeline.ReservePreload(gpu, [cached, upload], null, null, CancellationToken.None));
        probe.Free = null;
        using (Reserve()) Assert.Equal(0, MemoryReservation.Available(gpu.DeviceKey, phase));
        MemoryPolicy capped = new() { VramReserve = "1" };
        Assert.Throws<NotSupportedException>(() => Reserve(policy: capped));
        using MemoryReservation gate = MemoryReservation.Acquire([
            new MemoryClaim(gpu.DeviceKey, PixVidRecipePipeline.EncoderActivationBytes, phase)]);
        probe.Free = phase;
        Assert.Throws<OutOfVramException>(() => Reserve(policy: capped));
        probe.Free = phase + 1;
        using (Reserve(policy: capped)) Assert.Equal(0, MemoryReservation.Available(gpu.DeviceKey, phase));
        Assert.Equal(16, MemoryReservation.Available(gpu.DeviceKey, phase));
    }

    [Fact]
    public void CappedWarmPromptReleasesOnlyAutomaticRetentionOnTheEncoderDevice()
    {
        using IBackend gpu = DispatchProxy.Create<IBackend, EncoderBackend>();
        EncoderBackend probe = (EncoderBackend)gpu;
        probe.Free = 14L << 30;
        using Tensor cached = new(new TensorShape(16), DType.F32);
        using Tensor upload = new(new TensorShape(4), DType.F32);
        probe.Resident = cached;
        const long phase = PixVidRecipePipeline.EncoderActivationBytes + 80;
        MemoryPolicy budget = new() { VramLimit = "2GiB" };
        const long cap = 2L << 30;
        long retained = 0;
        int releases = 0;
        using IDisposable scope = VramPolicyScope.Push(VramPolicy.For(VramTier.Auto));
        using MemoryReservation gate = MemoryReservation.Acquire([
            new MemoryClaim(gpu.DeviceKey, PixVidRecipePipeline.EncoderActivationBytes, probe.Free)]);
        MemoryReservation? Prompt(MemoryPolicy policy, bool shared = true) =>
            PixVidRecipePipeline.ReservePreload(gpu, [cached, upload], shared ? _ => { } : null, policy,
                CancellationToken.None, retained, () => { retained = 0; releases++; });

        Prompt(budget)?.Dispose();
        Assert.Equal(0, releases);
        retained = cap - phase;
        Prompt(budget)?.Dispose();
        Assert.Equal(0, releases);
        retained++; // A successful denoise has now left one byte too much beside the full encoder.
        OutOfVramException refusal = Assert.Throws<OutOfVramException>(() => Prompt(budget with { Retention = "keep" }));
        Assert.Equal(cap + 1, refusal.RequestedBytes);
        Assert.Equal(cap, refusal.AvailableBytes);
        Assert.True(refusal.RetryCannotHelp);
        Assert.Equal(0, releases);
        Prompt(budget, shared: false)?.Dispose();
        Assert.Equal(0, releases);
        using (Prompt(budget))
        {
            Assert.Equal(1, releases);
            Assert.Equal(0, retained);
            Assert.Equal(0, MemoryReservation.Available(gpu.DeviceKey, PixVidRecipePipeline.EncoderActivationBytes + 16));
        }
    }

    [Theory]
    [InlineData(LeverState.Auto)]
    [InlineData(LeverState.On)]
    public void KeptPixVidDenoiserMustFitBesideTheNextPrompt(LeverState unload)
    {
        const long cap = 10L << 30;
        const long dit = 2816L << 20;
        MemoryPolicy budget = new() { VramLimit = "10GiB", Retention = "keep" };
        VramPolicy policy = VramPolicy.For(VramTier.Auto) with { KeepResident = LeverState.On, PhaseUnload = unload };
        MemoryEstimate header = Resolved().Estimate(_work with { Memory = budget }, static _ => true, policy);
        Assert.True(header.RetainDenoiser);
        MemoryEstimate actual = header with { Phases = [header.Phases[0], header.Phases[1] with { WeightBytes = dit }] };
        long encoder = header.Phases[0].ResidentBytes;
        Assert.Equal(encoder + dit, actual.PeakResidentBytes);
        Assert.Throws<OutOfVramException>(() => RecipeMemoryAdmission.DeviceClaimBytes(actual, policy, budget, false, cap));
        Assert.Throws<OutOfVramException>(() => RecipeMemoryAdmission.DeviceClaimBytes(actual, policy, budget, true, cap));
        Assert.Equal(encoder, actual.PeakBytes(true, static c => c == MemoryComponent.TextEncoder));
        Assert.Equal(encoder, (actual with { RetainDenoiser = false }).PeakResidentBytes);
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
