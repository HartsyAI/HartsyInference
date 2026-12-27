using System.Reflection;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Diffusion.Requests;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Recipes.Image;
using HartsyInference.Engine.Registry;
using HartsyInference.Engine.Tests.PlacementChecks;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.Engine.Tests.MemoryAdmission;

[Collection(GlobalLogSink.Name)]
public sealed class AuraFlowRetentionTests
{
    private const long Cap = 10L << 30;
    private const long Dit = 6L << 30;
    private const long Text = 3584L << 20;
    private static readonly VramPolicy Auto = VramPolicy.For(VramTier.Auto);
    private static readonly MemoryEstimateRequest Work = new(512, 512) { Memory = new() { VramLimit = "10GiB" } };

    [Fact]
    public void ReserveOnlyCountsMissingWeightsAndRechecksAnAutomaticRelease()
    {
        using IBackend device = DispatchProxy.Create<IBackend, PhaseBackend>();
        PhaseBackend probe = (PhaseBackend)device;
        MemoryPolicy policy = new() { VramReserve = "1GiB" };
        using Tensor cached = new(new TensorShape(16), DType.F32);
        using Tensor upload = new(new TensorShape(8), DType.F32);
        probe.Resident = cached;
        const long activation = 512L << 20;
        const long required = activation + 32;
        const long boundary = (1L << 30) + required;
        IDisposable Claim(Action? release) => AuraFlowRecipePipeline.ReservePhase(device, policy, activation,
            [cached, upload], release, CancellationToken.None).Claim;

        probe.Free = boundary - 1;
        Assert.Throws<OutOfVramException>(() => Claim(null));
        // An eviction request alone is not evidence of returned bytes.
        Assert.Throws<OutOfVramException>(() => Claim(() => { }));
        using (Claim(() => probe.Free++))
        {
            Assert.Equal(0L, MemoryReservation.Available(device.DeviceKey, required));
        }
        Assert.Equal(required, MemoryReservation.Available(device.DeviceKey, required));
        using (MemoryReservation competitor = MemoryReservation.Acquire([new MemoryClaim(device.DeviceKey, 1, required)]))
            Assert.Throws<OutOfVramException>(() => Claim(null));
        probe.Free = null;
        Assert.Throws<NotSupportedException>(() => Claim(null));
    }

    [Fact]
    public void PreloadRetiresOnlyConfirmedNewCopiesAndKeepsActivationPending()
    {
        using IBackend device = DispatchProxy.Create<IBackend, PhaseBackend>();
        PhaseBackend probe = (PhaseBackend)device;
        using Tensor cached = new(new TensorShape(16), DType.F32);
        using Tensor upload = new(new TensorShape(8), DType.F32);
        using Tensor skipped = new(new TensorShape(4), DType.F32);
        const long activation = 512;
        const long required = activation + 32 + 16;
        probe.Free = required;
        probe.Resident = cached;
        (IDisposable claim, Action uploaded) = AuraFlowRecipePipeline.ReservePhase(device, new(), activation,
            [cached, upload, upload, skipped], null, CancellationToken.None);
        using (claim)
        {
            Assert.Equal(0L, MemoryReservation.Available(device.DeviceKey, required));
            probe.Resident = upload;
            // Before a successful return, even a partially materialized upload stays pending.
            Assert.Equal(0L, MemoryReservation.Available(device.DeviceKey, required));
            uploaded();
            uploaded();
            Assert.Equal(32L, MemoryReservation.Available(device.DeviceKey, required));
            probe.Resident = skipped;
            uploaded();
            Assert.Equal(48L, MemoryReservation.Available(device.DeviceKey, required));
        }
        Assert.Equal(required, MemoryReservation.Available(device.DeviceKey, required));
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    public void RefusedClaimOrInterruptedUploadReleasesOwnedLatentsAndPreservesTheFailure(int failAt)
    {
        using IBackend device = DispatchProxy.Create<IBackend, PhaseBackend>();
        PhaseBackend probe = (PhaseBackend)device;
        probe.FailAt = failAt;
        // One tiny T5 block executes on CPU. The DiT and VAE never run.
        using Tensor matrix = new(new TensorShape(8, 8), DType.F32);
        using Tensor norm = new(new TensorShape(8), DType.F32);
        using Tensor bias = new(new TensorShape(32, 1), DType.F32);
        using T5TextEncoder t5 = new(T5TextEncoderConfig.PileT5Xl with
        {
            DModel = 8, DFf = 8, DKv = 8, NumHeads = 1, NumLayers = 1, VocabSize = 8,
        });
        const string layer = "encoder.block.0.layer.";
        t5.LoadWeights(new Dictionary<string, Tensor>
        {
            ["shared.weight"] = matrix, ["encoder.final_layer_norm.weight"] = norm,
            [layer + "0.SelfAttention.relative_attention_bias.weight"] = bias,
            [layer + "0.layer_norm.weight"] = norm, [layer + "1.layer_norm.weight"] = norm,
            [layer + "0.SelfAttention.q.weight"] = matrix, [layer + "0.SelfAttention.k.weight"] = matrix,
            [layer + "0.SelfAttention.v.weight"] = matrix, [layer + "0.SelfAttention.o.weight"] = matrix,
            [layer + "1.DenseReluDense.wi_0.weight"] = matrix, [layer + "1.DenseReluDense.wi_1.weight"] = matrix,
            [layer + "1.DenseReluDense.wo.weight"] = matrix,
        });
        AuraFlowConfig config = AuraFlowConfig.V03 with { NumDoubleBlocks = 0, NumSingleBlocks = 0 };
        using AuraFlowTransformer dit = new(config);
        using AuraFlowPipeline pipeline = new(device, t5, dit, new VaeDecoder(VaeConfig.AuraFlow), config);
        using Tensor initial = new(new TensorShape(1, config.InChannels, 4, 4), DType.F32);
        TextToImageRequest request = new()
        {
            Prompt = "", Width = 32, Height = 32, Steps = 1, CfgScale = 1, Seed = 123, InitialNoise = initial,
        };
        if (failAt == 0)
        {
            // The T5 claim has ended, but no denoiser claim exists yet. The pipeline already owns its latent.
            OutOfVramException refused = new("Injected admission refusal.", 1024, 512);
            OutOfVramException caught = Assert.Throws<OutOfVramException>(() =>
                pipeline.GenerateWithRetention(null, [0], [0], null, null, request, null, null, null, null, null,
                    (phase, _, _) => phase == AuraFlowPipeline.Phase.Denoiser
                        ? throw refused : (new MemoryStream(), static () => { })));
            Assert.Same(refused, caught);
            Assert.Throws<ObjectDisposedException>(() => initial.AsReadOnlySpan<float>().ToArray());
            return;
        }
        OperationCanceledException failure = Assert.Throws<OperationCanceledException>(() =>
            pipeline.GenerateFromTokens([0], [0], null, null, request));
        Assert.Same(probe.Cancellation, failure);
        Assert.Equal(failAt, probe.Frees);
        // T5 fails before noise ownership moves to the pipeline. DiT preload fails after it.
        if (failAt == 1) Assert.NotEmpty(initial.AsReadOnlySpan<float>().ToArray());
        else Assert.Throws<ObjectDisposedException>(() => initial.AsReadOnlySpan<float>().ToArray());
    }

    [Theory]
    [InlineData(LeverState.Auto)]
    [InlineData(LeverState.On)]
    public void AChangedPromptCanReleaseTheDenoiserOnlyUnderAutomaticRetention(LeverState unload)
    {
        VramPolicy policy = Auto with { PhaseUnload = unload };
        const long vae = 256L << 20;
        // Beside the 512 MiB workspace, T5 and the previous DiT exactly fill the cap.
        Assert.Equal((false, false), AuraFlowRecipePipeline.RetentionPlan(Work, policy, (Dit, Text, vae))!.Value);
        Assert.Equal((true, false), AuraFlowRecipePipeline.RetentionPlan(Work, policy, (Dit, Text + 1, vae))!.Value);
        Assert.Null(AuraFlowRecipePipeline.RetentionPlan(Work with { Memory = null }, policy, (Dit, Text + 1, vae)));

        MemoryPolicy? effective = RecipeMemoryAdmission.GenerationMemory(new() { Retention = "keep", VramLimit = "10GiB" },
            new() { VramLimit = "24GiB" });
        OutOfVramException refusal = Assert.Throws<OutOfVramException>(() =>
            AuraFlowRecipePipeline.RetentionPlan(Work with { Memory = effective }, policy, (Dit, Text + 1, vae)));
        Assert.Equal(Cap + 1, refusal.RequestedBytes);
        Assert.Equal(Cap, refusal.AvailableBytes);
        Assert.True(refusal.RetryCannotHelp);
        Assert.Equal((true, false), AuraFlowRecipePipeline.RetentionPlan(Work, policy, (Dit, Text + 1, vae))!.Value);
    }

    [Fact]
    public void VaeOverlapAndStandalonePhasesAreCheckedBeforeUpload()
    {
        // The default 512² F32 tile requires 3840 MiB with headroom.
        const long vae = (256L << 20) + 1;
        Assert.Equal((false, true), AuraFlowRecipePipeline.RetentionPlan(Work, Auto, (Dit, 256L << 20, vae))!.Value);
        Assert.Throws<OutOfVramException>(() =>
            AuraFlowRecipePipeline.RetentionPlan(Work, Auto with { KeepResident = LeverState.On }, (Dit, 256L << 20, vae)));
        Assert.Throws<OutOfVramException>(() =>
            AuraFlowRecipePipeline.RetentionPlan(Work, Auto with { PhaseUnload = LeverState.Off }, (Dit, Text, vae)));
        Assert.Throws<OutOfVramException>(() => AuraFlowRecipePipeline.RetentionPlan(Work, Auto, (Cap, 1, 1)));
        Assert.Throws<OutOfVramException>(() => AuraFlowRecipePipeline.RetentionPlan(Work, Auto, (1, Cap, 1)));
        Assert.Throws<OutOfVramException>(() => AuraFlowRecipePipeline.RetentionPlan(Work, Auto, (1, 1, Cap)));
    }

    [Fact]
    public void BundledHeaderAndPreparedWeightsUseTheSamePhasesAndPinnedPolicy()
    {
        string root = Directory.CreateTempSubdirectory("auraflow-retention-").FullName;
        try
        {
            string path = Path.Combine(root, "model.safetensors");
            using Tensor weight = new(new TensorShape(4, 4), DType.F32);
            SafeTensorsWriter.Save(path, new Dictionary<string, Tensor>
            {
                ["model.register_tokens"] = weight,
                ["text_encoders.pile_t5xl.transformer.shared.weight"] = weight,
                ["vae.decoder.conv_in.weight"] = weight,
            });
            ModelSpec spec = new() { Modality = Modality.Image, Requested = "auraflow", Catalog = ModelCatalog.Find("auraflow"), LocalPath = path };
            CheckpointMemoryProfile profile = CheckpointMemoryProfile.For(spec);
            using IDisposable scope = KnobProfile.Create("auraflow-keep").With(EngineKnobs.KeepModels, true).Push();
            MemoryEstimate header = profile.Estimate(Work, static _ => true);
            Assert.True(header.RetainDenoiser);
            Assert.Equal(MemoryEstimateAccuracy.HeaderOnly, header.Accuracy);
            Assert.Equal(3840L << 20, header.Phases[2].ActivationBytes);
            Assert.Equal(CheckpointMemoryProfile.AuraFlowEstimate(Work, Auto, 64, 64, 64).Phases.ToArray(), header.Phases.ToArray());
            Assert.Throws<OutOfVramException>(() => AuraFlowRecipePipeline.RetentionPlan(Work, Auto, (Dit, Text + 1, 1)));
            Assert.False(profile.Estimate(Work, static _ => true, Auto with { KeepResident = LeverState.Off }).RetainDenoiser);
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    public class PhaseBackend : DispatchProxy
    {
        private readonly CpuBackend _cpu = new();
        private int _uploads;
        internal long? Free { get; set; }
        internal Tensor? Resident { get; set; }
        internal int FailAt { get; set; }
        internal int Frees { get; private set; }
        internal OperationCanceledException Cancellation { get; } = new();

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args)
        {
            ArgumentNullException.ThrowIfNull(targetMethod);
            switch (targetMethod.Name)
            {
                case "get_Device" when FailAt == 0: return DeviceKind.Cuda(61069);
                case "get_DeviceKey": return "cuda:61069";
                case nameof(IBackend.GetVramInfo): return (Free ?? 0L, Free.HasValue ? 16L << 30 : 0L);
                case nameof(IBackend.IsWeightResident): return ReferenceEquals(Resident, args![0]);
                case nameof(IBackend.TrimMemoryPool) or nameof(IBackend.Sync): return null;
                case nameof(IBackend.PreloadWeights):
                    if (++_uploads == FailAt) throw Cancellation;
                    return null;
                case nameof(IBackend.FreeWeights):
                    if (++Frees == FailAt) throw new InvalidOperationException("Injected failure while releasing weights.");
                    return null;
                default: return targetMethod.Invoke(_cpu, args);
            }
        }
    }
}
