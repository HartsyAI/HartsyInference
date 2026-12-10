using HartsyInference.Audio.Models.Codecs.Oobleck;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Models;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Diffusion.Sampling;
using HartsyInference.Diffusion.Schedulers;
using HartsyInference.Engine.Audio;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.ModelAssets.Tokenizers;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests;

/// <summary>Stable Audio Open 1.0 and Open Small against the official stable-audio-tools code (<c>tests/python-reference/dump_stable_audio_open1.py</c>):
/// tiny random models in the released structures as unit tests, and the released checkpoints stage by stage. The SDE noise is
/// replayed, so the trajectory compares the sampler's arithmetic and not two random number generators.</summary>
[Collection(DeviceMemoryCollection.Name)]
public sealed class StableAudioTests(ITestOutputHelper output)
{
    private const string Checkpoint = "HARTSY_STABLE_AUDIO_OPEN1", T5 = "HARTSY_STABLE_AUDIO_T5", Reference = "HARTSY_STABLE_AUDIO_OPEN1_REFERENCE";
    private const string SmallDit = "HARTSY_STABLE_AUDIO_SMALL_DIT", SmallReference = "HARTSY_STABLE_AUDIO_SMALL_REFERENCE";

    private static StableAudioDitConfig Tiny => new()
    {
        HiddenSize = 64, NumLayers = 2, NumHeads = 2, CrossKvHeads = 1, HeadDim = 32, FfInner = 256, RopeDim = 32, QkNorm = false,
        IoChannels = 4, CondTokenDim = 32, GlobalCondDim = 64, HasSecondsStart = true, TimingMaxSeconds = 512, PromptTokens = 12,
    };

    /// <summary>A prompt shorter than the window must keep its zero rows in the cross-attention: the official DiT drops the mask.</summary>
    [Fact]
    public void TinyTrajectoryMatchesStableAudioTools()
    {
        using SafeTensorsLoader file = new();
        file.Load(Path.Combine(AppContext.BaseDirectory, "Fixtures", "stable_audio_open1_tiny", "tiny.safetensors"));
        Dictionary<string, Tensor> all = file.GetAllTensors();
        using CpuBackend backend = new();
        using StableAudioDit dit = new(Tiny);
        dit.LoadWeights(all.Where(kv => kv.Key.StartsWith("model.model.", StringComparison.Ordinal))
            .ToDictionary(kv => kv.Key["model.model.".Length..], kv => kv.Value));
        StableAudioNumberEmbedder start = new(0f, 512f), total = new(0f, 512f);
        start.LoadWeights(all, "conditioner.conditioners.seconds_start");
        total.LoadWeights(all, "conditioner.conditioners.seconds_total");
        using StableAudioPipeline pipeline = new(backend, dit, new NoDecoder(), total, Tiny, start);

        (Tensor cross, Tensor global) = pipeline.BuildConditioning(all["text"], 1.5, 30);
        using (cross)
        using (global)
        {
            AssertClose("cross-attention tokens", cross, all["cross"], 1e-6);
            AssertClose("global token", global, all["global"], 1e-6);
        }
        float[] sigmas = StableAudioEdm.Sigmas(6);
        Assert.All(sigmas.Zip(all["sigmas"].AsReadOnlySpan<float>().ToArray()), p => Assert.Equal(p.Second, p.First, 1e-5 * Math.Max(1, p.Second)));
        using Tensor z = Copy(all["noise"]);
        pipeline.DenoiseVPrediction(z, all["text"], 1.5, 30, sigmas, 7f, seed: 0, Replay(all));
        AssertClose("latent after 6 guided steps", z, all["latent"], 1e-5);
    }

    /// <summary>Open Small's prompt window: the rows after the real tokens are zeros, so a short prompt and the same prompt with its zero
    /// rows written out are one request. Passing the short prompt on without them, as the engine once did, gives other audio.</summary>
    [Fact]
    public void TinyOpenSmallPadsAShortPromptWithZeroRows()
    {
        using SafeTensorsLoader file = new();
        file.Load(Path.Combine(AppContext.BaseDirectory, "Fixtures", "stable_audio_open1_tiny", "tiny.safetensors"));
        Dictionary<string, Tensor> all = file.GetAllTensors();
        StableAudioDitConfig config = Tiny with
        {
            NumLayers = 1, CrossKvHeads = 2, QkNorm = true, GlobalCondDim = 32, HasSecondsStart = false, MaxLatentTokens = 24, SampleRate = 16, VaeDownsample = 4,
        };
        using CpuBackend backend = new();
        using StableAudioDit dit = new(config);
        dit.LoadWeights(all.Where(kv => kv.Key.StartsWith("small.model.", StringComparison.Ordinal))
            .ToDictionary(kv => kv.Key["small.model.".Length..], kv => kv.Value));
        StableAudioNumberEmbedder total = new(0f, 512f);
        total.LoadWeights(all, "conditioner.conditioners.seconds_total");
        using StableAudioPipeline pipeline = new(backend, dit, new FirstChannels(config.VaeDownsample), total, config);
        Tensor text = all["text"];
        int width = config.CondTokenDim;
        using Tensor padded = new(new TensorShape(1, config.PromptTokens, width), DType.F32);
        text.AsReadOnlySpan<float>().CopyTo(padded.AsSpan<float>());

        (float[] shortLeft, float[] shortRight, _, _) = pipeline.Generate(text, 6, steps: 2, seed: 3);
        (float[] paddedLeft, float[] paddedRight, _, _) = pipeline.Generate(padded, 6, steps: 2, seed: 3);

        Assert.Equal(paddedLeft, shortLeft);
        Assert.Equal(paddedRight, shortRight);
        Assert.Contains(shortLeft, x => x != 0f);
    }

    /// <summary>The rows themselves: prompt tokens, zeros to the window, then <c>seconds_total</c>, which alone is the global token.</summary>
    [Fact]
    public void TinyOpenSmallConditioningIsPromptZerosAndTheTotal()
    {
        using SafeTensorsLoader file = new();
        file.Load(Path.Combine(AppContext.BaseDirectory, "Fixtures", "stable_audio_open1_tiny", "tiny.safetensors"));
        Dictionary<string, Tensor> all = file.GetAllTensors();
        StableAudioDitConfig config = Tiny with { GlobalCondDim = 32, HasSecondsStart = false };
        using CpuBackend backend = new();
        using StableAudioDit dit = new(config);
        StableAudioNumberEmbedder total = new(0f, 512f);
        total.LoadWeights(all, "conditioner.conditioners.seconds_total");
        using StableAudioPipeline pipeline = new(backend, dit, new NoDecoder(), total, config);
        int width = config.CondTokenDim, real = (int)all["text"].Shape[1];

        (Tensor cross, Tensor global) = pipeline.BuildConditioning(all["text"], 0, 30);
        using Tensor ownedCross = cross, ownedGlobal = global;

        Assert.Equal((new TensorShape(1, config.PromptTokens + 1, width), new TensorShape(1, 1, width)), (cross.Shape, global.Shape));
        float[] rows = cross.AsReadOnlySpan<float>().ToArray();
        Assert.Equal(all["text"].AsReadOnlySpan<float>().ToArray(), rows[..(real * width)]);
        Assert.All(rows[(real * width)..(config.PromptTokens * width)], x => Assert.Equal(0f, x));
        Assert.Equal(global.AsReadOnlySpan<float>().ToArray(), rows[(config.PromptTokens * width)..]);
        // The fixture's own seconds_total row, from the official NumberConditioner.
        float[] official = all["cross"].AsReadOnlySpan<float>()[^width..].ToArray();
        Assert.All(official.Zip(rows[(config.PromptTokens * width)..]), p => Assert.Equal(p.First, p.Second, 1e-5f));
    }

    /// <summary>The prompt ids carry no padding: the pieces and the end token, the same ids T5's own tokenizer gives.</summary>
    [Fact]
    public void PromptIdsAreTheRealTokensOnly()
    {
        using T5Tokenizer tokenizer = new(maxLength: 64);
        int[] ids = StableAudioMusicModel.PromptIds(tokenizer, "128 BPM tech house drum loop", 64);

        Assert.Equal(T5Tokenizer.EosTokenId, ids[^1]);
        Assert.DoesNotContain(T5Tokenizer.PadTokenId, ids);
        Assert.Equal(tokenizer.Encode("128 BPM tech house drum loop")[..ids.Length], ids);
        Assert.Equal(64, StableAudioMusicModel.PromptIds(tokenizer, string.Join(' ', Enumerable.Repeat("drum", 200)), 64).Length);
    }

    /// <summary>A config that allows F16 blocks must still run F32 on the CPU, whose kernels read F16 storage as floats and corrupt
    /// memory. The gate is the backend's <see cref="IBackend.SupportsF16Activations"/>.</summary>
    [Fact]
    public void TinyF16BlocksStayOffOnTheCpu()
    {
        using CpuBackend backend = new();
        using Tensor allowed = ForwardTiny(backend, allowF16: true), refused = ForwardTiny(backend, allowF16: false);

        Assert.True(allowed.AsReadOnlySpan<float>().SequenceEqual(refused.AsReadOnlySpan<float>()));
    }

    /// <summary>The F16 block loop on the tiny model, no released weights needed: it is taken (the bits move), hands back F32 and stays
    /// within F16 rounding of the CPU's F32 forward, which the trajectory test ties to the official code.</summary>
    [CudaDeviceFact]
    [Trait("Category", "GpuIntegration")]
    public void Cuda_TinyF16BlocksStayWithinF16RoundingOfF32()
    {
        using CpuBackend cpu = new();
        using IBackend cuda = GpuDevices.OpenCuda();
        using Tensor reference = ForwardTiny(cpu, allowF16: false), full = ForwardTiny(cuda, allowF16: false), half = ForwardTiny(cuda, allowF16: true);

        Assert.Equal(DType.F32, half.DType);
        Assert.False(half.AsReadOnlySpan<float>().SequenceEqual(full.AsReadOnlySpan<float>()), "the F16 block loop was not taken");
        AssertClose("tiny forward, F32 blocks on CUDA", full, reference, 2e-3);
        AssertClose("tiny forward, F16 blocks on CUDA", half, reference, 5e-3);
    }

    private static Tensor ForwardTiny(IBackend backend, bool allowF16)
    {
        using SafeTensorsLoader file = new();
        file.Load(Path.Combine(AppContext.BaseDirectory, "Fixtures", "stable_audio_open1_tiny", "tiny.safetensors"));
        Dictionary<string, Tensor> all = file.GetAllTensors();
        using StableAudioDit dit = new(Tiny with { AllowF16Blocks = allowF16 });
        dit.LoadWeights(all.Where(kv => kv.Key.StartsWith("model.model.", StringComparison.Ordinal))
            .ToDictionary(kv => kv.Key["model.model.".Length..], kv => kv.Value));
        using Tensor global = new(new TensorShape(1, 1, 64), DType.F32);
        all["global"].AsReadOnlySpan<float>().CopyTo(global.AsSpan<float>());
        Tensor output = dit.Forward(backend, all["noise"], all["cross"], global, 0.6f);
        // Read back while the weights' file is still mapped, then let the device copies go.
        _ = output.AsReadOnlySpan<float>()[0];
        backend.FreeWeights(dit.EnumerateWeights());
        return output;
    }

    /// <summary>Open Small runs the same blocks with QK-LayerNorm, projected condition tokens and ungrouped key/value heads.</summary>
    [Fact]
    public void TinyOpenSmallForwardMatchesStableAudioTools()
    {
        using SafeTensorsLoader file = new();
        file.Load(Path.Combine(AppContext.BaseDirectory, "Fixtures", "stable_audio_open1_tiny", "tiny.safetensors"));
        Dictionary<string, Tensor> all = file.GetAllTensors();
        StableAudioDitConfig config = Tiny with { NumLayers = 1, CrossKvHeads = 2, QkNorm = true, GlobalCondDim = 32, HasSecondsStart = false };
        using CpuBackend backend = new();
        using StableAudioDit dit = new(config);
        dit.LoadWeights(all.Where(kv => kv.Key.StartsWith("small.model.", StringComparison.Ordinal))
            .ToDictionary(kv => kv.Key["small.model.".Length..], kv => kv.Value));
        using Tensor global = new(new TensorShape(1, 1, 32), DType.F32);
        all["small.global"].AsReadOnlySpan<float>().CopyTo(global.AsSpan<float>());

        using Tensor v = dit.Forward(backend, all["small.x"], all["small.cross"], global, 0.4f);

        AssertClose("Open Small structure, one forward", v, all["small.out"], 1e-5);
    }

    /// <summary>One factor for both channels, taken from the largest sample of either sign, and nothing at all below full scale.</summary>
    [Fact]
    public void OutputPastFullScaleIsScaledDownKeepingTheStereoBalance()
    {
        float[] left = [0.5f, -2f], right = [1f, 0.25f], quiet = [0.5f, -0.25f], silent = [0f, 0f];

        StableAudioPipeline.ScaleIntoRange(left, right);
        StableAudioPipeline.ScaleIntoRange(quiet, silent);

        Assert.Equal([0.25f, -1f], left);
        Assert.Equal([0.5f, 0.125f], right);
        Assert.Equal([0.5f, -0.25f], quiet);
    }

    [Theory]
    [InlineData(1536, 24, 16, 6144, 1536, 1536, false, 128)]
    [InlineData(1024, 16, 32, 4096, 2048, 768, true, 64)]
    public void FromShapesReadsTheReleasedVariant(int width, int layers, int invFreq, int ffInner, int crossKv, int global, bool qkNorm, int promptTokens)
    {
        Dictionary<string, TensorShape> shapes = Shapes(width, layers, invFreq, ffInner, crossKv, global, qkNorm);

        StableAudioDitConfig config = StableAudioDitConfig.FromShapes(shapes);

        Assert.Equal((width, layers, promptTokens, !qkNorm), (config.HiddenSize, config.NumLayers, config.PromptTokens, config.HasSecondsStart));
        shapes["transformer.layers.0.ff.ff.0.proj.weight"] = new TensorShape(2 * ffInner + 2, width);
        Assert.Throws<NotSupportedException>(() => StableAudioDitConfig.FromShapes(shapes));
    }

    [RealWeightsFact(Checkpoint, T5, Reference)]
    [Trait("Category", "Integration")]
    public void Cpu_EveryStageMatchesStableAudioTools()
    {
        using CpuBackend backend = new();
        CheckStages(backend);
    }

    /// <summary>The reduced-precision routes the shipped CUDA settings take here, switched off: the F16 block loop, TF32 GEMMs, TF32 attention,
    /// cuDNN's fused attention (long sequences only) and cuDNN's TF32 audio convolutions.</summary>
    [CudaRealWeightsFact(Checkpoint, T5, Reference)]
    [Trait("Category", "GpuIntegration")]
    public void CudaExactF32_EveryStageMatchesStableAudioTools() => WithKnobs(
        [(EngineKnobs.NoTf32, true), (EngineKnobs.SdpaNoTf32, true), (EngineKnobs.SdpaCudnn, false), (EngineKnobs.AudioConvCudnn, false),
            (EngineKnobs.DitF16, false)],
        () =>
        {
            using IBackend backend = GpuDevices.OpenCuda();
            CheckStages(backend);
        });

    /// <summary>The shipped settings: an F16 block loop, and TF32 in the audio convolutions. The bounds keep the engine closer to the
    /// fp32 reference than the official code's own fp16 run is (RTX 3060: 4.4e-3 and 5.8e-3 on the two forwards, 1.2e-1 on the latent).</summary>
    [CudaRealWeightsFact(Checkpoint, T5, Reference)]
    [Trait("Category", "GpuIntegration")]
    public void CudaDefault_EveryStageStaysCloserThanTheOfficialFp16Run()
    {
        using IBackend backend = GpuDevices.OpenCuda();
        CheckStages(backend, ditTolerance: 4e-3, latentTolerance: 1e-1, decodeTolerance: 2e-3);
    }

    [VulkanRealWeightsFact(Checkpoint, T5, Reference)]
    [Trait("Category", "GpuIntegration")]
    public void Vulkan_EveryStageMatchesStableAudioTools()
    {
        using IBackend backend = GpuDevices.OpenVulkan();
        CheckStages(backend);
    }

    private static void WithKnobs((Knob<bool> Knob, bool Value)[] settings, Action run)
    {
        bool?[] previous = [.. settings.Select(s => KnobStore.HasOverride(s.Knob) ? s.Knob.Value : (bool?)null)];
        foreach ((Knob<bool> knob, bool value) in settings)
            KnobStore.Set(knob, value);
        try
        {
            run();
        }
        finally
        {
            for (int i = 0; i < settings.Length; i++)
            {
                if (previous[i] is { } value) KnobStore.Set(settings[i].Knob, value);
                else KnobStore.Clear(settings[i].Knob);
            }
        }
    }

    /// <summary>Measures every stage before failing, so one run on a shared card shows where an error starts.</summary>
    private void CheckStages(IBackend backend, double ditTolerance = 1e-4, double latentTolerance = 1e-3, double decodeTolerance = 1e-4)
    {
        List<string> failures = [];
        void Check(string stage, Tensor actual, Tensor expected, double tolerance)
        {
            if (Measure(stage, actual, expected, tolerance) is { } failure) failures.Add(failure);
        }

        using SafeTensorsLoader reference = new(), checkpoint = new(), t5File = new();
        reference.Load(Environment.GetEnvironmentVariable(Reference)!);
        checkpoint.Load(Environment.GetEnvironmentVariable(Checkpoint)!);
        t5File.Load(Environment.GetEnvironmentVariable(T5)!);
        Dictionary<string, Tensor> want = reference.GetAllTensors();

        using T5Tokenizer tokenizer = new(maxLength: 128);
        int[] ids = StableAudioMusicModel.PromptIds(tokenizer, "128 BPM tech house drum loop", 128);
        Assert.Equal(want["ids"].AsReadOnlySpan<int>()[..ids.Length].ToArray(), ids);
        Assert.Equal(0, want["ids"].AsReadOnlySpan<int>()[ids.Length]);
        using T5TextEncoder encoder = new(T5TextEncoderConfig.T5Base);
        encoder.LoadWeights(t5File.GetAllTensors());
        using Tensor text = encoder.Encode(backend, [ids]);
        backend.FreeWeights(encoder.EnumerateWeights());

        (StableAudioPipeline pipeline, StableAudioDit dit, OobleckVae vae) = StableAudioMusicModel.BuildOpen1(backend, checkpoint.GetAllTensors(), "checkpoint");
        using (pipeline)
        using (dit)
        {
            (Tensor cross, Tensor global) = pipeline.BuildConditioning(text, 0, 30);
            using Tensor ownedCross = cross, ownedGlobal = global;
            using Tensor wantCross = new(cross.Shape, DType.F32), wantGlobal = new(global.Shape, DType.F32);
            using CpuBackend host = new();
            host.Concat(wantCross, [want["t5"], want["start"], want["total"]], dim: 1);
            host.Concat(wantGlobal, [want["start"], want["total"]], dim: 2);
            Check("T5 rows, zero rows and timing tokens", cross, wantCross, 2e-5);
            Check("global token", global, wantGlobal, 1e-6);

            // From the reference's own conditioning, so a later stage's error is its own.
            backend.PreloadWeights(dit.EnumerateWeights());
            using (Tensor cond = dit.Forward(backend, want["full.x"], wantCross, wantGlobal, 0.75f))
                Check("DiT forward, 1024 frames, conditional", cond, want["full.cond"], ditTolerance);
            using (Tensor uncond = dit.Forward(backend, want["full.x"], null, wantGlobal, 0.75f))
                Check("DiT forward, 1024 frames, unconditional", uncond, want["full.uncond"], ditTolerance);

            using Tensor z = Copy(want["noise"]);
            pipeline.DenoiseVPrediction(z, text, 0, 30, StableAudioEdm.Sigmas(8), 7f, seed: 0, Replay(want));
            Check("latent after 8 guided steps", z, want["latent"], latentTolerance);
            using Tensor pcm = vae.Decode(backend, want["latent"]);
            Check("decoded audio", pcm, want["pcm"], decodeTolerance);
        }
        Assert.True(failures.Count == 0, string.Join(Environment.NewLine, failures));
    }

    [RealWeightsFact(SmallDit, T5, SmallReference)]
    [Trait("Category", "Integration")]
    public void CpuSmall_EveryStageMatchesStableAudioTools()
    {
        using CpuBackend backend = new();
        CheckSmallStages(backend, ditTolerance: 1e-4, latentTolerance: 1e-3, decodeTolerance: 1e-4);
    }

    /// <summary>The shipped settings: F32 blocks with TF32 GEMMs. Four TF32 roundings on one forward, ten times that after 8 steps.</summary>
    [CudaRealWeightsFact(SmallDit, T5, SmallReference)]
    [Trait("Category", "GpuIntegration")]
    public void CudaSmall_EveryStageStaysWithinTf32Rounding()
    {
        using IBackend backend = GpuDevices.OpenCuda();
        CheckSmallStages(backend, ditTolerance: 2e-3, latentTolerance: 2e-2, decodeTolerance: 2e-3);
    }

    private void CheckSmallStages(IBackend backend, double ditTolerance, double latentTolerance, double decodeTolerance)
    {
        string ditPath = Environment.GetEnvironmentVariable(SmallDit)!, root = Path.GetDirectoryName(Path.GetDirectoryName(ditPath))!;
        using SafeTensorsLoader reference = new(), ditFile = new(), vaeFile = new(), condFile = new(), t5File = new();
        reference.Load(Environment.GetEnvironmentVariable(SmallReference)!);
        ditFile.Load(ditPath);
        vaeFile.Load(Path.Combine(root, "vae", "diffusion_pytorch_model.safetensors"));
        condFile.Load(Path.Combine(root, "conditioner", "diffusion_pytorch_model.safetensors"));
        t5File.Load(Environment.GetEnvironmentVariable(T5)!);
        Dictionary<string, Tensor> want = reference.GetAllTensors();
        List<string> failures = [];
        void Check(string stage, Tensor actual, Tensor expected, double tolerance)
        {
            if (Measure(stage, actual, expected, tolerance) is { } failure) failures.Add(failure);
        }

        using T5Tokenizer tokenizer = new(maxLength: 64);
        int[] ids = StableAudioMusicModel.PromptIds(tokenizer, "128 BPM tech house drum loop", 64);
        using T5TextEncoder encoder = new(T5TextEncoderConfig.T5Base);
        encoder.LoadWeights(t5File.GetAllTensors());
        using Tensor text = encoder.Encode(backend, [ids]);
        backend.FreeWeights(encoder.EnumerateWeights());

        (StableAudioPipeline pipeline, StableAudioDit dit, OobleckVae vae) =
            StableAudioMusicModel.BuildSmall(backend, ditFile.GetAllTensors(), vaeFile.GetAllTensors(), condFile.GetAllTensors());
        using (pipeline)
        using (dit)
        {
            (Tensor cross, Tensor global) = pipeline.BuildConditioning(text, 0, 11);
            using Tensor ownedCross = cross, ownedGlobal = global, wantCross = new(cross.Shape, DType.F32);
            using CpuBackend host = new();
            host.Concat(wantCross, [want["t5"], want["total"]], dim: 1);
            Check("T5 rows, zero rows and timing token", cross, wantCross, 2e-5);
            Check("global token", global, want["total"], 1e-6);
            backend.PreloadWeights(dit.EnumerateWeights());
            // From the engine's own conditioning: a wrong prompt encoding has to show here.
            using (Tensor v = dit.Forward(backend, want["full.x"], cross, global, 0.75f))
                Check("DiT forward, 256 frames", v, want["full.out"], ditTolerance);
            using Tensor z = pipeline.DenoisePingPong(want["noise"], text, 11, 8, i => Copy(want[$"draw.{i}"]));
            Check("latent after 8 ping-pong steps", z, want["latent"], latentTolerance);
            using Tensor pcm = vae.Decode(backend, want["latent"]);
            Check("decoded audio", pcm, want["pcm"], decodeTolerance);
        }
        Assert.True(failures.Count == 0, string.Join(Environment.NewLine, failures));
    }

    /// <summary>Reproduces the "before" figures in PARITY_VERIFICATION.md: the prompt encoding the engine used until 2026-12-10, which ran
    /// T5 over the whole padded window without a mask and kept the padding's states. It also shows that the stages above would catch it.</summary>
    [RealWeightsFact(SmallDit, T5, SmallReference)]
    [Trait("Category", "Integration")]
    public void CpuSmall_TheOldUnmaskedPromptIsFarFromTheOfficialCode()
    {
        using CpuBackend backend = new();
        using SafeTensorsLoader reference = new(), ditFile = new(), condFile = new(), t5File = new();
        string ditPath = Environment.GetEnvironmentVariable(SmallDit)!;
        reference.Load(Environment.GetEnvironmentVariable(SmallReference)!);
        ditFile.Load(ditPath);
        condFile.Load(Path.Combine(Path.GetDirectoryName(Path.GetDirectoryName(ditPath))!, "conditioner", "diffusion_pytorch_model.safetensors"));
        t5File.Load(Environment.GetEnvironmentVariable(T5)!);
        Dictionary<string, Tensor> want = reference.GetAllTensors();
        using T5Tokenizer tokenizer = new(maxLength: 64);
        using T5TextEncoder encoder = new(T5TextEncoderConfig.T5Base);
        encoder.LoadWeights(t5File.GetAllTensors());
        using Tensor text = encoder.Encode(backend, [tokenizer.Encode("128 BPM tech house drum loop")]);
        StableAudioDitConfig config = StableAudioDitConfig.OpenSmall;
        using StableAudioDit dit = new(config);
        dit.LoadWeights(ditFile.GetAllTensors());
        StableAudioNumberEmbedder total = new(0f, (float)config.TimingMaxSeconds);
        total.LoadWeights(condFile.GetAllTensors(), "conditioners.seconds_total");
        using StableAudioPipeline pipeline = new(backend, dit, new NoDecoder(), total, config);

        (Tensor cross, Tensor global) = pipeline.BuildConditioning(text, 0, 11);
        using Tensor ownedCross = cross, ownedGlobal = global, wantCross = new(cross.Shape, DType.F32);
        backend.Concat(wantCross, [want["t5"], want["total"]], dim: 1);
        using Tensor v = dit.Forward(backend, want["full.x"], cross, global, 0.75f);
        using Tensor z = pipeline.DenoisePingPong(want["noise"], text, 11, 8, i => Copy(want[$"draw.{i}"]));

        Assert.NotNull(Measure("old prompt: T5 rows and timing token", cross, wantCross, 0.5));
        Assert.NotNull(Measure("old prompt: DiT forward, 256 frames", v, want["full.out"], 0.5));
        Assert.NotNull(Measure("old prompt: latent after 8 ping-pong steps", z, want["latent"], 0.5));
    }

    private static SamplerOptions Replay(Dictionary<string, Tensor> recorded) => new() { NoiseFactory = (_, _) => new RecordedNoise(recorded) };

    private static Tensor Copy(Tensor source)
    {
        Tensor copy = new(source.Shape, source.DType);
        source.AsReadOnlySpan<float>().CopyTo(copy.AsSpan<float>());
        return copy;
    }

    private void AssertClose(string stage, Tensor actual, Tensor expected, double tolerance)
    {
        string? failure = Measure(stage, actual, expected, tolerance);
        Assert.True(failure is null, failure);
    }

    /// <summary>Writes the stage's error to the test output; the failure text when it exceeds <paramref name="tolerance"/>.</summary>
    private string? Measure(string stage, Tensor actual, Tensor expected, double tolerance)
    {
        ReadOnlySpan<float> a = actual.AsReadOnlySpan<float>(), b = expected.AsReadOnlySpan<float>();
        Assert.Equal(b.Length, a.Length);
        double err = 0, norm = 0, max = 0;
        for (int i = 0; i < a.Length; i++)
        {
            double d = (double)a[i] - b[i];
            err += d * d;
            norm += (double)b[i] * b[i];
            max = Math.Max(max, Math.Abs(d));
        }
        double relative = Math.Sqrt(err / norm);
        output.WriteLine($"{stage}: relative L2 {relative:E2}, max abs {max:E2}");
        return relative <= tolerance ? null : $"{stage}: relative L2 {relative:E2} exceeds {tolerance:E0}";
    }

    private static Dictionary<string, TensorShape> Shapes(int width, int layers, int invFreq, int ffInner, int crossKv, int global, bool qkNorm)
    {
        Dictionary<string, TensorShape> shapes = new(StringComparer.Ordinal)
        {
            ["transformer.project_in.weight"] = new TensorShape(width, 64),
            ["transformer.rotary_pos_emb.inv_freq"] = new TensorShape(invFreq),
            ["to_global_embed.0.weight"] = new TensorShape(width, global),
            ["transformer.layers.0.ff.ff.0.proj.weight"] = new TensorShape(2 * ffInner, width),
            ["transformer.layers.0.cross_attn.to_kv.weight"] = new TensorShape(crossKv, 768),
        };
        for (int i = 0; i < layers; i++)
            shapes[$"transformer.layers.{i}.self_attn.to_qkv.weight"] = new TensorShape(3 * width, width);
        if (qkNorm)
            shapes["transformer.layers.0.self_attn.q_norm.weight"] = new TensorShape(128);
        return shapes;
    }

    private sealed class RecordedNoise(Dictionary<string, Tensor> recorded) : INoiseSource
    {
        public Tensor Sample(int stepIndex, int subDraw, float sigma, float sigmaNext) => Copy(recorded[$"draw.{stepIndex}"]);

        public void Dispose()
        {
        }
    }

    /// <summary>Holds each of the first two latent channels for <paramref name="hop"/> samples: enough to compare two latents as audio.</summary>
    private sealed class FirstChannels(int hop) : IAudioLatentDecoder
    {
        public Tensor Decode(IBackend backend, Tensor latent)
        {
            int frames = (int)latent.Shape[2];
            Tensor pcm = new(new TensorShape(1, 2, frames * hop), DType.F32);
            ReadOnlySpan<float> source = latent.AsReadOnlySpan<float>();
            Span<float> samples = pcm.AsSpan<float>();
            for (int i = 0; i < samples.Length; i++)
                samples[i] = source[i / hop];
            return pcm;
        }

        public IEnumerable<Tensor> EnumerateWeights() => [];
    }

    private sealed class NoDecoder : IAudioLatentDecoder
    {
        public Tensor Decode(IBackend backend, Tensor latent) => throw new NotSupportedException();

        public IEnumerable<Tensor> EnumerateWeights() => [];
    }
}
