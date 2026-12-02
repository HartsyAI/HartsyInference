using System.Reflection;
using System.Runtime.ExceptionServices;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Memory.Vram.Streaming;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Diffusion.Requests;
using HartsyInference.Diffusion.Models.Denoisers.DiTBlocks;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The FLUX.2 reference-edit pipeline with its DiT placed by <see cref="BlockStreamingScope"/>: the loop Open Vision Banana runs
/// (target plus reference tokens, two-pass CFG), streamed and resident, on the tiny checkpoint the diffusers parity fixture was written from.</summary>
/// <remarks>The CPU backend has no device to copy to, so the placement is planned on a wrapper with a stand-in upload cache that counts what it
/// is asked to hold, while the forward runs on the CPU backend itself. What is checked is the pipeline's side: the placement it asks for, that a streamed run reproduces the resident one exactly, and that nothing it
/// uploaded outlives the run. The real transfer and the real free-memory read are CUDA-only and are measured on the real-weight runs.</remarks>
public sealed class Flux2EditStreamingTests
{
    private static readonly string Dir = Path.Combine(AppContext.BaseDirectory, "Fixtures", "flux2_edit_tiny");
    private const int GridHeight = 2, GridWidth = 3, Steps = 3;
    private const float Guidance = 3.5f;

    [Fact]
    public void AStreamedEditIsBitIdenticalToTheResidentEdit()
    {
        using Fixture fixture = new();

        Run resident = fixture.Edit(LowVramMode.ForceOff);
        Assert.Equal(0, fixture.Pipeline.LastStreamedBlocks);
        Assert.Equal(0, fixture.Cache.Loads);

        Run streamed = fixture.Edit(LowVramMode.ForceOn);
        Assert.Equal(fixture.Transformer.BlockCount, fixture.Pipeline.LastStreamedBlocks);

        Assert.Equal(Steps, resident.Latents.Count);
        Assert.Equal(Steps, streamed.Latents.Count);
        for (int step = 0; step < Steps; step++)
            Assert.Equal(resident.Latents[step], streamed.Latents[step]);
        Assert.Equal(resident.Rgb, streamed.Rgb);
    }

    [Fact]
    public void EveryBlockLoadIsReleasedWhenAStreamedRunEnds()
    {
        using Fixture fixture = new();

        fixture.Edit(LowVramMode.ForceOn);

        // Two passes a step: every block is brought in for each forward.
        Assert.True(fixture.Cache.Loads >= fixture.Transformer.BlockCount, $"expected at least one load per block, got {fixture.Cache.Loads}");
        Assert.Equal(fixture.Cache.Loads, fixture.Cache.Releases);
        Assert.Empty(fixture.Cache.Held);
        // The hook is the scope's for the loop only, and the weights it placed are freed with it.
        Assert.Null(fixture.Transformer.BeforeBlockForward);
        Assert.All(fixture.Transformer.EnumerateWeights(), weight => Assert.Contains(weight, fixture.Backend.Freed));
    }

    [Fact]
    public void TheAutomaticPolicyKeepsADitThatFitsBesideItsActivationsAndStreamsOneThatDoesNot()
    {
        // Not kept between runs, so the second run is placed from an empty device like the first.
        using Fixture fixture = new(keepModels: false);
        long blocks = 0, widest = 0;
        for (int b = 0; b < fixture.Transformer.BlockCount; b++)
        {
            long bytes = fixture.Transformer.GetBlock(b).EstimatedWeightBytes;
            blocks += bytes;
            widest = Math.Max(widest, bytes);
        }
        long activations = Flux2EditPipeline.ActivationReserveBytes(fixture.TextTokens, 2 * GridHeight * GridWidth, Fixture.Tiny);
        long window = StreamingWindow.Bytes(fixture.Transformer, BlockStreamingOptions.DefaultPrefetchAhead);
        Assert.Equal((BlockStreamingOptions.DefaultPrefetchAhead + 2) * widest, window);

        // Exactly the blocks and the activations: resident, with no window charged.
        fixture.Backend.FreeBytes = blocks + activations;
        Run resident = fixture.Edit(LowVramMode.Auto);
        Assert.Equal(0, fixture.Pipeline.LastStreamedBlocks);

        // One byte short: blocks stream, and the window is now kept free too. The tiny DiT's window (four blocks at the widest size) is
        // larger than its three blocks, so no block fits beside it and all of them stream.
        Assert.True(window > blocks);
        fixture.Backend.FreeBytes = blocks + activations - 1;
        Run streamed = fixture.Edit(LowVramMode.Auto);
        Assert.Equal(fixture.Transformer.BlockCount, fixture.Pipeline.LastStreamedBlocks);
        Assert.Equal(resident.Rgb, streamed.Rgb);
    }

    [Fact]
    public void AResidentDitIsKeptForTheNextRunAndFreedBeforeANewPromptIsEncoded()
    {
        using Fixture fixture = new(keepModels: true);
        Tensor blockWeight = fixture.Transformer.GetBlock(0).EnumerateWeights().First();

        fixture.Edit(LowVramMode.Auto);
        Assert.DoesNotContain(blockWeight, fixture.Backend.Freed);
        // The second run reuses the placement: its free-memory read would now count the DiT as used, and must not turn it into a stream.
        fixture.Backend.FreeBytes = 0;
        fixture.Edit(LowVramMode.Auto);
        Assert.Equal(0, fixture.Pipeline.LastStreamedBlocks);
        Assert.DoesNotContain(blockWeight, fixture.Backend.Freed);

        // A prompt the cache does not hold needs the text encoder, which cannot sit beside the DiT. The fixture's encoder has no weights, so
        // the encode throws; the DiT must already be off the device by then.
        Assert.ThrowsAny<Exception>(() => fixture.Pipeline.Edit(new IrisZPrompt([1, 2, 3], 0), null, [], fixture.Request(cfg: 1f)));
        Assert.Contains(blockWeight, fixture.Backend.Freed);
    }

    [Fact]
    public void AFailedStreamedRunReleasesItsBlocksAndTheHook()
    {
        using Fixture fixture = new();

        // A cancelled run: the progress callback throws after the first step, with the stream open.
        Assert.Throws<OperationCanceledException>(() => fixture.Edit(LowVramMode.ForceOn, _ => throw new OperationCanceledException()));

        Assert.True(fixture.Cache.Loads > 0, "the first step streamed its blocks before the run was cancelled");
        Assert.Equal(fixture.Cache.Loads, fixture.Cache.Releases);
        Assert.Empty(fixture.Cache.Held);
        Assert.Null(fixture.Transformer.BeforeBlockForward);
        Assert.All(fixture.Transformer.EnumerateWeights(), weight => Assert.Contains(weight, fixture.Backend.Freed));
    }

    /// <summary>One run's per-step latents and its image.</summary>
    private sealed record Run(List<float[]> Latents, byte[] Rgb);

    private sealed class Fixture : IDisposable
    {
        // The F16 block loop has no CPU kernels; the loop reads the knob per forward, so the profile stays pushed for the fixture's life.
        private readonly IDisposable _knobs;
        private readonly CpuBackend _cpu = new();
        private readonly SafeTensorsLoader _weights = Load("weights.safetensors");
        private readonly SafeTensorsLoader _reference = Load("reference.safetensors");
        private readonly Tensor _bnMean = IrisZTestData.Filled(0f, IrisZTestData.Channels);
        private readonly Tensor _bnVar = IrisZTestData.Filled(1f, IrisZTestData.Channels);
        private readonly Tensor _cond, _uncond, _refTokens, _noise;

        public Fixture(bool keepModels = true)
        {
            _knobs = KnobProfile.Create("ovb-streaming").With(EngineKnobs.DitF16, false).With(EngineKnobs.KeepModels, keepModels).Push();
            Dictionary<string, Tensor> converted = new Flux2CheckpointConverter(IrisZTestData.Hidden, IrisZTestData.Mlp)
                .ConvertTransformer(_weights.GetAllTensors());
            Transformer = new Flux2Transformer(Tiny);
            Transformer.LoadWeights(converted);
            IrisZTestData.VaeWeights vaeWeights = new();
            VaeDecoder decoder = new(IrisZTestData.Vae);
            decoder.LoadWeights(vaeWeights);
            VaeEncoder encoder = new(IrisZTestData.Vae);
            encoder.LoadWeights(vaeWeights);
            _cond = _reference.GetTensor("cond");
            _uncond = _reference.GetTensor("uncond");
            _refTokens = _reference.GetTensor("ref_tokens");
            _noise = _reference.GetTensor("noise");
            IBackend placement = StreamingCpuBackend.Create(_cpu, Cache, out StreamingCpuBackend backend);
            Backend = backend;
            Pipeline = new Flux2EditPipeline(_cpu, new LlamaStyleEncoder(LlamaStyleEncoderConfig.Qwen3_4B), Transformer, decoder, encoder,
                _bnMean, _bnVar, Tiny, [9, 18, 27])
            {
                PlacementBackendOverride = placement,
            };
        }

        public static Flux2Config Tiny => IrisZTestData.Config(modalities: 0);

        public Flux2Transformer Transformer { get; }

        public Flux2EditPipeline Pipeline { get; }

        public StreamingCpuBackend Backend { get; }

        public CountingCache Cache { get; } = new();

        public long TextTokens => _cond.Shape[1];

        public TextToImageRequest Request(float cfg, Tensor? noise = null) => new()
        {
            Prompt = "",
            Width = GridWidth * 16,
            Height = GridHeight * 16,
            Steps = Steps,
            CfgScale = cfg,
            Seed = 1,
            InitialNoise = noise,
        };

        /// <summary>The fixture's edit (the target, one reference grid, CFG 3.5) under <paramref name="mode"/>.</summary>
        public Run Edit(LowVramMode mode, Action<GenerationProgress>? onStep = null)
        {
            Pipeline.StreamingMode = mode;
            List<float[]> latents = [];
            // The pipeline takes the noise it is handed, so each run gets its own copy.
            Tensor noise = new(_noise.Shape, DType.F32);
            _noise.AsReadOnlySpan<float>().CopyTo(noise.AsSpan<float>());
            TextToImageRequest request = Request(Guidance, noise);
            (byte[] rgb, _, _, _) = Pipeline.EditFromTokens(_cond, _uncond, [new ReferenceLatentTokens(_refTokens, GridHeight, GridWidth)], request,
                progress =>
                {
                    latents.Add(progress.Latent!.AsReadOnlySpan<float>().ToArray());
                    onStep?.Invoke(progress);
                });
            return new Run(latents, rgb);
        }

        public void Dispose()
        {
            Pipeline.Dispose();
            Transformer.Dispose();
            _bnMean.Dispose();
            _bnVar.Dispose();
            _cond.Dispose();
            _uncond.Dispose();
            _refTokens.Dispose();
            _noise.Dispose();
            _weights.Dispose();
            _reference.Dispose();
            _cpu.Dispose();
            _knobs.Dispose();
        }

        private static SafeTensorsLoader Load(string file)
        {
            SafeTensorsLoader loader = new();
            loader.Load(Path.Combine(Dir, file));
            return loader;
        }
    }

    /// <summary>The CPU backend with a streaming cache and a settable free-memory figure, so the placement has something to plan against.
    /// Every other call is forwarded; frees are recorded first. It serves the placement only: a dispatch proxy cannot carry the span
    /// arguments the forward's own calls take.</summary>
    public class StreamingCpuBackend : DispatchProxy
    {
        private IBackend? _inner;
        private IStreamingWeightCache? _cache;

        /// <summary>What <c>FreeMemoryBytes</c> reports; ample unless a test sets it.</summary>
        public long FreeBytes { get; set; } = 1L << 40;

        /// <summary>Every tensor passed to <c>FreeWeights</c>.</summary>
        public HashSet<Tensor> Freed { get; } = new(ReferenceEqualityComparer.Instance);

        public static IBackend Create(IBackend inner, IStreamingWeightCache cache, out StreamingCpuBackend backend)
        {
            IBackend proxy = DispatchProxy.Create<IBackend, StreamingCpuBackend>();
            backend = (StreamingCpuBackend)(object)proxy;
            backend._inner = inner;
            backend._cache = cache;
            return proxy;
        }

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args)
        {
            ArgumentNullException.ThrowIfNull(targetMethod);
            switch (targetMethod.Name)
            {
                case "get_StreamingCache":
                    return _cache;
                case "FreeMemoryBytes":
                    return FreeBytes;
                case "FreeWeights" when args is { Length: > 0 } && args[0] is IEnumerable<Tensor> weights:
                    List<Tensor> freed = weights.ToList();
                    foreach (Tensor weight in freed)
                        Freed.Add(weight);
                    args[0] = freed;
                    break;
            }
            try
            {
                return targetMethod.Invoke(_inner, args);
            }
            catch (TargetInvocationException wrapped) when (wrapped.InnerException is not null)
            {
                ExceptionDispatchInfo.Capture(wrapped.InnerException).Throw();
                throw;
            }
        }
    }

    /// <summary>A stand-in upload cache: an upload is immediate, and the tensors it holds are tracked until they are evicted.</summary>
    public sealed class CountingCache : IStreamingWeightCache
    {
        /// <summary>Block uploads begun.</summary>
        public int Loads { get; private set; }

        /// <summary>Block evictions issued.</summary>
        public int Releases { get; private set; }

        /// <summary>The tensors uploaded and not yet evicted.</summary>
        public HashSet<Tensor> Held { get; } = new(ReferenceEqualityComparer.Instance);

        public StreamingUploadToken BeginUploadAsync(IEnumerable<Tensor> weights)
        {
            Loads++;
            foreach (Tensor weight in weights)
                Held.Add(weight);
            return new StreamingUploadToken(1, this);
        }

        public void AwaitWeights(StreamingUploadToken token)
        {
        }

        public void EvictAsync(IEnumerable<Tensor> weights)
        {
            Releases++;
            foreach (Tensor weight in weights)
                Held.Remove(weight);
        }

        public long QueryAvailableWeightCacheBytes(long activationReserve) => long.MaxValue / 2;

        public void DrainAndReleasePool()
        {
        }
    }
}
