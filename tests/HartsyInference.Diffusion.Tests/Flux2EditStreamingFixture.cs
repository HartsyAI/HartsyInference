using System.Reflection;
using System.Runtime.ExceptionServices;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Denoisers.DiTBlocks;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Diffusion.Requests;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.Diffusion.Tests;

/// <summary>A <see cref="Flux2EditPipeline"/> on the CPU backend whose DiT placement is planned on <see cref="StreamingCpuBackend"/>, for the
/// streaming tests. Two models: the tiny checkpoint the diffusers parity fixture was written from (one double and two single blocks), and a
/// synthetic one with random weights, two double and four single blocks, deep enough for a forward to prefetch, hold and evict
/// different blocks at once.</summary>
public sealed class Flux2EditStreamingFixture : IDisposable
{
    public const int GridHeight = 2, GridWidth = 3, Steps = 3;
    public const float Guidance = 3.5f;

    /// <summary>Forwards of one edit: two CFG passes a step.</summary>
    public const int Forwards = 2 * Steps;

    private static readonly string Dir = Path.Combine(AppContext.BaseDirectory, "Fixtures", "flux2_edit_tiny");

    // The F16 block loop has no CPU kernels; the loop reads the knob per forward, so the profile stays pushed for the fixture's life.
    private readonly IDisposable _knobs;
    private readonly CpuBackend _cpu = new();
    private readonly List<IDisposable> _owned = [];
    private readonly Tensor _bnMean = IrisZTestData.Filled(0f, IrisZTestData.Channels);
    private readonly Tensor _bnVar = IrisZTestData.Filled(1f, IrisZTestData.Channels);
    private readonly Tensor _cond, _uncond, _refTokens, _noise;

    /// <param name="keepModels">The <c>vram.keepModels</c> value the fixture runs under.</param>
    /// <param name="deep">True for the synthetic six-block model; false for the parity fixture's three-block one.</param>
    public Flux2EditStreamingFixture(bool keepModels = true, bool deep = false)
    {
        _knobs = KnobProfile.Create("ovb-streaming").With(EngineKnobs.DitF16, false).With(EngineKnobs.KeepModels, keepModels).Push();
        Config = deep ? Tiny with { Depth = 2, DepthSingleBlocks = 4 } : Tiny;
        Dictionary<string, Tensor> converted;
        if (deep)
        {
            Random rng = new(11);
            converted = new Flux2CheckpointConverter(IrisZTestData.Hidden, IrisZTestData.Mlp).ConvertTransformer(RandomCheckpoint(rng, Config));
            _cond = IrisZTestData.Random(rng, 1, 4, IrisZTestData.Context);
            _uncond = IrisZTestData.Random(rng, 1, 4, IrisZTestData.Context);
            _refTokens = IrisZTestData.Random(rng, 1, GridHeight * GridWidth, IrisZTestData.Channels);
            _noise = IrisZTestData.Random(rng, 1, IrisZTestData.Channels, GridHeight, GridWidth);
        }
        else
        {
            SafeTensorsLoader weights = Load("weights.safetensors");
            SafeTensorsLoader reference = Load("reference.safetensors");
            _owned.Add(weights);
            _owned.Add(reference);
            converted = new Flux2CheckpointConverter(IrisZTestData.Hidden, IrisZTestData.Mlp).ConvertTransformer(weights.GetAllTensors());
            _cond = reference.GetTensor("cond");
            _uncond = reference.GetTensor("uncond");
            _refTokens = reference.GetTensor("ref_tokens");
            _noise = reference.GetTensor("noise");
        }
        Transformer = new Flux2Transformer(Config);
        Transformer.LoadWeights(converted);
        IrisZTestData.VaeWeights vaeWeights = new();
        VaeDecoder decoder = new(IrisZTestData.Vae);
        decoder.LoadWeights(vaeWeights);
        VaeEncoder encoder = new(IrisZTestData.Vae);
        encoder.LoadWeights(vaeWeights);
        IBackend placement = StreamingCpuBackend.Create(_cpu, Cache, out StreamingCpuBackend backend);
        Backend = backend;
        Pipeline = new Flux2EditPipeline(_cpu, new LlamaStyleEncoder(LlamaStyleEncoderConfig.Qwen3_4B), Transformer, decoder, encoder,
            _bnMean, _bnVar, Config, [9, 18, 27])
        {
            PlacementBackendOverride = placement,
        };
    }

    public static Flux2Config Tiny => IrisZTestData.Config(modalities: 0);

    public Flux2Config Config { get; }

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
        foreach (IDisposable owned in _owned) owned.Dispose();
        _cpu.Dispose();
        _knobs.Dispose();
    }

    private static SafeTensorsLoader Load(string file)
    {
        SafeTensorsLoader loader = new();
        loader.Load(Path.Combine(Dir, file));
        return loader;
    }

    /// <summary>A random checkpoint in BFL key names for <paramref name="config"/>, as <see cref="IrisZTestData.Converted"/> builds for the
    /// three-block model.</summary>
    private static Dictionary<string, Tensor> RandomCheckpoint(Random rng, Flux2Config config)
    {
        const int hidden = IrisZTestData.Hidden, mlp = IrisZTestData.Mlp;
        Dictionary<string, Tensor> bfl = new(StringComparer.Ordinal)
        {
            ["img_in.weight"] = IrisZTestData.Random(rng, hidden, IrisZTestData.Channels),
            ["txt_in.weight"] = IrisZTestData.Random(rng, hidden, IrisZTestData.Context),
            ["time_in.in_layer.weight"] = IrisZTestData.Random(rng, hidden, 256),
            ["time_in.out_layer.weight"] = IrisZTestData.Random(rng, hidden, hidden),
            ["double_stream_modulation_img.lin.weight"] = IrisZTestData.Random(rng, 6 * hidden, hidden),
            ["double_stream_modulation_txt.lin.weight"] = IrisZTestData.Random(rng, 6 * hidden, hidden),
            ["single_stream_modulation.lin.weight"] = IrisZTestData.Random(rng, 3 * hidden, hidden),
            ["final_layer.adaLN_modulation.1.weight"] = IrisZTestData.Random(rng, 2 * hidden, hidden),
            ["final_layer.linear.weight"] = IrisZTestData.Random(rng, IrisZTestData.Channels, hidden),
        };
        for (int block = 0; block < config.Depth; block++)
        {
            foreach (string stream in new[] { "img", "txt" })
            {
                bfl[$"double_blocks.{block}.{stream}_attn.qkv.weight"] = IrisZTestData.Random(rng, 3 * hidden, hidden);
                bfl[$"double_blocks.{block}.{stream}_attn.proj.weight"] = IrisZTestData.Random(rng, hidden, hidden);
                bfl[$"double_blocks.{block}.{stream}_attn.norm.query_norm.scale"] = Scale(rng, config.HeadDim);
                bfl[$"double_blocks.{block}.{stream}_attn.norm.key_norm.scale"] = Scale(rng, config.HeadDim);
                bfl[$"double_blocks.{block}.{stream}_mlp.0.weight"] = IrisZTestData.Random(rng, 2 * mlp, hidden);
                bfl[$"double_blocks.{block}.{stream}_mlp.2.weight"] = IrisZTestData.Random(rng, hidden, mlp);
            }
        }
        for (int block = 0; block < config.DepthSingleBlocks; block++)
        {
            bfl[$"single_blocks.{block}.linear1.weight"] = IrisZTestData.Random(rng, 3 * hidden + 2 * mlp, hidden);
            bfl[$"single_blocks.{block}.linear2.weight"] = IrisZTestData.Random(rng, hidden, hidden + mlp);
            bfl[$"single_blocks.{block}.norm.query_norm.scale"] = Scale(rng, config.HeadDim);
            bfl[$"single_blocks.{block}.norm.key_norm.scale"] = Scale(rng, config.HeadDim);
        }
        return bfl;
    }

    private static Tensor Scale(Random rng, int length)
    {
        Tensor tensor = new(new TensorShape(length), DType.F32);
        Span<float> values = tensor.AsSpan<float>();
        for (int i = 0; i < values.Length; i++) values[i] = (float)(0.5 + rng.NextDouble());
        return tensor;
    }

    /// <summary>One run's per-step latents and its image.</summary>
    public sealed record Run(List<float[]> Latents, byte[] Rgb);

    /// <summary>The CPU backend with a streaming cache and a settable free-memory figure, so the placement has something to plan against.
    /// Every other call is forwarded; frees are recorded first. It serves the placement only: a dispatch proxy cannot carry the span
    /// arguments the forward's own calls take.</summary>
    public class StreamingCpuBackend : DispatchProxy
    {
        private IBackend? _inner;
        private IStreamingWeightCache? _cache;
        private int _preloads;

        /// <summary>What <c>FreeMemoryBytes</c> reports; ample unless a test sets it.</summary>
        public long FreeBytes { get; set; } = 1L << 40;

        /// <summary>Every tensor passed to <c>FreeWeights</c>.</summary>
        public HashSet<Tensor> Freed { get; } = new(ReferenceEqualityComparer.Instance);

        /// <summary>Calls to <c>FreeWeights</c> that named at least one tensor.</summary>
        public int FreeCalls { get; private set; }

        /// <summary>The 1-based <c>PreloadWeights</c> call that throws, as a device that runs out of memory mid-upload would; null for none.</summary>
        public int? FailOnPreload { get; set; }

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
                case "PreloadWeights" when ++_preloads == FailOnPreload:
                    throw new InvalidOperationException("out of device memory");
                case "FreeWeights" when args is { Length: > 0 } && args[0] is IEnumerable<Tensor> weights:
                    List<Tensor> freed = weights.ToList();
                    foreach (Tensor weight in freed)
                        Freed.Add(weight);
                    if (freed.Count > 0) FreeCalls++;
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

    /// <summary>A stand-in upload cache: an upload is immediate, and the tensors it holds are tracked until they are evicted. An upload
    /// counts as in flight from its begin until the controller awaits it, as on a device.</summary>
    public sealed class CountingCache : IStreamingWeightCache
    {
        private int _calls;

        /// <summary>Block uploads begun.</summary>
        public int Loads { get; private set; }

        /// <summary>Block evictions issued.</summary>
        public int Releases { get; private set; }

        /// <summary>Uploads begun and not yet awaited.</summary>
        public int InFlight { get; private set; }

        /// <summary><see cref="InFlight"/> at the moment <see cref="FailOnLoad"/> threw.</summary>
        public int InFlightAtFailure { get; private set; }

        /// <summary>The 1-based upload call that throws; null for none.</summary>
        public int? FailOnLoad { get; set; }

        /// <summary>The tensors uploaded and not yet evicted.</summary>
        public HashSet<Tensor> Held { get; } = new(ReferenceEqualityComparer.Instance);

        public StreamingUploadToken BeginUploadAsync(IEnumerable<Tensor> weights)
        {
            if (++_calls == FailOnLoad)
            {
                InFlightAtFailure = InFlight;
                throw new InvalidOperationException("out of device memory");
            }
            Loads++;
            InFlight++;
            foreach (Tensor weight in weights)
                Held.Add(weight);
            return new StreamingUploadToken(1, this);
        }

        public void AwaitWeights(StreamingUploadToken token)
        {
            if (!token.IsEmpty) InFlight--;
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
