using HartsyInference.Core.Logging;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Denoisers.Diamond;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Worlds;
using HartsyInference.World.Pipelines;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.Engine.Services;

/// <summary>Interactive-world service: routes to a per-model pipeline by catalog id, caches it per checkpoint, and hands out sessions that drive it. <c>oasis</c> and <c>diamond</c> are fully wired. <c>sana-wm</c> renders each clip in one batch run whose components load one stage at a time (<see cref="SanaWmClipPipeline"/>). An id the service does not know is refused rather than loaded as Oasis. <c>hunyuan-gamecraft</c> has a real, code-complete checkpoint loader (<see cref="LoadHunyuanGameCraft"/> — see its remarks) but still fails fast with a clear, specific message today: it needs a VAE encoder no converter builds yet, so no session could ever succeed regardless of weights present. <c>matrix-game-2</c> and <c>matrix-game-3</c> are catalogued but not yet loadable here — each needs a multi-checkpoint loader (transformer + VAE + CLIP/T5 text encoder) this service does not build yet, and Matrix-Game 3.0 additionally has no image→latent encoder ported (<c>Wan22VaeEncoder</c> is decode-only today). Selecting any of those three fails fast with a clear message instead of silently mis-loading as Oasis.</summary>
public sealed class WorldService : IWorldService, IDisposable
{
    /// <summary>Aux key on <see cref="ModelSpec"/> that points at the model's VAE checkpoint (Oasis's ViT-VAE; Hunyuan-GameCraft's 3D causal VAE).</summary>
    public const string VaeAuxKey = WorldComponentResolver.VaeAuxKey;

    /// <summary>Aux key on <see cref="ModelSpec"/> that points at Hunyuan-GameCraft's Llava-Llama-3-8B text-encoder checkpoint.</summary>
    public const string LlavaAuxKey = WorldComponentResolver.LlavaAuxKey;

    /// <summary>Aux key on <see cref="ModelSpec"/> that points at Hunyuan-GameCraft's CLIP-L text-encoder checkpoint.</summary>
    public const string ClipAuxKey = WorldComponentResolver.ClipAuxKey;

    private readonly InferenceEngine _engine;
    private readonly Dictionary<string, LoadedWorld> _pipelines = new(StringComparer.OrdinalIgnoreCase);
    private readonly object _gate = new object();
    private readonly Action<ModelSpec>? _onLoad;
    private readonly WorldExecutionLease _executionLease = new();
    private readonly WorldPhaseLedger _runLedger = new();

    /// <summary>Creates the service bound to its owning engine.</summary>
    internal WorldService(InferenceEngine engine)
        : this(engine, null)
    {
    }

    /// <summary>Creates the service with a hook that runs immediately before a checkpoint is loaded; tests use it to count loads.</summary>
    internal WorldService(InferenceEngine engine, Action<ModelSpec>? onLoad)
    {
        _engine = engine;
        _onLoad = onLoad;
    }

    /// <inheritdoc/>
    public async Task RenderJitWorldAsync(JitWorldRequest request, Action<JitWorldOutput> publish,
        CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentNullException.ThrowIfNull(publish);
        cancel.ThrowIfCancellationRequested();
        using IDisposable lease = await _executionLease.AcquireAsync(cancel).ConfigureAwait(false);
        await Task.Run(() =>
        {
            JitWorldRenderer.Validate(request, cancel);
            JitWorldRenderer.Render(_engine.Backend, request, publish, _runLedger, cancel);
        }, cancel).ConfigureAwait(false);
    }

    /// <summary>Models held by the load cache. Each keeps its load phase owned until this service is disposed, so the count is the
    /// retained-cache figure, not a leak.</summary>
    internal int RetainedModelCount
    {
        get
        {
            lock (_gate)
            {
                return _pipelines.Count;
            }
        }
    }

    /// <summary>Runs waiting for the execution lease, not counting the run that holds it.</summary>
    internal int QueuedRuns => _executionLease.Queued;

    /// <summary>Whether a batch run holds the execution lease right now.</summary>
    internal bool RunInFlight => _executionLease.IsHeld;

    /// <summary>Resources the batch runs own and have not yet released. Zero between runs; anything else is a leak.</summary>
    internal WorldPhaseLedger RunLedger => _runLedger;

    /// <summary>Supplies an injected initial latent for each SANA-WM run (parity tests replay a recorded upstream <c>z0</c>);
    /// null draws and encodes one. The run's phase takes ownership of the returned tensor.</summary>
    internal Func<WorldPlan, Core.Tensors.Tensor?>? SanaWmInitialLatent { get; set; }

    /// <summary>Supplies recorded upstream tensors for each SANA-WM stream (parity tests replay a recorded seed latent and
    /// per-chunk noise); null draws and encodes them.</summary>
    internal Func<WorldPlan, SanaWmStreamInjection?>? SanaWmStreamInjection { get; set; }

    /// <summary>Opens a session that renders <paramref name="plan"/>'s clip with <paramref name="pipeline"/> in one run. Every run
    /// from this service queues behind the same execution lease.</summary>
    internal IWorldSession OpenOneShot(IOneShotClipPipeline pipeline, WorldPlan plan) =>
        new OneShotWorldSession(pipeline, plan, _executionLease, _runLedger);

    /// <summary>Opens a session that streams <paramref name="plan"/> chunk by chunk with <paramref name="pipeline"/>. A stream
    /// holds the same execution lease as a batch run for as long as it runs, so the two never share the device.</summary>
    internal IWorldSession OpenChunked(IChunkedWorldPipeline pipeline, WorldPlan plan) =>
        new ChunkedWorldSession(pipeline, plan, _executionLease, _runLedger);

    /// <inheritdoc/>
    public IWorldSession Open(ModelSpec spec, WorldRequest request)
    {
        ArgumentNullException.ThrowIfNull(spec);
        ArgumentNullException.ThrowIfNull(request);
        // Planning refuses an unsupported request before GetOrLoad touches a checkpoint.
        WorldPlan plan = WorldPlanResolver.Resolve(spec, request, _engine.BackendSelector);
        LoadedWorld loaded = GetOrLoad(spec);
        return loaded.OpenSession(plan);
    }

    /// <summary>Loads (or returns the cached) world pipeline for <paramref name="spec"/>, chosen by catalog id.</summary>
    private LoadedWorld GetOrLoad(ModelSpec spec)
    {
        string id = (spec.Catalog?.Id ?? spec.Requested).ToLowerInvariant();
        // An id outside the known set is refused here, before any checkpoint is touched, instead of loading as Oasis.
        WorldArchitecture architecture = WorldComponentResolver.ArchitectureOf(spec.Catalog?.Id ?? spec.Requested);
        if (spec.LocalPath is null)
        {
            throw new FileNotFoundException(
                $"No checkpoint found for world model '{spec.Requested}'. Supply its local path.");
        }
        lock (_gate)
        {
            // Every aux path participates in the cache key — two specs sharing a LocalPath but differing in, say,
            // GameCraft's llava-path/clip-path must not collide on a stale cached pipeline.
            string auxKey = string.Join(';', spec.Aux.OrderBy(kv => kv.Key, StringComparer.Ordinal).Select(kv => $"{kv.Key}={kv.Value}"));
            string key = $"{id}|{spec.LocalPath}|{auxKey}";
            if (_pipelines.TryGetValue(key, out LoadedWorld? cached))
            {
                return cached;
            }
            _onLoad?.Invoke(spec);
            LoadedWorld loaded = architecture switch
            {
                WorldArchitecture.Oasis => LoadOasis(spec),
                WorldArchitecture.Diamond => LoadDiamond(spec),
                WorldArchitecture.HunyuanGameCraft => LoadHunyuanGameCraft(spec),
                WorldArchitecture.SanaWm => LoadSanaWm(spec),
                WorldArchitecture.SanaWmStreaming => LoadSanaWmStreaming(spec),
                _ => throw new NotSupportedException($"The {architecture} architecture has no loader."),
            };
            _pipelines[key] = loaded;
            return loaded;
        }
    }

    /// <summary>Loads the Oasis DiT (spec local path) + its ViT-VAE (aux <see cref="VaeAuxKey"/>). The Oasis pipeline is a one-shot rollout over a full action plan, not a resumable step API — see <see cref="OasisWorldSession"/> for exactly what that means for a session.</summary>
    private LoadedWorld LoadOasis(ModelSpec spec)
    {
        WorldComponents components = WorldComponentResolver.Resolve(spec);
        return LoadInPhase("Oasis", spec, phase =>
        {
            (Dictionary<string, Core.Tensors.Tensor> ditWeights, SafeTensorsLoader ditLoader) =
                OasisCheckpointConverter.LoadAndConvert(components.Backbone);
            phase.Own(ditLoader);
            OasisDit dit = phase.Own(new OasisDit(new OasisDitConfig()));
            dit.LoadWeights(ditWeights);
            phase.OwnRelease("the DiT weight mapping", ditWeights.Clear);

            (Dictionary<string, Core.Tensors.Tensor> vaeWeights, SafeTensorsLoader vaeLoader) =
                OasisCheckpointConverter.LoadAndConvert(components.Vae ?? throw MissingComponent(components));
            phase.Own(vaeLoader);
            OasisVitVae vae = new OasisVitVae();
            vae.LoadWeights(vaeWeights);
            phase.OwnRelease("the VAE weight mapping", vaeWeights.Clear);

            // VaeDevice overlaps a finished frame's VAE decode with the next frame's denoise on the primary —
            // see OasisPipeline.Generate's overlapDecode path. Unset defaults VaeBackend to Backend (today's behavior).
            OasisPipeline pipeline = phase.Own(new OasisPipeline(_engine.Backend, dit, vae)
            {
                VaeBackend = _engine.EnsureBackend(_engine.Placement.VaeDevice),
            });
            return new LoadedWorld(phase, plan => new OasisWorldSession(pipeline, plan.Request));
        });
    }

    /// <summary>Loads DIAMOND's denoiser from the spec local path — a single checkpoint file, no aux paths. Genuinely per-frame interactive; see <see cref="DiamondWorldSession"/>.</summary>
    private LoadedWorld LoadDiamond(ModelSpec spec)
    {
        WorldComponents components = WorldComponentResolver.Resolve(spec);
        return LoadInPhase("DIAMOND", spec, phase =>
        {
            DiamondWorldPipeline pipeline = phase.Own(
                DiamondWorldPipeline.LoadFromPath(_engine.Backend, components.Backbone, DiamondConfig.Atari(4)));
            return new LoadedWorld(phase, plan => new DiamondWorldSession(pipeline, plan.Request));
        });
    }

    /// <summary>GameCraft's component loader. <see cref="WorldPlanResolver"/> refuses sessions before reaching
    /// this unverified checkpoint set while seed encoding or interactive generation is missing. Callers can still
    /// check companion paths independently through <see cref="WorldComponentResolver.Resolve"/>.</summary>
    private LoadedWorld LoadHunyuanGameCraft(ModelSpec spec)
    {
        WorldComponents components = WorldComponentResolver.Resolve(spec);
        return LoadInPhase("Hunyuan-GameCraft", spec, phase =>
        {
            HunyuanGameCraftPipeline pipeline = phase.Own(HunyuanGameCraftPipeline.LoadFromPath(
                _engine.Backend, components.Backbone, components.Vae ?? throw MissingComponent(components)));

            (Dictionary<string, Core.Tensors.Tensor> llavaWeights, IDisposable llavaLoader) =
                HunyuanGameCraftCheckpointConverter.LoadRaw(components.TextEncoder ?? throw MissingComponent(components));
            phase.Own(llavaLoader);
            LlamaStyleEncoder llava = phase.Own(new LlamaStyleEncoder(LlamaStyleEncoderConfig.Llama31_8B));
            llava.LoadWeights(llavaWeights);
            phase.OwnRelease("the Llava weight mapping", llavaWeights.Clear);

            (Dictionary<string, Core.Tensors.Tensor> clipWeights, IDisposable clipLoader) =
                HunyuanGameCraftCheckpointConverter.LoadRaw(components.ClipEncoder ?? throw MissingComponent(components));
            phase.Own(clipLoader);
            ClipTextEncoder clipL = new ClipTextEncoder(ClipTextEncoderConfig.SdxlClipL);
            clipL.LoadWeights(clipWeights, "text_model");
            phase.OwnRelease("the CLIP-L weight mapping", clipWeights.Clear);

            ClipTokenizer clipTokenizer = phase.Own(new ClipTokenizer());
            return new LoadedWorld(phase, plan => new HunyuanGameCraftWorldSession(pipeline, llava, clipL, clipTokenizer, plan.Request));
        });
    }

    /// <summary>Resolves SANA-WM's DiT, VAE, Gemma-2 text encoder and tokenizer files. Nothing is loaded here: every run loads
    /// its components one stage at a time, each in its own <see cref="WorldPhase"/> reporting to the run ledger, and releases
    /// each before the next (<see cref="SanaWmEngineComponents"/>), so the cache entry holds file paths only.</summary>
    private LoadedWorld LoadSanaWm(ModelSpec spec)
    {
        WorldComponents components = WorldComponentResolver.Resolve(spec);
        return LoadInPhase("SANA-WM", spec, phase => new LoadedWorld(phase, plan => OpenOneShot(
            new SanaWmClipPipeline(() => new SanaWmEngineComponents(_engine.Backend, components, _runLedger), SanaWmInitialLatent), plan)));
    }

    /// <summary>Resolves SANA-WM streaming's DiT, causal VAE, Gemma-2 text encoder and tokenizer files. As with the batch model
    /// nothing is loaded here: each stream loads its own components under its own phases and releases them when it ends
    /// (<see cref="SanaWmEngineComponents"/>), so the cache entry holds file paths only.</summary>
    private LoadedWorld LoadSanaWmStreaming(ModelSpec spec)
    {
        WorldComponents components = WorldComponentResolver.Resolve(spec);
        return LoadInPhase("SANA-WM streaming", spec, phase => new LoadedWorld(phase, plan => OpenChunked(
            new SanaWmStreamPipeline(() => new SanaWmEngineComponents(_engine.Backend, components, _runLedger), SanaWmStreamInjection),
            plan)));
    }

    /// <summary>Runs one model load under a fresh <see cref="WorldPhase"/>. A load that throws releases everything it acquired
    /// before the exception leaves; a load that returns hands the phase to the cache entry it built.</summary>
    internal static T LoadInPhase<T>(string displayName, ModelSpec spec, Func<WorldPhase, T> load)
    {
        WorldPhase phase = new WorldPhase($"load {displayName}");
        bool committed = false;
        try
        {
            T loaded = load(phase);
            committed = true;
            return loaded;
        }
        catch (Exception ex)
        {
            Logs.Error($"Failed to load the {displayName} world model from {spec.LocalPath}", ex);
            throw;
        }
        finally
        {
            if (!committed)
            {
                phase.Release();
            }
        }
    }

    /// <summary>The resolver names every component an architecture needs, so a null here is a broken resolver, not a bad request.</summary>
    private static InvalidOperationException MissingComponent(WorldComponents components) =>
        new InvalidOperationException($"The {components.Architecture} resolution carries no path for a component it needs.");

    /// <inheritdoc/>
    public void Dispose()
    {
        lock (_gate)
        {
            foreach (LoadedWorld loaded in _pipelines.Values)
            {
                loaded.Dispose();
            }
            _pipelines.Clear();
        }
    }

    /// <summary>A loaded world pipeline plus its session factory. The cache entry owns the load phase that built it, so disposing
    /// the entry releases the pipeline and every loader it depends on, pipeline first.</summary>
    private sealed class LoadedWorld : IDisposable
    {
        private readonly WorldPhase _phase;
        private readonly Func<WorldPlan, IWorldSession> _openSession;

        /// <summary>Takes ownership of <paramref name="phase"/>, which holds the pipeline and the loaders it depends on.</summary>
        public LoadedWorld(WorldPhase phase, Func<WorldPlan, IWorldSession> openSession)
        {
            ArgumentNullException.ThrowIfNull(phase);
            ArgumentNullException.ThrowIfNull(openSession);
            _phase = phase;
            _openSession = openSession;
        }

        /// <summary>Opens a new session over the loaded pipeline for a resolved plan.</summary>
        public IWorldSession OpenSession(WorldPlan plan) => _openSession(plan);

        /// <inheritdoc/>
        public void Dispose() => _phase.Release();
    }
}
