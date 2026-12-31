using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Engine.Features;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Runtime;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Engine.Catalog;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Planning;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.Engine.Variants;
using HartsyInference.ModelAssets.Registry;
using HartsyInference.Core.Memory.Host;

namespace HartsyInference.Engine;

/// <summary>The single in-process entry point for running inference: owns the compute backend, the caches of loaded
/// pipelines, and the typed per-capability services. A consumer (CLI, HTTP API, SwarmUI, direct library use)
/// constructs one, calls the service it needs (<see cref="Images"/>, <see cref="Text"/>, …), and disposes it.
/// Progress flows through each service's <c>IProgress</c>/stream; results are returned as typed records.</summary>
public sealed class InferenceEngine : IInferenceEngine
{
    /// <summary>How long a release waits for an in-flight audio generation before dropping its pipelines anyway.</summary>
    private const int AudioUnloadWaitSeconds = 120;

    /// <summary>How long a release waits, after the audio unload, for the jobs still on its devices: a free then skips
    /// the device release, and a teardown stops the job at its next op and waits as long again.</summary>
    internal TimeSpan DeviceReleaseWait { get; set; } = TimeSpan.FromSeconds(120);

    /// <summary>How long a model switch or memory release waits for a request to finish with a pipeline before failing by name.</summary>
    internal TimeSpan PipelineLeaseWait { get; set; } = TimeSpan.FromMinutes(10);

    /// <summary>What the registered recipes declare about each family, without loading weights.</summary>
    public IRecipeCatalog Recipes { get; } = new RecipeCatalog();

    private readonly Dictionary<string, CachedImage> _recipePipelines = new(FileSystemPathIdentity.Comparer);
    private readonly Dictionary<string, IVideoRecipePipeline> _videoRecipePipelines = new(FileSystemPathIdentity.Comparer);
    private readonly object _pipelineCacheLock = new();
    // One miss at a time chooses victims, builds and publishes, so no choice is made from a cache another miss is about to change.
    private readonly SemaphoreSlim _constructionGate = new(1, 1);
    private const string ConstructionTurnKey = "construction-turn";
    // Set under the cache lock. A busy construction or device gate defers the sweep to another safe boundary.
    private volatile bool _pendingGenerationSweep;
    private readonly Dictionary<string, int> _pipelineLeases = new(FileSystemPathIdentity.Comparer);
    // Explicit keep survives automatic eviction until the caller frees memory or disposes the engine.
    private readonly HashSet<string> _keptPipelines = new(FileSystemPathIdentity.Comparer);
    // Device bytes each cached pipeline held once built, measured under the device gate. Guarded by _pipelineCacheLock.
    private readonly Dictionary<string, long> _residentBytes = new(FileSystemPathIdentity.Comparer);
    private string _backendSelector;
    private IBackend? _backend;
    private readonly EngineOptions? _options;
    private long _diagnosticSequence;
    private int _diagnosticsFailed;

    /// <summary>Engine-wide resource restrictions applied to every supported planner.</summary>
    internal MemoryPolicy? MemoryPolicy { get; }

    /// <summary>Hold from decision setup through scoring, or from cache release through backend teardown.</summary>
    internal SemaphoreSlim DecisionExecution { get; } = new(1, 1);

    private CancellationTokenSource? _decisionShutdown = new();
    // Guarded by _pipelineCacheLock. Cover the gaps before a lease starts and after its count falls
    // to zero, including a construction, a failed open and a last user's device cleanup.
    private int _recipeOperations;
    private bool _resettingRecipes;
    private bool _freeingMemory;
    private TaskCompletionSource? _recipeDrain;

    /// <summary>Reject work admitted during a backend change or after final disposal.</summary>
    internal void CheckDecisionAdmission()
    {
        CancellationTokenSource? shutdown = Volatile.Read(ref _decisionShutdown);
        ObjectDisposedException.ThrowIf(shutdown is null, this);
        shutdown.Token.ThrowIfCancellationRequested();
    }

    /// <summary>False after an observer failure or when diagnostics were not requested.</summary>
    internal bool DiagnosticsEnabled => _options?.Diagnostics is not null && _diagnosticsFailed == 0;

    /// <summary>The stream filter installed for <paramref name="request"/>, or null for plain text streaming.</summary>
    internal Services.ITextStreamFilter? CreateTextStreamFilter(Services.TextStreamFilterContext context)
        => _options?.TextStreamFilterFactory?.Invoke(context);

    /// <summary>Begins a correlated request only when an observer is active.</summary>
    internal long StartDiagnostics()
    {
        if (!DiagnosticsEnabled) return 0;
        long id = Interlocked.Increment(ref _diagnosticSequence);
        ReportDiagnostic(id, Diagnostics.InferenceDiagnosticKind.RequestStarted);
        return id;
    }

    /// <summary>Reports optional diagnostics without allowing observer failures to alter inference.</summary>
    internal void ReportDiagnostic(long id, Diagnostics.InferenceDiagnosticKind kind, int count = 0, IBackend? backend = null)
    {
        if (id == 0 || !DiagnosticsEnabled) return;
        try
        {
            if (backend is not null) _options!.Diagnostics!.OnBackendReady(id, backend);
            Diagnostics.InferenceDiagnosticEvent diagnostic = new(id, kind, System.Diagnostics.Stopwatch.GetTimestamp(), count);
            _options!.Diagnostics!.OnEvent(in diagnostic);
        }
        catch (Exception ex)
        {
            if (Interlocked.Exchange(ref _diagnosticsFailed, 1) == 0)
                Logs.Warning($"Generation diagnostics disabled: {ex.GetType().Name}.");
        }
    }

    private readonly Lazy<Audio.AudioRuntime> _audioRuntime;
    private PlacementConfig _placement = PlacementConfig.Single;

    /// <summary>Placement-resolved SECONDARY backends (text-encoder device, shard stages), keyed by canonical
    /// selector. The primary stays in <see cref="_backend"/>; this pool only fills when a placement names other
    /// devices, so single-device engines never pay for it.</summary>
    private readonly Dictionary<string, IBackend> _placementBackends = new(StringComparer.OrdinalIgnoreCase);

    private readonly Lazy<ImagesService> _images;
    private readonly Lazy<VideoService> _video;
    private readonly Lazy<MemoryEstimationService> _memoryEstimation;
    private readonly Lazy<TextService> _text;
    private readonly Lazy<MusicService> _music;
    private readonly Lazy<SpeechService> _speech;
    private readonly Lazy<TranscribeService> _transcribe;
    private readonly Lazy<VoiceConversionService> _voiceConversion;
    private readonly Lazy<FxService> _fx;
    private readonly Lazy<ModelPrefetchService> _modelPrefetch;
    private readonly Lazy<VisionService> _vision;
    private readonly Lazy<RestoreService> _restore;
    private readonly Lazy<MeshService> _mesh;
    private readonly Lazy<MeshPlanningService> _meshPlanning;
    private readonly Lazy<MeshPreparationService> _meshPreparation;
    private readonly Lazy<WorldService> _world;
    private readonly Lazy<EmbeddingService> _embeddings;
    private readonly Lazy<DecisionService> _decisions;
    private readonly Lazy<SignalService> _signals;
    private readonly Lazy<LiveMusicService> _liveMusic;

    /// <summary>Creates an engine that lazily constructs the backend named by <paramref name="backendSelector"/>
    /// (<c>auto</c>/<c>cpu</c>/<c>cuda</c>/<c>vulkan</c>, optionally with a <c>:{ordinal}</c> device suffix) on first use.</summary>
    public InferenceEngine(string backendSelector = "auto", EngineOptions? options = null)
    {
        _options = options;
        MemoryPolicy = options?.Memory is null ? null : MemoryPolicy.Resolve(options.Memory, null);
        RequestedBackend = backendSelector;
        _backendSelector = MemoryDevices.Primary(backendSelector, MemoryPolicy);
        _placement = options?.Placement ?? PlacementConfig.Single;
        PlacementPlanner.ValidatePlacement(_placement);
        if (MemoryPolicy is not null && !_placement.IsSingle)
            MemoryDevices.ValidatePlacement(MemoryPolicy, _backendSelector, _placement);
        _audioRuntime = new Lazy<Audio.AudioRuntime>(() => new Audio.AudioRuntime(MemoryPolicy)
        {
            OtherPipelinesResident = HasCachedPipelines,
            AdmissionProbe = () => HostMemoryProbe(),
        });
        _images = new Lazy<ImagesService>(() => new ImagesService(this));
        _video = new Lazy<VideoService>(() => new VideoService(this));
        _memoryEstimation = new Lazy<MemoryEstimationService>(() => new MemoryEstimationService(this));
        _text = new Lazy<TextService>(() => new TextService(this));
        _music = new Lazy<MusicService>(() => new MusicService(this));
        _speech = new Lazy<SpeechService>(() => new SpeechService(this));
        _transcribe = new Lazy<TranscribeService>(() => new TranscribeService(this));
        _voiceConversion = new Lazy<VoiceConversionService>(() => new VoiceConversionService(this));
        _fx = new Lazy<FxService>(() => new FxService(this));
        _modelPrefetch = new Lazy<ModelPrefetchService>(() => new ModelPrefetchService(this));
        _vision = new Lazy<VisionService>(() => new VisionService(this));
        _restore = new Lazy<RestoreService>(() => new RestoreService(this));
        _mesh = new Lazy<MeshService>(() => new MeshService(this));
        _meshPreparation = new Lazy<MeshPreparationService>(() => new MeshPreparationService(this));
        _meshPlanning = new Lazy<MeshPlanningService>(() => new MeshPlanningService(_memoryEstimation.Value, MeshAssets));
        _world = new Lazy<WorldService>(() => new WorldService(this));
        _embeddings = new Lazy<EmbeddingService>(() => new EmbeddingService(this));
        _decisions = new Lazy<DecisionService>(() => new DecisionService(this));
        _signals = new Lazy<SignalService>(() => new SignalService(this));
        _liveMusic = new Lazy<LiveMusicService>(() => new LiveMusicService(this));
    }

    /// <summary>Creates an engine on a specific device, for hosts that carry the backend name and the GPU id as separate settings.</summary>
    /// <remarks>Equivalent to passing <c>"cuda:1"</c> to the single-argument constructor; ordinal 0 composes back to the plain selector, so
    /// the default path is byte-identical to what callers passed before device selection existed.</remarks>
    public InferenceEngine(string backendSelector, int deviceOrdinal, EngineOptions? options = null)
        : this(options?.Memory is not null && deviceOrdinal == 0 && BackendFactory.Kind(backendSelector) is "cuda" or "vulkan" or "auto"
            ? $"{BackendFactory.Kind(backendSelector)}:0"
            : BackendFactory.WithOrdinal(backendSelector, deviceOrdinal), options)
    {
    }

    /// <summary>Creates an engine over a backend the caller built, which the engine then owns.</summary>
    internal InferenceEngine(IBackend backend, string backendSelector, EngineOptions? options = null)
        : this(backendSelector, options)
    {
        ArgumentNullException.ThrowIfNull(backend);
        if (MemoryPolicy is not null) MemoryDevices.ValidateBackend(backend, MemoryPolicy);
        _backend = backend;
    }

    /// <inheritdoc/>
    public string BackendSelector => _backendSelector;

    /// <summary>A bare Vulkan selector ranks devices. Check the selected ordinal for a recipe or its preview.
    /// Keep an automatic CPU selection identifiable so a request can prohibit that fallback.</summary>
    internal string PlacementSelector
    {
        get
        {
            if (BackendFactory.HasExplicitOrdinal(_backendSelector)) return _backendSelector;
            bool ranked = _backend?.Device.IsVulkan ?? BackendFactory.Resolve(_backendSelector) == "vulkan";
            return ranked ? EnsureBackend().Device.ToString() : _backendSelector;
        }
    }

    /// <summary>Whether a device-specific constraint applies. Resolves Auto only when requested, without opening a backend.</summary>
    internal bool PrimaryIsGpu => _backend?.Device.IsGpu ?? BackendFactory.IsDeviceKind(BackendFactory.Resolve(_backendSelector));

    /// <summary>Validate a fixed primary before resolving a VRAM policy, probing features or opening a backend.</summary>
    internal MemoryPolicy ResolvePrimaryMemory(MemoryPolicy? request)
    {
        MemoryPolicy policy = MemoryPolicy.Resolve(MemoryPolicy, request);
        MemoryDevices.ValidatePrimary(_backendSelector, policy, _backend, BackendFactory.Resolve, Vulkan.VulkanContext.RankedOrdinal);
        return policy;
    }

    /// <summary>Original selector before an allow-list selected the initial device. Only an explicit ordinal pins it.</summary>
    internal string RequestedBackend { get; private set; }

    /// <summary>The device ordinal this engine's selector ASKED for; 0 unless the selector carries a suffix.</summary>
    /// <remarks>A property of the string, not of the hardware, and it does not query anything. When no ordinal was
    /// written the backend picks its own device and this still reads 0, which on Vulkan need not be the device in use.
    /// <see cref="DeviceKey"/> is the one to key or log.</remarks>
    public int DeviceOrdinal => BackendFactory.ParseOrdinal(_backendSelector);

    /// <summary>Identity of the physical device this engine is actually running on, for logging and for telling two
    /// engines that share a GPU apart from two engines on separate GPUs.</summary>
    /// <remarks>Forces the backend to exist, since nothing can honestly answer this before a device is chosen. Read it
    /// at startup, where paying for construction is the point, rather than on a request path.</remarks>
    public string DeviceKey => EnsureBackend().DeviceKey;

    /// <inheritdoc/>
    public string BackendDescription => BackendFactory.Describe(_backendSelector);

    /// <inheritdoc/>
    public bool IsSupported(Modality modality) => Modalities.All.Contains(modality);

    /// <inheritdoc/>
    public IReadOnlyCollection<string> LoadedPipelineKeys
    {
        get
        {
            lock (_pipelineCacheLock)
            {
                return [.. _recipePipelines.Keys, .. _videoRecipePipelines.Keys];
            }
        }
    }

    /// <inheritdoc/>
    public IImagesService Images => _images.Value;

    /// <inheritdoc/>
    public IVideoService Video => _video.Value;

    /// <inheritdoc/>
    public IVideoPlanningService VideoPlanning => _video.Value;

    /// <inheritdoc/>
    public IDuoConversationService DuoConversations => new DuoConversationService(this);

    /// <inheritdoc/>
    public IMemoryEstimationService MemoryEstimation => _memoryEstimation.Value;

    /// <inheritdoc/>
    public ITextService Text => _text.Value;

    /// <inheritdoc/>
    public IMusicService Music => _music.Value;

    internal MusicService MusicInternal => _music.Value;

    /// <inheritdoc/>
    public IScoreService Score { get; } = new ScoreService();

    /// <inheritdoc/>
    public ISpeechService Speech => _speech.Value;

    internal SpeechService SpeechInternal => _speech.Value;

    /// <inheritdoc/>
    public ITranscribeService Transcribe => _transcribe.Value;

    /// <summary>The concrete transcription service, for engine-internal steps that need more than <see cref="ITranscribeService"/>.</summary>
    internal TranscribeService TranscribeInternal => _transcribe.Value;

    /// <inheritdoc/>
    public IVoiceConversionService VoiceConversion => _voiceConversion.Value;

    /// <inheritdoc/>
    public IFxService Fx => _fx.Value;

    /// <summary>The concrete audio-effects service, for engine-internal steps that need more than <see cref="IFxService"/>.</summary>
    internal FxService FxInternal => _fx.Value;

    /// <inheritdoc/>
    public IModelPrefetchService ModelPrefetch => _modelPrefetch.Value;

    /// <inheritdoc/>
    public IVisionService Vision => _vision.Value;

    /// <summary>The same vision service as <see cref="Vision"/>, concretely typed: the image post steps call its
    /// synchronous helpers directly, which keeps the annotator weight caches single-copy across modalities.</summary>
    internal Services.VisionService VisionInternal => _vision.Value;

    /// <summary>Video/image restoration (SeedVR2).</summary>
    public IRestoreService Restore => _restore.Value;

    /// <inheritdoc/>
    public IMeshService Mesh => _mesh.Value;

    /// <inheritdoc/>
    public IMeshPlanningService MeshPlanning => _meshPlanning.Value;

    /// <inheritdoc/>
    public IMeshAssetService MeshAssets { get; } = new MeshAssetService();

    /// <inheritdoc/>
    public IMeshPreparationService MeshPreparation => _meshPreparation.Value;

    /// <inheritdoc/>
    public IMeshConversionService MeshConversion { get; } = new MeshConversionService();

    /// <inheritdoc/>
    public IMeshOperationService MeshOperations { get; } = new MeshOperationService();

    /// <inheritdoc/>
    public IMeshThumbnailService MeshThumbnails { get; } = new MeshThumbnailService();

    /// <inheritdoc/>
    public IMeshLifecycleService MeshLifecycle => _mesh.Value;

    internal MeshPreparationService MeshPreparationInternal => _meshPreparation.Value;

    /// <summary>The preparation service when it exists; listing or freeing memory does not create it.</summary>
    internal MeshPreparationService? MeshPreparationIfCreated => _meshPreparation.IsValueCreated ? _meshPreparation.Value : null;

    /// <inheritdoc/>
    public IWorldService World => _world.Value;

    /// <inheritdoc/>
    public IEmbeddingService Embeddings => _embeddings.Value;

    /// <inheritdoc/>
    public IDecisionService Decisions => _decisions.Value;

    /// <inheritdoc/>
    public ISignalService Signals => _signals.Value;

    /// <inheritdoc/>
    public ILiveMusicService LiveMusic => _liveMusic.Value;

    internal LiveMusicService LiveMusicInternal => _liveMusic.Value;

    /// <inheritdoc/>
    public void SetBackend(string selector)
    {
        ArgumentNullException.ThrowIfNull(selector);
        ResetLoaded(selector: selector);
    }

    /// <summary>This engine's multi-device placement. <see cref="PlacementConfig.Single"/> unless configured.</summary>
    public PlacementConfig Placement => _placement;

    /// <summary>The options this engine was built with, or the defaults when none were given. Services read the per-model sizing they need (the KV pool budget) from here.</summary>
    internal EngineOptions Options => _options ?? DefaultOptions;

    private static readonly EngineOptions DefaultOptions = new();

    /// <summary>The server's shared device queue. With continuous batching on, every GPU round of a scheduled LLM request runs through it, so LLM rounds and image work
    /// never overlap on a device. Unset, rounds run directly, as they do when the engine is used alone (the CLI and the tests).</summary>
    public Func<Action, Task>? GpuRoundGate { get; set; }

    /// <summary>The server's shared queue for a whole pipeline request, one the scheduler did not admit. Unlike <see cref="GpuRoundGate"/>, this one is bounded: a
    /// request that finds the queue full is refused with <see cref="QueueFullException"/>, as an HTTP request is.</summary>
    public Func<Action, Task>? PipelineGate { get; set; }

    /// <summary>Replaces the placement and drops loaded pipelines (their weights live on the old devices).
    /// The all-defaults config restores exact single-device behavior.</summary>
    /// <exception cref="RecipeInUseException">An image or video pipeline is in use. The engine keeps the original placement.</exception>
    public void SetPlacement(PlacementConfig placement)
    {
        ArgumentNullException.ThrowIfNull(placement);
        PlacementPlanner.ValidatePlacement(placement);
        ResetLoaded(placement: placement);
    }

    /// <summary>The compute backend, constructed on first use. Used by the typed services that drive pipelines directly
    /// (the recipe registry) rather than through a modality handler.</summary>
    internal IBackend Backend => EnsureBackend();

    /// <summary>The engine's compute backend for hosts that run auxiliary work (e.g. ControlNet annotators) on the
    /// same device. The engine owns it — callers must never dispose it; disposal would evict the engine's resident
    /// weights and unbind its compute stream.</summary>
    public IBackend ComputeBackend => EnsureBackend();

    /// <summary>This engine's audio runtime (generation lock + resident runner caches), created on first audio use.
    /// Per-engine so audio on two engines/GPUs runs concurrently and one engine's FreeMemory cannot unload another's
    /// models.</summary>
    internal Audio.AudioRuntime AudioRuntime => _audioRuntime.Value;

    private bool HasResidentAudio => _audioRuntime.IsValueCreated && _audioRuntime.Value.HasResidentRunners;

    /// <summary>Detects the checkpoint architecture for <paramref name="spec"/>, resolves its recipe, and constructs
    /// (or returns a cached) pipeline. Throws when no recipe is registered for the detected family yet.</summary>
    internal IRecipePipeline GetOrConstructRecipe(ModelSpec spec, ImageRequest? request = null, string? alsoKeepPath = null, CancellationToken cancel = default)
    {
        if (MemoryPolicy.Resolve(MemoryPolicy, request?.Memory).Retention == "unload")
            throw new NotSupportedException("Unload after generation requires the leased image pipeline API.");
        LeasedRecipe leased = GetOrConstructRecipeLeased(spec, request, alsoKeepPath, cancel);
        leased.Lease.Dispose();
        return leased.Pipeline;
    }

    /// <summary>Like <see cref="GetOrConstructRecipe"/>, but the pipeline stays leased until the caller disposes the lease.</summary>
    internal LeasedRecipe GetOrConstructRecipeLeased(ModelSpec spec, ImageRequest? request = null, string? alsoKeepPath = null, CancellationToken cancel = default)
    {
        using RecipeOperation opening = BeginRecipeOperation();
        if (_pendingGenerationSweep) RecoverGenerationMemory(ownsDevices: false);
        if (string.IsNullOrEmpty(spec.LocalPath))
        {
            throw NoCheckpoint(spec);
        }

        IArchitectureRecipe recipe = ResolveRecipe(spec);
        // LoRA, component overrides and the variant are baked into the loaded pipeline, so they are cache identity.
        // A reference adapter is attached at construction, so the adapter a request uses is identity like a LoRA. Only a recipe that takes
        // one carries it, so a family without a reference path never rebuilds its pipeline for a reference request.
        string? referenceAdapter = request is not null && recipe is IReferenceAdapterRecipe ? ReferenceAdapterSettings.RequestedAdapter(request) : null;
        ImageRecipeVersion version = ImageRecipeVersion.Capture(spec.LocalPath, request, referenceAdapter, recipe);
        ResolvedModelVariant? variant = RecipeResolution.ResolveVariant(recipe.Variants, spec);
        string referenceKey = referenceAdapter is null ? "" : $"refadapter:{referenceAdapter};";
        MemoryPolicy memory = ResolvePrimaryMemory(request?.Memory);
        if (request?.Memory is not null || MemoryPolicy is not null)
            RecipeMemoryAdmission.ValidatePlacement(memory, PlacementSelector, _placement, recipe.MemorySupportsFor(variant),
                nWay: recipe is Recipes.Image.QwenImageRecipe, engineSelector: _backendSelector, pinSecondaries: MemoryPolicy is not null);
        PlacementConfig imagePlacement = RecipeMemoryAdmission.ForImage(RecipePlacement, recipe, request);
        if (memory.SplitMode is not null || memory.Mode == "split")
            RecipeMemoryAdmission.ValidateSplit(memory, PlacementSelector, imagePlacement, recipe.MemorySupportsFor(variant),
                nWay: recipe is Recipes.Image.QwenImageRecipe);
        VramOverrides? overrides = RecipeMemoryAdmission.Overrides(MemoryPolicy, request?.Memory, request?.Vram);
        ImageDefaults defaults = recipe.DefaultsFor(variant);
        MemoryEstimateRequest geometry = new(request?.Width ?? defaults.Width, request?.Height ?? defaults.Height,
            Batch: request?.Batch ?? 1, Vram: overrides) { Memory = memory, Components = request?.Components };
        string key = ImageRecipeKey(spec, variant, request, referenceKey, imagePlacement, overrides, memory.Retention);
        IBackend backend = EnsureBackend();
        VramPolicy vram = VramPolicyRegistry.Resolve(backend, overrides);
        bool UsesGpu() => backend.Device.IsGpu || !RecipeDevicePlan.RunsOnCpu(imagePlacement.TextEncoderDevice, backend.Device.IsCpu);
        LeasedRecipe? hit = null;
        lock (_pipelineCacheLock)
        {
            if (CurrentImageUnderLock(key, version) is { } cached)
                hit = new LeasedRecipe(cached, AcquireLeaseUnderLock(key, memory.Retention));
        }
        if (hit is { } warm)
        {
            try
            {
                if (request?.Memory is not null || MemoryPolicy is not null)
                {
                    if (warm.Pipeline is Recipes.Image.MingImageRecipePipeline ming)
                        MingEncoderMemory.Preflight(geometry, ming.LoadedEncoderMemory, HostMemoryProbe, UsesGpu(), cancel);
                    ReserveRecipe(spec, backend, vram, geometry, memory, cached: true, cancel, imagePlacement)?.Dispose();
                }
                return warm;
            }
            catch
            {
                warm.Lease.Dispose();
                throw;
            }
        }

        RecipeContext context = new RecipeContext
        {
            CheckpointPath = spec.LocalPath,
            Variant = variant,
            VariantHints = RecipeResolution.HintsFor(spec),
            Backend = backend,
            TextEncoderBackend = _placement.TextEncoderDevice is null ? null : EnsureBackend(_placement.TextEncoderDevice),
            VaeBackend = _placement.VaeDevice is null ? null : EnsureBackend(_placement.VaeDevice),
            CfgParallelBackend = EnsureCfgParallelBackend(),
            DitShardBackend = imagePlacement.EnableDitSharding ? EnsureDitShardBackend() : null,
            DitShardBackends = imagePlacement.EnableDitSharding ? EnsureDitShardBackends() : null,
            CpBackends = imagePlacement.ContextParallelDevices.Count == 2 ? EnsureCpBackends() : null,
            Cancel = cancel,
            Components = request?.Components,
            HostMemoryProbe = () => HostMemoryProbe(),
            Loras = request?.Loras,
            ReferenceAdapter = referenceAdapter,
            VramPolicy = RecipeMemoryAdmission.ConstructionPolicy(vram, memory.Retention),
        };
        // Reported BEFORE construction, so a request that then runs out of VRAM has already said which of the
        // operator's memory settings this family was never going to act on.
        if (recipe.RefusesUnhonouredPlacements) UnhonouredBackends.Refuse(context, recipe.Name);
        MemorySupportReport.Report(recipe.Name, context, recipe.MemorySupportsFor(variant), recipe.RefusesUnhonouredPlacements);
        // Before the construction turn, so a refused request evicts no cached pipeline and loads no weight.
        if (recipe is Recipes.Image.MingImageRecipe)
            MingEncoderMemory.Preflight(geometry, null, HostMemoryProbe, UsesGpu(), cancel);
        using MemoryReservation? reservation = ReserveRecipe(spec, backend, vram, geometry, memory, cached: false, cancel, imagePlacement);
        DitStageProfile? ditProfile = recipe is Recipes.Image.QwenImageRecipe && context.DitShardBackends is { Count: > 0 }
            && request?.Loras?.Entries is not { Count: > 0 } ? RecipeDitAdmission.TryProfile(spec) : null;
        if (ditProfile is not null && IdleResidentBytes() == 0)
            context = context with { DitPlan = RecipeDitAdmission.Prepare(ditProfile, backend, context.DitShardBackends!) };
        // Victims leave the cache before the device gate is taken. A leased pipeline must never be disposed, and that
        // check runs outside ConstructWithVramCleanup, whose failure path frees every device buffer.
        using IDisposable constructionTurn = TakeConstructionTurn(spec.LocalPath, alsoKeepPath, cancel,
            () => CurrentImageUnderLock(key, version) is not null, out EvictedPipelines victims,
            () => version.RequireUnchanged(spec.LocalPath, request, referenceAdapter, recipe),
            cachedKey => FileSystemPathIdentity.Comparer.Equals(key, cachedKey)
                || _recipePipelines[cachedKey].Version.Checkpoint != version.Checkpoint);
        bool victimsReleased = false;
        long residentBytes = 0;
        IRecipePipeline pipeline;
        try
        {
            lock (_pipelineCacheLock)
            {
                if (CurrentImageUnderLock(key, version) is { } built)
                    return new LeasedRecipe(built, AcquireLeaseUnderLock(key, memory.Retention));
            }
            pipeline = ConstructWithVramCleanup(backend, spec, () =>
            {
                // Other checkpoints' resident weights (vram.keepModels) can't share the card; dispose them under the device gate.
                victimsReleased = true;
                ReleaseEvicted(victims);
                long freeBeforeBuild = FreeAfterTrim(backend);
                RecheckRecipe(reservation, backend, freeBeforeBuild, memory, cancel);
                // The actual release determines the final stage boundaries on a model switch.
                if (ditProfile is not null && context.DitPlan is null)
                    context = context with { DitPlan = RecipeDitAdmission.Prepare(ditProfile, backend, context.DitShardBackends!) };
                IRecipePipeline constructed = recipe.Construct(context);
                try
                {
                    version.RequireUnchanged(spec.LocalPath, request, referenceAdapter, recipe);
                    residentBytes = Math.Max(0, freeBeforeBuild - FreeAfterTrim(backend));
                    return constructed;
                }
                catch
                {
                    constructed.Dispose();
                    throw;
                }
            });
        }
        finally
        {
            // Removed victims are unreachable once they leave the cache, so they are disposed even if construction never ran.
            if (!victimsReleased)
            {
                ReleaseEvicted(victims);
            }
        }
        lock (_pipelineCacheLock)
        {
            _recipePipelines[key] = new CachedImage(pipeline, version);
            if (residentBytes > 0)
            {
                _residentBytes[key] = residentBytes;
            }
            return new LeasedRecipe(pipeline, AcquireLeaseUnderLock(key, memory.Retention));
        }
    }

    /// <summary>Acquire every placement device. Shutdown interrupts admission, never a decision already scoring.</summary>
    internal async Task<IDisposable> AcquireDecisionDevicesAsync(CancellationToken cancel)
    {
        CancellationTokenSource? shutdown = Volatile.Read(ref _decisionShutdown);
        ObjectDisposedException.ThrowIf(shutdown is null, this);
        using CancellationTokenSource waiting = CancellationTokenSource.CreateLinkedTokenSource(cancel, shutdown.Token);
        try
        {
            return await DeviceGate.AcquireAllAsync(GateBackends(), waiting.Token).ConfigureAwait(false);
        }
        catch (OperationCanceledException) when (Volatile.Read(ref _decisionShutdown) is null && !cancel.IsCancellationRequested)
        {
            throw new ObjectDisposedException(nameof(InferenceEngine));
        }
    }

    /// <summary>Runs a generation and attempts to reclaim idle device memory on allocation failure.
    /// A held recipe defers the sweep until the last lease ends. The host must resolve the pipeline again on retry.</summary>
    /// <remarks>A pipeline uploads its components phase by phase (text encoder, then DiT, then VAE) and only frees them
    /// on the success path. An <see cref="OutOfVramException"/> partway through therefore leaves every earlier phase
    /// resident with nothing running — the measured symptom was ~11.5 GB held after a failed request, which then made a
    /// *separate* ComfyUI process on the same card fail too. Scoped deliberately to capacity failures: a cancellation or
    /// a validation error must not evict a healthy resident model (vram.keepModels) and pay a re-upload for nothing.
    /// The reclaim is best-effort — an exception inside it must never replace the real one the caller needs to see.</remarks>
    internal T GenerateWithVramCleanup<T>(Func<T> generate, ModelSpec? spec = null, MemoryEstimateRequest? work = null,
        CancellationToken cancel = default) => GenerateWithReservation(_ => generate(), spec, work, cancel);

    /// <summary>Expose only this generation's claim to recipes which replace it at a phase boundary.</summary>
    internal T GenerateWithReservation<T>(Func<MemoryReservation?, T> generate, ModelSpec? spec, MemoryEstimateRequest? work,
        CancellationToken cancel)
    {
        // Per-device serialization: with two backends sharing one GPU (two SwarmUI backends, or image + LLM
        // slots), state is isolated per backend but concurrent same-device execution is not yet in contract.
        // ALL placement devices are gated (CFG-parallel/TE/VAE/shard stages), not just the primary — a sibling
        // engine gated on one of THOSE ordinals must not run concurrently with the branch/stage work there.
        using IDisposable gate = EnterRecipeGeneration(spec, work, cancel, out MemoryReservation? reservation);
        try
        {
            return generate(reservation);
        }
        catch (Exception ex) when (NeedsVramCleanup(ex))
        {
            Logs.Error("[Engine] Generation ran out of VRAM. Reclaiming idle pipelines and device memory.", ex);
            RecoverGenerationMemory(ownsDevices: true);
            throw;
        }
    }

    // A device sweep drops weights without clearing a pipeline's own residency flags. Remove those instances
    // from both caches first. If a lease survives the failed generation, its release retries outside the gate.
    private void RecoverGenerationMemory(bool ownsDevices)
    {
        try
        {
            if (!TrySweepGeneration(ownsDevices) && ownsDevices) _backend?.TrimMemoryPool();
        }
        catch (Exception error)
        {
            Logs.Error("[Engine] Post-OOM device cleanup failed. The process may still be holding VRAM.", error);
        }
    }

    private bool TrySweepGeneration(bool ownsDevices)
    {
        if (HasResidentAudio) return false;
        lock (_pipelineCacheLock)
        {
            if (ownsDevices && _keptPipelines.Count == 0) _pendingGenerationSweep = true;
            if (DeferSweepUnderLock()) return false;
        }
        // A construction can be between uploading and publishing. Never wait for its turn from inside
        // a device gate, or for a device that the owner of a long-lived lease might still hold.
        if (!_constructionGate.Wait(0)) return false;
        try
        {
            IDisposable? gate = null;
            if (!ownsDevices && !DeviceGate.TryAcquireAll(OwnedBackends(), TimeSpan.Zero, out gate)) return false;
            using (gate)
            {
                if (HasResidentAudio) return false;
                EvictedPipelines idle;
                lock (_pipelineCacheLock)
                {
                    if (DeferSweepUnderLock()) return false;
                    idle = RemoveVictims([.. _recipePipelines.Keys], [.. _videoRecipePipelines.Keys]);
                }
                if (idle.Count > 0) ReleaseEvicted(idle);
                else _backend?.FreeAllDeviceMemory();
                return true;
            }
        }
        finally
        {
            _constructionGate.Release();
        }
    }

    private bool DeferSweepUnderLock()
    {
        // A concurrent release or model switch may have completed recovery while we acquired the gates.
        return !_pendingGenerationSweep || _keptPipelines.Count > 0 || _pipelineLeases.Count > 0;
    }

    internal PlacementConfig RecipePlacement =>
        RecipeMemoryAdmission.EffectivePlacement(_placement, PlacementSelector, _backendSelector, MemoryPolicy is not null);

    /// <summary>Entered on the thread driving the pipeline, so a dropped stream cannot release the gate while decoding continues.</summary>
    internal IDisposable EnterRecipeGeneration(ModelSpec? spec, MemoryEstimateRequest? work, CancellationToken cancel) =>
        EnterRecipeGeneration(spec, work, cancel, out _);

    private IDisposable EnterRecipeGeneration(ModelSpec? spec, MemoryEstimateRequest? work, CancellationToken cancel,
        out MemoryReservation? active)
    {
        active = null;
        cancel.ThrowIfCancellationRequested();
        IDisposable gate = DeviceGate.AcquireAll(GateBackends(), cancel);
        try
        {
            if (spec is null || work is not MemoryEstimateRequest request) return gate;
            MemoryPolicy memory = MemoryPolicy.Resolve(MemoryPolicy, request.Memory);
            MemoryReservation? reservation = RecipeMemoryAdmission.ReserveActivations(spec, request, Backend, memory,
                request.EffectivePlacement ?? RecipePlacement, EnsureBackend, HostMemoryProbe, cancel);
            if (reservation is null) return gate;
            active = reservation;
            return new PipelineLease(spec.Requested, _ =>
            {
                try
                {
                    reservation.Dispose();
                }
                finally
                {
                    gate.Dispose();
                }
            });
        }
        catch
        {
            gate.Dispose();
            throw;
        }
    }

    /// <summary>Test seam: runs before a held pipeline's activations are copied to the host; an exception here stands for a failed copy.</summary>
    internal Action? ActivationCopyFailureForTests { get; set; }

    /// <summary>As <see cref="GenerateWithVramCleanup"/>, for work that needs the card to itself: the cached image and video pipelines no request
    /// holds are disposed first, and a later request builds them again. A pipeline a request still holds keeps its weights on the device, and its
    /// activations are copied to the host, so a sweep inside <paramref name="generate"/> cannot lose them.</summary>
    internal T GenerateWithIdlePipelinesReleased<T>(Func<T> generate, CancellationToken cancel)
    {
        using RecipeOperation operation = BeginRecipeOperation();
        // The turn comes before the device gate, as in a construction. It keeps a pipeline that is built but not cached yet out of the sweep.
        using IDisposable turn = AcquireConstructionTurn(cancel);
        return GenerateWithVramCleanup(() =>
        {
            EvictedPipelines idle;
            // One lock section for the check, the copy and the removal, so no lease can be taken in between. A held pipeline's device-only activations
            // reach the host before any idle pipeline is released (disposing one can sweep the device; a Z-Image pipeline's does). If the copy throws,
            // nothing has been removed and every pipeline stays cached.
            lock (_pipelineCacheLock)
            {
                bool anyHeld = _pipelineLeases.Count > 0 || _keptPipelines.Count > 0;
                if (anyHeld)
                {
                    ActivationCopyFailureForTests?.Invoke();
                    _backend?.OffloadActivations(long.MaxValue);
                }
                idle = RemoveVictims([.. _recipePipelines.Keys.Where(IsReclaimableUnderLock)],
                    [.. _videoRecipePipelines.Keys.Where(IsReclaimableUnderLock)]);
            }
            ReleaseEvicted(idle);
            turn.Dispose();
            return generate();
        });
    }

    /// <summary>A refused reservation may belong to a secondary stage. Leave the primary's
    /// warm weights intact unless at least one branch actually failed during allocation.</summary>
    internal static bool NeedsVramCleanup(Exception error) =>
        error is OutOfVramException { IsAdmissionRefusal: false }
        || error is AggregateException aggregate && aggregate.InnerExceptions.Any(NeedsVramCleanup);

    /// <summary>Runs a recipe's <c>Construct</c> and, on <b>any</b> failure, releases every device buffer it allocated
    /// before rethrowing.</summary>
    /// <remarks>Recipes upload multi-GB weight sets across several components (text encoder, DiT, VAE) before returning
    /// a pipeline the caller can dispose. When construction throws partway, the half-built pipeline is never stored, so
    /// its weights become permanently unreachable — the <see cref="Tensor"/> keys they are cached under have no
    /// surviving owner, so no <c>FreeWeights</c> call can ever name them again. Measured impact: after one oversized
    /// request the process held ~11.5 GB with nothing running, which starved a *separate* ComfyUI process on the same
    /// card until SwarmUI was killed (benchmarks/results/2026-07-26_image_comfy-vs-hartsy.md, Bug 2).
    /// <para>Deliberately broader than <see cref="GenerateWithVramCleanup"/>, which narrows to
    /// <see cref="OutOfVramException"/>: the reachability argument does not depend on <i>why</i> construction failed. A
    /// missing side-model download, a tokenizer error or a bad checkpoint key thrown after the DiT upload leaks exactly
    /// as much as an OOM does, so every escape from <c>Construct</c> must reclaim. The generate path can afford to be
    /// narrow precisely because its pipeline stays cached and reachable, making a non-capacity failure cost nothing.
    /// Only 16 of 47 image recipes have any exception handling of their own, so this belongs at the single shared
    /// boundary rather than per recipe.</para></remarks>
    private T ConstructWithVramCleanup<T>(IBackend backend, ModelSpec spec, Func<T> construct)
    {
        // Construction uploads multi-GB weight sets — serialize it against a same-device sibling's generation
        // exactly like the generate path (callers run construct and generate sequentially, never nested, so the
        // non-reentrant gate cannot self-deadlock). Gate every placement device: construction resolves TE/VAE/
        // CFG/shard backends inside the construct() lambda and uploads to them too.
        using IDisposable gate = DeviceGate.AcquireAll(GateBackends());
        try
        {
            return construct();
        }
        catch (Exception ex)
        {
            Logs.Error($"[Engine] Recipe construction failed for '{spec.LocalPath}' — releasing device memory it had already allocated.", ex);
            try
            {
                // A cached pipeline keeps its weights on this device, and a full free would take them away: then only the pool is trimmed.
                if (HasCachedPipelines() || HasResidentAudio)
                {
                    backend.TrimMemoryPool();
                }
                else
                {
                    backend.FreeAllDeviceMemory();
                }
            }
            catch (Exception cleanupEx)
            {
                Logs.Error("[Engine] Post-failure device cleanup itself failed — the process may still be holding VRAM.", cleanupEx);
            }
            throw;
        }
    }

    /// <summary>The composition features the recipe for <paramref name="spec"/> declares it can apply. Resolved through
    /// the same family-id + registry lookup <see cref="GetOrConstructRecipe"/> uses, so the answer can never disagree
    /// with the pipeline that will actually run.</summary>
    internal ImageFeatures SupportedFeatures(ModelSpec spec)
    {
        IArchitectureRecipe recipe = ResolveRecipe(spec);
        return RecipeResolution.ImageFeaturesFor(recipe, RecipeResolution.ResolveVariant(recipe.Variants, spec));
    }

    /// <summary>The input-image limits of the recipe for <paramref name="spec"/>.</summary>
    /// <remarks>Resolved through the same lookup as <see cref="SupportedFeatures"/>.</remarks>
    internal ImageInputLimits ImageInputLimitsFor(ModelSpec spec)
    {
        IArchitectureRecipe recipe = ResolveRecipe(spec);
        return recipe.InputLimitsFor(RecipeResolution.ResolveVariant(recipe.Variants, spec));
    }

    /// <summary>Why the recipe for <paramref name="spec"/> cannot run <paramref name="prompt"/>, or null when it can.</summary>
    internal string? PromptRefusalFor(ModelSpec spec, string prompt)
    {
        IArchitectureRecipe recipe = ResolveRecipe(spec);
        return recipe.PromptRefusalFor(RecipeResolution.ResolveVariant(recipe.Variants, spec), prompt);
    }

    /// <summary>The weighting mechanism the recipe for <paramref name="spec"/> applies, resolved through the same
    /// registry lookup the construction path uses.</summary>
    internal Diffusion.Prompting.PromptWeightingMode PromptWeightingFor(ModelSpec spec)
    {
        IArchitectureRecipe recipe = ResolveRecipe(spec);
        return recipe.PromptWeightingFor(RecipeResolution.ResolveVariant(recipe.Variants, spec));
    }

    /// <summary>The video counterpart of <see cref="PromptWeightingFor"/>; an unregistered family weights nothing.</summary>
    internal static Diffusion.Prompting.PromptWeightingMode VideoPromptWeightingFor(ModelSpec spec) =>
        VideoRecipeRegistry.Resolve(RecipeResolution.VideoFamilyIdFor(spec))?.PromptWeighting
        ?? Diffusion.Prompting.PromptWeightingMode.None;

    /// <summary>The officially recommended defaults for <paramref name="spec"/>'s resolved variant. The variant catalog is
    /// the only source, resolved through the same lookup <see cref="Recipes"/> answers hosts with, so the
    /// numbers a host is told and the numbers the pipeline runs are the same.</summary>
    internal ImageDefaults DefaultsFor(ModelSpec spec)
    {
        IArchitectureRecipe recipe = ResolveRecipe(spec);
        return recipe.DefaultsFor(RecipeResolution.ResolveVariant(recipe.Variants, spec));
    }

    /// <summary>The recipe registered for <paramref name="spec"/>.</summary>
    internal IArchitectureRecipe RecipeFor(ModelSpec spec) => ResolveRecipe(spec);

    /// <summary>The family id (catalog slug) that <paramref name="spec"/> resolves to, for diagnostics.</summary>
    internal static string FamilyIdFor(ModelSpec spec) => ResolveFamilyId(spec);

    /// <summary>Resolves the registered recipe for <paramref name="spec"/>, or throws naming what is drivable.</summary>
    private static IArchitectureRecipe ResolveRecipe(ModelSpec spec)
    {
        string familyId = ResolveFamilyId(spec);
        return RecipeRegistry.Resolve(familyId)
            ?? throw new RecipeNotRegisteredException(Modality.Image, familyId, RecipeRegistry.RegisteredNames);
    }

    private sealed record CachedImage(IRecipePipeline Pipeline, ImageRecipeVersion Version);

    private IRecipePipeline? CurrentImageUnderLock(string key, ImageRecipeVersion version) =>
        _recipePipelines.TryGetValue(key, out CachedImage? cached) && cached.Version == version ? cached.Pipeline : null;

    private static string ImageRecipeKey(ModelSpec spec, ResolvedModelVariant? variant, ImageRequest? request,
        string referenceKey, PlacementConfig placement, VramOverrides? overrides, string? retention) =>
        $"recipe:{spec.LocalPath}|{variant?.CacheToken}{RecipeCacheKey.Describe(request)}{referenceKey}{placement.CacheKey()}"
        + RecipeMemoryAdmission.CacheSuffix(overrides, retention);

    /// <summary>A pipeline may exist before it has opened Ling. Only credit retained copies for the
    /// same variant, components, placement and policy as the requested generation.</summary>
    internal PartialHostAdmission? LoadedMingEncoder(ModelSpec spec, MemoryEstimateRequest request, MemoryPolicy memory)
    {
        ImageRequest image = new() { Prompt = string.Empty, Components = request.Components };
        IArchitectureRecipe recipe = ResolveRecipe(spec);
        ResolvedModelVariant? variant = RecipeResolution.ResolveVariant(recipe.Variants, spec);
        VramOverrides? overrides = RecipeMemoryAdmission.Overrides(MemoryPolicy, request.Memory, request.Vram);
        string key = ImageRecipeKey(spec, variant, image, "", RecipePlacement, overrides, memory.Retention);
        ImageRecipeVersion version = ImageRecipeVersion.Capture(spec.LocalPath!, image, null, recipe);
        lock (_pipelineCacheLock)
        {
            return (CurrentImageUnderLock(key, version) as Recipes.Image.MingImageRecipePipeline)?.LoadedEncoderMemory;
        }
    }

    private string VideoRecipeKey(ModelSpec spec, string planKey, ResolvedModelVariant? variant, VideoRequest? request,
        VramOverrides? overrides, string? retention) =>
        $"video-recipe:{spec.LocalPath}|{planKey}{variant?.CacheToken}{RecipeCacheKey.Describe(request)}{_placement.CacheKey()}"
        + RecipeMemoryAdmission.CacheSuffix(overrides, retention);

    /// <summary>A preview without adapters or overrides can reuse only the exact default-component pipeline.
    /// Read the idle encoder under the eviction lock, without leasing or changing retention.</summary>
    internal long? FastFramesMissingBias(ModelSpec spec, MemoryEstimateRequest request, MemoryPolicy memory, long firstPrompt)
    {
        string profile = VideoProfileResolver.GenericCacheIdentity(RecipeResolution.VideoFamilyIdFor(spec));
        VramOverrides? overrides = RecipeMemoryAdmission.Overrides(MemoryPolicy, request.Memory, request.Vram);
        string key = VideoRecipeKey(spec, profile, RecipeResolution.ResolveVideo(spec).Variant, null, overrides, memory.Retention);
        lock (_pipelineCacheLock)
        {
            if (!_videoRecipePipelines.TryGetValue(key, out IVideoRecipePipeline? cached) || cached is not FastFramesRecipePipeline pipeline)
                return null;
            return IsLeasedUnderLock(key) ? firstPrompt : pipeline.MissingPromptBytes;
        }
    }

    /// <summary>Only a default MovieRoll request has a previewable cache key. A hit is advisory:
    /// execution still leases the pipeline and rechecks both files before using it.</summary>
    internal string? CachedMovieRollKey(ModelSpec spec, MemoryEstimateRequest request, MemoryPolicy memory)
    {
        if (spec.Modality != Modality.Video || request.Components is not null || request.VideoSwapModel is not null) return null;
        lock (_pipelineCacheLock)
        {
            if (_videoRecipePipelines.Count == 0) return null;
        }
        (IVideoRecipe? recipe, ResolvedModelVariant? variant) = RecipeResolution.ResolveVideo(spec);
        if (recipe is not MovieRollRecipe) return null;
        VideoProfileResolver.MovieRollSidecars files = VideoProfileResolver.MovieRollSidecars.Capture();
        if (files.Vae is null || files.Text is null) return null;
        string profile = VideoProfileResolver.GenericCacheIdentity(RecipeResolution.VideoFamilyIdFor(spec));
        VramOverrides? overrides = RecipeMemoryAdmission.Overrides(MemoryPolicy, request.Memory, request.Vram);
        string key = VideoRecipeKey(spec, profile, variant, null, overrides, memory.Retention) + files.Suffix;
        lock (_pipelineCacheLock)
        {
            return _videoRecipePipelines.ContainsKey(key) ? key : null;
        }
    }

    /// <summary>Resolves the video recipe for <paramref name="spec"/> and constructs (or returns a cached) pipeline.
    /// Throws when no video recipe is registered for the family yet.</summary>
    internal IVideoRecipePipeline GetOrConstructVideoRecipe(ModelSpec spec, VideoRequest? request = null,
        VideoPlan? plan = null)
    {
        if (MemoryPolicy.Resolve(MemoryPolicy, request?.Memory).Retention == "unload")
            throw new NotSupportedException("Unload after generation requires the leased video pipeline API.");
        LeasedVideoRecipe leased = GetOrConstructVideoRecipeLeased(spec, request, plan);
        leased.Lease.Dispose();
        return leased.Pipeline;
    }

    /// <summary>Like <see cref="GetOrConstructVideoRecipe"/>, but the pipeline stays leased until the caller disposes the lease.</summary>
    internal LeasedVideoRecipe GetOrConstructVideoRecipeLeased(ModelSpec spec, VideoRequest? request = null,
        VideoPlan? plan = null, CancellationToken cancel = default)
    {
        using RecipeOperation opening = BeginRecipeOperation();
        if (_pendingGenerationSweep) RecoverGenerationMemory(ownsDevices: false);
        if (string.IsNullOrEmpty(spec.LocalPath))
        {
            throw NoCheckpoint(spec);
        }

        // Pair the catalog's low-noise expert before the cache key is built, so the key carries the swap model it runs with.
        request = WithCatalogSwapExpert(spec, request);

        // LoRA and component overrides are baked into the loaded weights, so they are part of the cache identity —
        // the same rule the image path already follows. Without this a LoRA request reuses the un-merged pipeline.
        string familyId = RecipeResolution.VideoFamilyIdFor(spec);
        (IVideoRecipe? resolvedRecipe, ResolvedModelVariant? variant) = RecipeResolution.ResolveVideo(spec);
        IVideoRecipe recipe = resolvedRecipe
            ?? throw new RecipeNotRegisteredException(Modality.Video, familyId, VideoRecipeRegistry.RegisteredNames);
        string planKey = plan is null ? "" : plan.CacheIdentity;
        MemoryPolicy memory = ResolvePrimaryMemory(request?.Memory);
        MemoryCapabilities capabilities = recipe.MemorySupportsFor(variant);
        WanExpertPair? experts = WanExpertPair.Resolve(spec, recipe, request);
        if (experts is not null)
        {
            if (experts.Missing is string reason && WanExpertPair.RequiresBound(memory))
                throw new NotSupportedException(reason);
            request = request! with { VideoSwapModel = experts.Path };
        }
        // The base Wan variant can be a single-device CLIP-I2V loop. Reuse the header projection
        // before accepting an explicit split or reserving a replica that loop cannot execute.
        if (recipe is WanVideoRecipe && variant?.Is(WanVideoVariants.Base) == true
            && (_placement.CfgParallelDevice is not null || _placement.ContextParallelDevices.Count > 0))
            capabilities = CheckpointMemoryProfile.For(HostMemoryPreflight.ShardSetSpec(spec)).Capabilities;
        if (experts is not null) capabilities = WanVideoRecipe.ForExpertSwap(capabilities, request);
        if (request?.Memory is not null || MemoryPolicy is not null)
            RecipeMemoryAdmission.ValidatePlacement(memory, PlacementSelector, _placement, capabilities,
                nWay: false, engineSelector: _backendSelector, pinSecondaries: MemoryPolicy is not null);
        VramOverrides? overrides = RecipeMemoryAdmission.Overrides(MemoryPolicy, request?.Memory, request?.Vram);
        // Duo releases the live session inside its own device gate. A final-lease eviction cannot reenter that gate.
        if (memory.Retention == "unload" && request?.Extra.ContainsKey(DuoRecipePipeline.ConversationKey) == true)
            throw new NotSupportedException("Live Duo sessions do not support automatic pipeline unload.");
        VideoDefaults defaults = recipe.DefaultsFor(variant);
        int frames = plan?.EffectiveSettings.Frames ?? request?.Frames ?? defaults.Frames;
        bool stepCacheActive = recipe is WanVideoRecipe && capabilities.HasFlag(MemoryCapabilities.ContextParallel)
            && _placement.ContextParallelDevices.Count == 2 && Diffusion.Utilities.StepCacheEnv.ReadThreshold() > 0
            && EnsureBackend().SupportsDeviceStepCacheGate;
        PlacementConfig videoPlacement = recipe is WanVideoRecipe
            ? WanVideoRecipe.EffectivePlacement(RecipePlacement, capabilities, request, frames, stepCacheActive) : RecipePlacement;
        if (memory.SplitMode is not null || memory.Mode == "split")
            RecipeMemoryAdmission.ValidateSplit(memory, PlacementSelector, videoPlacement, capabilities, nWay: false);
        MemoryEstimateRequest geometry = new(plan?.EffectiveSettings.Width ?? request?.Width ?? defaults.Width,
            plan?.EffectiveSettings.Height ?? request?.Height ?? defaults.Height,
            frames, Vram: overrides)
        {
            Memory = memory,
            EffectivePlacement = videoPlacement,
            WanExperts = experts,
            VideoInput = recipe is WanVideoRecipe && (variant is null || WanVideoRecipe.IsPlainBackbone(variant))
                ? VideoInputGeometry.From(request) : null,
        };
        string baseKey = VideoRecipeKey(spec, planKey, variant, request, overrides, memory.Retention);
        VideoProfileResolver.MovieRollSidecars? sidecars = recipe is MovieRollRecipe ? VideoProfileResolver.MovieRollSidecars.Capture() : null;
        string key = baseKey + sidecars?.Suffix;

        IBackend backend = EnsureBackend();
        VramPolicy vram = VramPolicyRegistry.Resolve(backend, overrides);
        // A swapped Wan pair bypasses the block streaming scope even when the base model can stream.
        if (experts is not null) key += $"|experts:{experts.Stamp}";
        VramPolicy admission = experts is not null ? vram with { WeightStreaming = LeverState.Off } : vram;
        LeasedVideoRecipe? hit = null;
        lock (_pipelineCacheLock)
        {
            if (_videoRecipePipelines.TryGetValue(key, out IVideoRecipePipeline? cached))
                hit = new LeasedVideoRecipe(cached, AcquireLeaseUnderLock(key, memory.Retention), videoPlacement) { WanExperts = experts };
        }
        if (hit is { } warm)
        {
            try
            {
                if (request?.Memory is not null || MemoryPolicy is not null)
                    ReserveRecipe(spec, backend, admission, geometry, memory, cached: true, cancel, videoPlacement)?.Dispose();
                sidecars?.Refresh(requireBoth: true);
                return warm;
            }
            catch
            {
                warm.Lease.Dispose();
                throw;
            }
        }

        RecipeContext context = new RecipeContext
        {
            CheckpointPath = spec.LocalPath,
            Backend = backend,
            TextEncoderBackend = _placement.TextEncoderDevice is null ? null : EnsureBackend(_placement.TextEncoderDevice),
            VaeBackend = _placement.VaeDevice is null ? null : EnsureBackend(_placement.VaeDevice),
            CfgParallelBackend = EnsureCfgParallelBackend(),
            DitShardBackend = EnsureDitShardBackend(),
            DitShardBackends = EnsureDitShardBackends(),
            CpBackends = EnsureCpBackends(),
            Components = request?.Components,
            Loras = request?.Loras,
            Variant = variant,
            VariantHints = RecipeResolution.HintsFor(spec),
            VideoPlan = plan,
            VideoSwapModelPath = string.IsNullOrWhiteSpace(request?.VideoSwapModel) ? null : request!.VideoSwapModel,
            VideoSwapPercent = request?.VideoSwapPercent,
            VramPolicy = RecipeMemoryAdmission.ConstructionPolicy(vram, memory.Retention),
        };
        if (recipe.RefusesUnhonouredPlacements) UnhonouredBackends.Refuse(context, recipe.Name);
        MemorySupportReport.Report(recipe.Name, context, capabilities, recipe.RefusesUnhonouredPlacements);
        // A missing sidecar has no header to price. Resolve it on the cold load only, before
        // admission or eviction. The same two files must survive the wait and construction.
        if (sidecars is { } initial)
        {
            cancel.ThrowIfCancellationRequested();
            if (initial.Vae is null)
                ModelDownloader.EnsureSideModelAsync(SideModels.MovieRollVae, null, cancel).GetAwaiter().GetResult();
            if (initial.Text is null)
                ModelDownloader.EnsureSideModelAsync(SideModels.Qwen25Vl7BHunyuan, null, cancel).GetAwaiter().GetResult();
            sidecars = initial.Refresh(requireBoth: true);
            key = baseKey + sidecars.Value.Suffix;
        }
        using MemoryReservation? reservation = ReserveRecipe(spec, backend, admission, geometry, memory, cached: false, cancel, videoPlacement);
        sidecars?.Refresh(requireBoth: true);
        using IDisposable constructionTurn = TakeConstructionTurn(spec.LocalPath, alsoKeepPath: null, cancel,
            () => _videoRecipePipelines.ContainsKey(key), out EvictedPipelines victims);
        lock (_pipelineCacheLock)
        {
            // MovieRoll must re-check its file identities after the wait, outside the lock.
            if (sidecars is null && _videoRecipePipelines.TryGetValue(key, out IVideoRecipePipeline? built))
            {
                return new LeasedVideoRecipe(built, AcquireLeaseUnderLock(key, memory.Retention), videoPlacement) { WanExperts = experts };
            }
        }
        bool victimsReleased = false;
        long residentBytes = 0;
        IVideoRecipePipeline pipeline;
        try
        {
            pipeline = ConstructWithVramCleanup(backend, spec, () =>
            {
                victimsReleased = true;
                ReleaseEvicted(victims);
                sidecars?.Refresh(requireBoth: true);
                lock (_pipelineCacheLock)
                {
                    if (_videoRecipePipelines.TryGetValue(key, out IVideoRecipePipeline? raced))
                    {
                        return raced;
                    }
                }
                long freeBeforeBuild = FreeAfterTrim(backend);
                RecheckRecipe(reservation, backend, freeBeforeBuild, memory, cancel);
                IVideoRecipePipeline constructed = recipe.Construct(context);
                try
                {
                    sidecars?.Refresh(requireBoth: true);
                    residentBytes = Math.Max(0, freeBeforeBuild - FreeAfterTrim(backend));
                    return constructed;
                }
                catch
                {
                    constructed.Dispose();
                    throw;
                }
            });
        }
        finally
        {
            if (!victimsReleased)
            {
                ReleaseEvicted(victims);
            }
        }
        lock (_pipelineCacheLock)
        {
            _videoRecipePipelines[key] = pipeline;
            if (residentBytes > 0)
            {
                _residentBytes[key] = residentBytes;
            }
            return new LeasedVideoRecipe(pipeline, AcquireLeaseUnderLock(key, memory.Retention), videoPlacement) { WanExperts = experts };
        }
    }

    /// <summary><paramref name="request"/> with its swap model set to the catalog entry's
    /// <see cref="ModelAsset.LowNoiseExpertRole"/> asset (Wan 2.2 A14B). Returned unchanged when the caller already names a
    /// swap model, when the entry has no expert asset, or when <paramref name="spec"/> runs a file other than the entry's
    /// own primary asset: an override says nothing about which expert pairs with it.</summary>
    internal static VideoRequest? WithCatalogSwapExpert(ModelSpec spec, VideoRequest? request) =>
        WithCatalogSwapExpert(spec, request, File.Exists);

    /// <summary><see cref="WithCatalogSwapExpert(ModelSpec, VideoRequest?)"/> with the on-disk check injected. Throws when
    /// the expert is missing, rather than letting the high-noise expert run every step.</summary>
    internal static VideoRequest? WithCatalogSwapExpert(ModelSpec spec, VideoRequest? request, Func<string, bool> fileExists)
    {
        if (request is null || !string.IsNullOrWhiteSpace(request.VideoSwapModel) || spec.Catalog is null
            || string.IsNullOrWhiteSpace(spec.LocalPath))
            return request;
        ModelAsset? expert = spec.Catalog.Assets.FirstOrDefault(a => a.Role == ModelAsset.LowNoiseExpertRole);
        if (expert is null)
            return request;
        string? primary = ModelDownloader.PrimaryLocalPath(spec.Catalog);
        if (primary is null || !FileSystemPathIdentity.SamePath(primary, spec.LocalPath))
            return request;
        string expertPath = ModelDownloader.TargetPath(expert);
        if (!fileExists(expertPath))
        {
            throw new FileNotFoundException(
                $"{spec.Catalog.DisplayName} runs with its low-noise expert '{expertPath}', which is not on disk. Let the "
                + "catalog fetch it first, or pass a swap model.", expertPath);
        }
        return request with { VideoSwapModel = expertPath };
    }

    /// <summary>Names the unresolved selection instead of letting a null path reach a loader that can only report
    /// the empty path it was handed.</summary>
    private static FileNotFoundException NoCheckpoint(ModelSpec spec) => new FileNotFoundException(
        $"No checkpoint found for model '{spec.Requested}'. Pass a checkpoint via --model-path, or let the "
        + "catalog fetch it first.");

    /// <summary>The family id (catalog slug) for <paramref name="spec"/>: the catalog id when present, else a slug
    /// mapped from the coarse tensor-signature architecture the Engine can detect from a raw checkpoint.</summary>
    internal static string ResolveFamilyId(ModelSpec spec)
    {
        if (spec.Catalog is not null)
            return spec.Catalog.Id;
        // A registered recipe name is a valid answer even with no catalog entry behind it. The video error text
        // lists those names as "currently drivable", and several (the Wan compat classes) exist only there — so
        // without this, -m wan-22-5b was advertised, accepted, and then reported as family 'unknown'.
        // A family:variant selector names its family by the part before the colon; the variant is resolved separately.
        string requested = ModelSelector.Parse(spec.Requested).Id;
        if (requested.Length > 0
            && (VideoRecipeRegistry.Resolve(requested) is not null || RecipeRegistry.Resolve(requested) is not null))
        {
            return requested;
        }
        // Reached before every construction guard, via SupportedFeatures/DefaultsFor. An unknown selection has no
        // catalog entry AND no located file, so without this the null path lands in the layout resolver and the
        // caller is told "Model path not found: " with nothing after the colon.
        if (string.IsNullOrEmpty(spec.LocalPath))
        {
            throw NoCheckpoint(spec);
        }
        ModelArchitecture arch = PipelineFactory.DetectArchitecture(spec.LocalPath);
        return arch switch
        {
            ModelArchitecture.Sdxl => "sdxl",
            ModelArchitecture.SdxlRefiner => "sdxl-refiner",
            ModelArchitecture.StableDiffusion15 => "sd15",
            ModelArchitecture.StableDiffusion3 => "sd3",
            ModelArchitecture.Flux1 => "flux1",
            ModelArchitecture.Flux2 => "flux2",
            // Explicit: the fallback would lowercase to "longcatimage", which no recipe matches.
            ModelArchitecture.LongCatImage => "longcat-image",
            ModelArchitecture.Flux3 => "flux3",
            ModelArchitecture.DreamLite2 => "dreamlite2",
            ModelArchitecture.MossImage => "moss-image",
            // Explicit: the fallback would lowercase to "ovisimage", which no recipe matches.
            ModelArchitecture.OvisImage => "ovis-image",
            ModelArchitecture.AuraFlow => "auraflow",
            ModelArchitecture.Chroma => "chroma",
            ModelArchitecture.MiniMaxH3 => "minimax-h3",
            // Explicit: the fallback would lowercase to "minimaxh3image", which no recipe matches.
            ModelArchitecture.MiniMaxH3Image => "minimax-h3-image",
            // Explicit: the fallback would lowercase to "mingimage", which no recipe matches.
            ModelArchitecture.MingImage => "ming-image",
            // Needs an explicit case: the fallback lowercases the enum name to "qwenimage21", which no recipe
            // matches, so a bare --model-path would report the family as unsupported instead of routing.
            ModelArchitecture.QwenImage21 => "qwen-image-2.1",
            _ => arch.ToString().ToLowerInvariant(),
        };
    }

    private IBackend EnsureBackend()
    {
        if (_backend is null)
        {
            IBackend created = BackendFactory.Create(_backendSelector);
            try
            {
                if (MemoryPolicy is not null)
                {
                    MemoryDevices.ValidateBackend(created, MemoryPolicy);
                    if (created.Device.IsCpu && !MemoryPolicy.AllowsCpuFallback && BackendFactory.Kind(_backendSelector) == "auto")
                        throw new ArgumentException("No GPU is available and CPU fallback is disabled.");
                }
                ApplyVramPolicy(created);
                _backend = created;
            }
            catch
            {
                created.Dispose();
                throw;
            }
        }
        return _backend;
    }

    /// <summary>Pins this engine's configured VRAM policy onto a freshly-constructed backend.</summary>
    /// <remarks>Weak-keyed: it dies with the backend, so rebuilds re-apply here and disposal needs no cleanup.
    /// <see cref="EngineOptions.VramPolicy"/> wins over the legacy <see cref="EngineOptions.LowVram"/>; with neither
    /// set the backend inherits the environment, which is what leaves default hosts on today's behavior.
    /// <para>Internal rather than private because <see cref="Services.TextService"/> builds its own backends per
    /// device slot instead of going through <see cref="EnsureBackend()"/>, and those must carry the same policy.</para></remarks>
    internal void ApplyVramPolicy(IBackend backend)
    {
        if (_options?.VramPolicy is VramPolicy policy)
        {
            VramPolicyRegistry.Set(backend, policy);
        }
        else if (_options?.LowVram is LowVramMode lowVram)
        {
            LowVramPolicy.SetOverride(backend, lowVram);
        }
    }

    /// <summary>The backend for a placement device selector: the primary when the selector resolves to the
    /// engine's own device, else a pooled secondary constructed on first use (with the engine's LowVram override
    /// applied). Null/blank selector = primary.</summary>
    internal IBackend EnsureBackend(string? selector)
    {
        if (string.IsNullOrWhiteSpace(selector) || selector.Trim().Equals(_backendSelector.Trim(), StringComparison.OrdinalIgnoreCase))
        {
            return EnsureBackend();
        }
        string canonical = MemoryPolicy is null ? CanonicalSelector(selector) : BackendFactory.CanonicalDeviceKey(selector);
        string primary = MemoryPolicy is null ? CanonicalSelector(PlacementSelector) : BackendFactory.CanonicalDeviceKey(PlacementSelector);
        if (canonical.Equals(primary, StringComparison.OrdinalIgnoreCase))
        {
            return EnsureBackend();
        }
        if (_placementBackends.TryGetValue(canonical, out IBackend? existing))
        {
            return existing;
        }
        if (MemoryPolicy is not null)
        {
            MemoryDevices.RequireAllowed(canonical, MemoryPolicy);
            if ((!MemoryPolicy.AllowsMultiGpu || MemoryPolicy.Mode == "gpu") && canonical != "cpu" && primary != "cpu")
                throw new ArgumentException("This engine disallows a second GPU.");
        }
        IBackend created = BackendFactory.Create(canonical);
        ApplyVramPolicy(created);
        _placementBackends[canonical] = created;
        return created;
    }

    /// <summary>Every backend a generation under the current placement can touch — the primary plus each
    /// configured placement device, resolved (and therefore constructed) eagerly so the gate covers them even
    /// before the pipeline's first use creates them. Pooled by canonical selector, so repeats dedupe to the
    /// same instance and <see cref="DeviceGate.AcquireAll"/> dedupes the ordinals.</summary>
    private IEnumerable<IBackend?> GateBackends()
    {
        yield return EnsureBackend();
        if (_placement.TextEncoderDevice is not null)
        {
            yield return EnsureBackend(_placement.TextEncoderDevice);
        }
        if (_placement.VaeDevice is not null)
        {
            yield return EnsureBackend(_placement.VaeDevice);
        }
        if (_placement.CfgParallelDevice is not null)
        {
            yield return EnsureBackend(_placement.CfgParallelDevice);
        }
        if (_placement.EnableDitSharding)
        {
            foreach (string device in _placement.ShardDevices)
            {
                yield return EnsureBackend(device);
            }
        }
        if (_placement.ContextParallelDevices.Count >= 2)
        {
            foreach (string device in _placement.ContextParallelDevices)
            {
                yield return EnsureBackend(device);
            }
        }
    }

    /// <summary>The CFG-branch-parallel backend, or null when unset OR when the selector resolves to the primary
    /// instance. The null-out is load-bearing: <c>CfgBranchRunner</c> drives the cond and uncond branches from two
    /// threads, and a same-device selector would hand both threads ONE backend whose per-<c>State</c> caches are
    /// plain unlocked dictionaries — pipelines gate only on <c>CfgParallelBackend is not null</c>, so this is the
    /// single choke point that keeps that config from ever reaching them.</summary>
    private IBackend? EnsureCfgParallelBackend()
    {
        if (_placement.CfgParallelDevice is null)
        {
            return null;
        }
        IBackend resolved = EnsureBackend(_placement.CfgParallelDevice);
        if (ReferenceEquals(resolved, EnsureBackend()))
        {
            Logs.Warning($"[Engine] CfgParallelDevice '{_placement.CfgParallelDevice}' resolves to the primary "
                + "backend — CFG-branch parallelism disabled (two branch threads must not share one backend).");
            return null;
        }
        return resolved;
    }

    /// <summary>The second backend for Phase 8 DiT sharding (<see cref="PlacementConfig.EnableDitSharding"/>), or
    /// null when it's off. <c>ShardDevices[1]</c> is safe to index unchecked — <see cref="PlacementPlanner.ValidatePlacement"/>
    /// rejects any <see cref="PlacementConfig.EnableDitSharding"/> config with fewer than 2 <c>ShardDevices</c>
    /// at both construction and <see cref="SetPlacement"/>, so an engine can never reach this with fewer. Kept as
    /// the 2-way shape the five non-Qwen sharded recipes still consume; <see cref="EnsureDitShardBackends"/> is the
    /// N-way sibling.</summary>
    private IBackend? EnsureDitShardBackend() =>
        _placement.EnableDitSharding ? EnsureBackend(_placement.ShardDevices[1]) : null;

    /// <summary>Every stage-1..N-1 backend for N-way DiT sharding (stage 0 is always <see cref="EnsureBackend()"/>),
    /// or null when sharding is off. Note <c>EnsureBackend(selector)</c> pools by canonical device identity, so a
    /// <c>ShardDevices</c> entry that canonically matches an already-resolved stage (e.g. two entries that both
    /// resolve to "cuda:0") returns the SAME backend instance for both — two logically distinct stages then share
    /// one physical GPU AND one backend object, which <c>QwenImageTransformer.ForwardSharded</c> must (and does)
    /// handle as a same-instance no-op copy at that boundary. Getting two INDEPENDENT backend instances on one
    /// physical GPU (the same-GPU-multi-backend feature) requires two separate engines, not two entries in one
    /// engine's <c>ShardDevices</c> — see <c>SameGpuConcurrentRealWeightTests</c>.</summary>
    private IReadOnlyList<IBackend>? EnsureDitShardBackends()
    {
        if (!_placement.EnableDitSharding || _placement.ShardDevices.Count < 2)
        {
            return null;
        }
        List<IBackend> stages = new(_placement.ShardDevices.Count - 1);
        for (int i = 1; i < _placement.ShardDevices.Count; i++)
        {
            stages.Add(EnsureBackend(_placement.ShardDevices[i]));
        }
        return stages;
    }

    /// <summary>The ordered context-parallel rank backends, or null when unset OR when the list is unusable: rank 0
    /// must resolve to the primary instance (the pipeline runs rank 0 on <see cref="RecipeContext.Backend"/>), and no
    /// two entries may resolve to ONE backend instance — two rank threads driving one backend's plain unlocked
    /// per-<c>State</c> caches is the same hazard <see cref="EnsureCfgParallelBackend"/> nulls out. Pipelines gate
    /// only on <c>CpBackends is not null</c>, so this is the single choke point.</summary>
    private IReadOnlyList<IBackend>? EnsureCpBackends()
    {
        if (_placement.ContextParallelDevices.Count < 2)
        {
            return null;
        }
        List<IBackend> ranks = new(_placement.ContextParallelDevices.Count);
        foreach (string device in _placement.ContextParallelDevices)
        {
            ranks.Add(EnsureBackend(device));
        }
        if (!ReferenceEquals(ranks[0], EnsureBackend()))
        {
            Logs.Warning($"[Engine] ContextParallelDevices[0] '{_placement.ContextParallelDevices[0]}' does not "
                + "resolve to the primary backend — context parallelism disabled (rank 0 must be the primary).");
            return null;
        }
        for (int i = 0; i < ranks.Count; i++)
        {
            for (int j = i + 1; j < ranks.Count; j++)
            {
                if (ReferenceEquals(ranks[i], ranks[j]))
                {
                    Logs.Warning($"[Engine] ContextParallelDevices entries {i} and {j} resolve to the same backend "
                        + "instance — context parallelism disabled (two rank threads must not share one backend).");
                    return null;
                }
            }
        }
        return ranks;
    }

    /// <summary>Pool CUDA zero with bare CUDA. Keep an explicit Vulkan zero pinned even when only
    /// the request has a policy, since dropping its suffix would rank the devices again.</summary>
    private static string CanonicalSelector(string selector)
    {
        string kind = BackendFactory.Resolve(selector);
        int ordinal = BackendFactory.ParseOrdinal(selector);
        return kind == "vulkan" && BackendFactory.HasExplicitOrdinal(selector)
            ? $"vulkan:{ordinal}" : BackendFactory.WithOrdinal(kind, ordinal);
    }

    /// <summary>Removes from the cache the pipelines a model switch may evict. Explicitly kept pipelines stay. Same-checkpoint
    /// variants (LoRA and component variants) stay cached while the card has room for them beside the incoming model, and
    /// go when it does not. A pipeline still serving a request is never removed: the switch waits for that request, and
    /// fails by name past <see cref="PipelineLeaseWait"/>. Deliberately does NOT touch the other services (Text/Audio/…).</summary>
    /// <param name="keepPath">The incoming checkpoint.</param>
    /// <param name="alsoKeepPath">Optional second survivor. The generic refiner sets this in both directions (base keeps
    /// refiner, refiner keeps base): without it every refined generation ping-pongs two full pipeline loads.</param>
    private IDisposable TakeConstructionTurn(string keepPath, string? alsoKeepPath, CancellationToken cancel,
        Func<bool> alreadyCached, out EvictedPipelines victims, Action? validateFiles = null, Func<string, bool>? staleImage = null)
    {
        string imageKeep = $"recipe:{keepPath}|";
        string videoKeep = $"video-recipe:{keepPath}|";
        string? imageAlso = alsoKeepPath is null ? null : $"recipe:{alsoKeepPath}|";
        string? videoAlso = alsoKeepPath is null ? null : $"video-recipe:{alsoKeepPath}|";
        // The budget decision, the cached variants it was made for, and whether the last wait ended on a lease release.
        bool evictSameCheckpoint = false, leaseReleased = false;
        List<string>? decidedFor = null;
        DateTime deadline = DateTime.UtcNow + PipelineLeaseWait;
        while (true)
        {
            // A cancelled request stops here, so it cannot hold the other requests behind it for the whole lease wait.
            cancel.ThrowIfCancellationRequested();
            IDisposable turn = AcquireConstructionTurn(cancel);
            try
            {
                // A wait may outlive a file replacement. Check again before choosing victims, outside the cache lock.
                validateFiles?.Invoke();
                List<string> sameCheckpoint;
                long residentBytes = 0;
                lock (_pipelineCacheLock)
                {
                    if (alreadyCached())
                    {
                        // Another request built this key while this one waited for its turn, so nothing is evicted for it.
                        victims = new EvictedPipelines([], []);
                        return turn;
                    }
                    sameCheckpoint = _recipePipelines.Keys.Where(k => k.StartsWith(imageKeep, FileSystemPathIdentity.Comparison))
                        .Concat(_videoRecipePipelines.Keys.Where(k => k.StartsWith(videoKeep, FileSystemPathIdentity.Comparison)))
                        .ToList();
                    foreach ((string cachedKey, long measured) in _residentBytes)
                    {
                        if (cachedKey.StartsWith(imageKeep, FileSystemPathIdentity.Comparison)
                            || cachedKey.StartsWith(videoKeep, FileSystemPathIdentity.Comparison))
                        {
                            residentBytes = Math.Max(residentBytes, measured);
                        }
                    }
                }
                // Read under the turn, and again once a lease is released or the cached variants change. Not on each one-second
                // cancellation poll: every read trims the pool while the lease holder is still generating.
                if (decidedFor is null || leaseReleased || !decidedFor.SequenceEqual(sameCheckpoint, FileSystemPathIdentity.Comparer))
                {
                    evictSameCheckpoint = sameCheckpoint.Count > 0 && SameCheckpointBudgetTight(keepPath, residentBytes);
                    decidedFor = sameCheckpoint;
                }
                lock (_pipelineCacheLock)
                {
                    List<string> imageVictims = PipelineEvictionPolicy.SelectVictims(_recipePipelines.Keys, imageKeep, imageAlso, evictSameCheckpoint);
                    List<string> videoVictims = PipelineEvictionPolicy.SelectVictims(_videoRecipePipelines.Keys, videoKeep, videoAlso, evictSameCheckpoint);
                    imageVictims.RemoveAll(_keptPipelines.Contains);
                    videoVictims.RemoveAll(_keptPipelines.Contains);
                    // Retention protects an unchanged model. Replaced files still wait for every active lease.
                    if (staleImage is not null)
                    {
                        foreach (string cachedKey in _recipePipelines.Keys)
                        {
                            if (cachedKey.StartsWith(imageKeep, FileSystemPathIdentity.Comparison) && staleImage(cachedKey)
                                && !imageVictims.Contains(cachedKey))
                            {
                                imageVictims.Add(cachedKey);
                            }
                        }
                    }
                    string? busy = imageVictims.Concat(videoVictims).FirstOrDefault(IsLeasedUnderLock);
                    if (busy is null)
                    {
                        victims = RemoveVictims(imageVictims, videoVictims);
                        return turn;
                    }
                    // The turn is given back before waiting. The request holding this pipeline may need the turn to build a model of its
                    // own, and holding it across the wait would stall both requests until the lease wait ran out.
                    turn.Dispose();
                    TimeSpan remaining = deadline - DateTime.UtcNow;
                    if (remaining <= TimeSpan.Zero)
                    {
                        throw new HartsyInferenceException($"Pipeline '{busy}' is still serving a request, so this model switch cannot evict it. Retry when that request finishes.");
                    }
                    // Wakes at least once a second, so a cancellation is seen even when no lease is released. The lease check and the wait
                    // share one lock hold, so a release between them cannot be missed.
                    leaseReleased = Monitor.Wait(_pipelineCacheLock, TimeSpan.FromSeconds(Math.Min(1.0, remaining.TotalSeconds)));
                }
            }
            catch
            {
                turn.Dispose();
                throw;
            }
        }
    }

    /// <summary>Takes the one construction turn every miss shares. Waiting for it ends when the request is cancelled.</summary>
    private IDisposable AcquireConstructionTurn(CancellationToken cancel)
    {
        _constructionGate.Wait(cancel);
        return new PipelineLease(ConstructionTurnKey, _ => _constructionGate.Release());
    }

    /// <summary>Whether any image or video pipeline is cached.</summary>
    private bool HasCachedPipelines()
    {
        lock (_pipelineCacheLock)
        {
            return _recipePipelines.Count > 0 || _videoRecipePipelines.Count > 0;
        }
    }

    /// <summary>Takes the chosen victims out of the cache. Runs under <see cref="_pipelineCacheLock"/>.</summary>
    private EvictedPipelines RemoveVictims(List<string> imageVictims, List<string> videoVictims)
    {
        List<KeyValuePair<string, IRecipePipeline>> images = new(imageVictims.Count);
        foreach (string victim in imageVictims)
        {
            images.Add(new KeyValuePair<string, IRecipePipeline>(victim, _recipePipelines[victim].Pipeline));
            _recipePipelines.Remove(victim);
            _residentBytes.Remove(victim);
            _keptPipelines.Remove(victim);
        }
        List<KeyValuePair<string, IVideoRecipePipeline>> videos = new(videoVictims.Count);
        foreach (string victim in videoVictims)
        {
            videos.Add(new KeyValuePair<string, IVideoRecipePipeline>(victim, _videoRecipePipelines[victim]));
            _videoRecipePipelines.Remove(victim);
            _residentBytes.Remove(victim);
            _keptPipelines.Remove(victim);
        }
        // Consume the pending recovery only once all old instances have left the caches. A failed gate
        // attempt leaves it set so the next lookup or final lease release can try again.
        if (_recipePipelines.Count == 0 && _videoRecipePipelines.Count == 0) _pendingGenerationSweep = false;
        return new EvictedPipelines(images, videos);
    }

    /// <summary>Whether the free device memory is too small to keep another variant of this checkpoint cached.</summary>
    private bool SameCheckpointBudgetTight(string checkpointPath, long measuredResidentBytes)
    {
        long checkpointBytes = LinkedFileLength.OrZero(checkpointPath);
        long estimatedBytes = PipelineEvictionPolicy.EstimateVariantBytes(measuredResidentBytes, checkpointBytes);
        long freeBytes = FreeAfterTrim(EnsureBackend());
        bool fits = PipelineEvictionPolicy.FitsBesideCached(freeBytes, estimatedBytes);
        string basis = measuredResidentBytes > 0 ? "measured" : "from the checkpoint file";
        Logs.Info($"[Engine] Pipeline cache: {ByteFormat.Mb(freeBytes)} free, a variant needs about {ByteFormat.Mb(estimatedBytes)} ({basis}) — "
            + (fits ? "keeping cached variants of it." : "evicting idle variants of it."));
        return !fits;
    }

    /// <summary>Reads the machine's host memory for the check before construction; a test replaces it to judge any machine.</summary>
    internal Func<Planning.Memory.HostMemoryReading> HostMemoryProbe { get; set; } = Planning.Memory.HostMemoryReading.Read;

    /// <summary>Describes the device for the check before construction; a test replaces it to place a run as streamed or resident.</summary>
    internal Func<IBackend, VramPolicy, Planning.Memory.HostMemoryDevice> HostDeviceProbe { get; set; } = HostDevice;

    /// <summary>Refuses a streamed generation whose host copies cannot fit this machine, and warns when it will page, before any of its
    /// weights load (<see cref="Planning.Memory.HostMemoryPreflight"/>).</summary>
    private MemoryReservation? ReserveRecipe(ModelSpec spec, IBackend backend, VramPolicy policy, MemoryEstimateRequest geometry,
        MemoryPolicy memory, bool cached, CancellationToken cancel, PlacementConfig? effective = null) =>
        RecipeMemoryAdmission.Admit(spec, geometry, HostMemoryProbe(), HostDeviceProbe(backend, policy), backend,
            memory, effective ?? RecipePlacement, cached, IdleResidentBytes(), cancel, EnsureBackend);

    /// <summary>Measured device allocations of idle recipe pipelines. A construction must verify how much was actually released.</summary>
    internal long IdleResidentBytes()
    {
        lock (_pipelineCacheLock)
        {
            return _residentBytes.Where(pair => IsReclaimableUnderLock(pair.Key)).Sum(static pair => pair.Value);
        }
    }

    private void RecheckRecipe(MemoryReservation? reservation, IBackend backend, long free, MemoryPolicy memory, CancellationToken cancel)
    {
        cancel.ThrowIfCancellationRequested();
        if (reservation is null) return;
        HostMemoryReading machine = HostMemoryProbe();
        if (machine.LoadRoom(memory.AllowsStorage) is long available)
            reservation.Recheck("host", Math.Max(0, available - (memory.RamReserveBytes ?? 0)));
        reservation.Recheck("commit", machine.AvailableCommitBytes);
        if (memory.PinnedRamLimitBytes is long limit) reservation.Recheck("pinned", Math.Max(0, limit - machine.PinnedBytes));
        if (backend.Device.IsGpu) reservation.Recheck(backend.DeviceKey, Math.Max(0, free - (memory.VramReserveBytes ?? 0)));
        foreach (IBackend secondary in _placementBackends.Values)
        {
            if (secondary.Device.IsGpu)
                reservation.Recheck(secondary.DeviceKey, RecipeMemoryAdmission.SecondaryRoom(secondary).Room);
        }
    }

    /// <summary><paramref name="backend"/>'s device with its usable memory; a device that does not report its memory reads as zero,
    /// which the check takes as resident.</summary>
    private static Planning.Memory.HostMemoryDevice HostDevice(IBackend backend, VramPolicy policy)
    {
        long device;
        try
        {
            device = backend.GetVramInfo().TotalBytes;
        }
        catch (Exception unread) when (unread is not OperationCanceledException)
        {
            Logs.Debug($"[HostMemory] The device memory is not readable ({unread.Message}); the placement is taken as resident.");
            device = 0;
        }
        return Planning.Memory.HostMemoryDevice.Of(backend, Math.Max(0, device - PlacementPlanner.PerDeviceReserveBytes), policy);
    }

    /// <summary>Free device memory after the pool hands back its cached blocks, so a reading shows what is actually held.</summary>
    private static long FreeAfterTrim(IBackend backend)
    {
        backend.TrimMemoryPool();
        return backend.FreeMemoryBytes();
    }

    internal readonly struct RecipeOperation(InferenceEngine engine) : IDisposable
    {
        public void Dispose() => engine.EndRecipeOperation();
    }

    private bool RecipesBusyUnderLock => _freeingMemory || _recipeOperations != 0 || _pipelineLeases.Count != 0;

    /// <summary>Keeps backend and placement stable from the first device lookup until a recipe lease takes over.</summary>
    internal RecipeOperation BeginRecipeOperation() => BeginRecipeOperation(releasing: false);

    private RecipeOperation BeginRecipeOperation(bool releasing)
    {
        lock (_pipelineCacheLock)
        {
            // A live lease already protects a release. It must be able to finish during shutdown.
            if (!releasing)
            {
                ObjectDisposedException.ThrowIf(_decisionShutdown is null, this);
                if (_resettingRecipes || _freeingMemory)
                    throw new ModelUnloadedException("The engine is releasing its models. Retry after the release.");
            }
            _recipeOperations++;
            return new RecipeOperation(this);
        }
    }

    private void EndRecipeOperation(bool freeingMemory = false)
    {
        lock (_pipelineCacheLock)
        {
            if (freeingMemory) _freeingMemory = false;
            else _recipeOperations--;
            if (!RecipesBusyUnderLock) _recipeDrain?.TrySetResult();
        }
    }

    /// <summary>Takes a lease on a cached pipeline. Runs under <see cref="_pipelineCacheLock"/>.</summary>
    private IDisposable AcquireLeaseUnderLock(string key, string? retention)
    {
        if (retention == "keep") _keptPipelines.Add(key);
        _pipelineLeases[key] = _pipelineLeases.TryGetValue(key, out int held) ? held + 1 : 1;
        return new PipelineLease(key, retention == "unload" ? ReleaseAndUnloadPipeline : ReleasePipelineLease);
    }

    private void ReleasePipelineLease(string key)
    {
        using RecipeOperation release = BeginRecipeOperation(releasing: true);
        bool recover;
        lock (_pipelineCacheLock)
        {
            ReleaseLeaseUnderLock(key);
            recover = !DeferSweepUnderLock();
        }
        if (recover) RecoverGenerationMemory(ownsDevices: false);
    }

    /// <summary>Only the last user can remove the pipeline. Take the construction turn before the device gate,
    /// as a switch does, so a new upload cannot race the outgoing pipeline's device cleanup.</summary>
    private void ReleaseAndUnloadPipeline(string key)
    {
        using RecipeOperation release = BeginRecipeOperation(releasing: true);
        using IDisposable turn = AcquireConstructionTurn(CancellationToken.None);
        EvictedPipelines victims;
        bool audio = HasResidentAudio;
        lock (_pipelineCacheLock)
        {
            if (!ReleaseLeaseUnderLock(key)) return;
            victims = !DeferSweepUnderLock() && !audio
                ? RemoveVictims([.. _recipePipelines.Keys], [.. _videoRecipePipelines.Keys])
                : RemoveVictims(_recipePipelines.ContainsKey(key) ? [key] : [], _videoRecipePipelines.ContainsKey(key) ? [key] : []);
        }
        if (victims.Count == 0) return;
        using IDisposable gate = DeviceGate.AcquireAll(GateBackends());
        ReleaseEvicted(victims);
    }

    private bool ReleaseLeaseUnderLock(string key)
    {
        if (!_pipelineLeases.TryGetValue(key, out int held)) return false;
        if (held == 1) _pipelineLeases.Remove(key);
        else _pipelineLeases[key] = held - 1;
        Monitor.PulseAll(_pipelineCacheLock);
        return held == 1;
    }

    private bool IsReclaimableUnderLock(string key) => !IsLeasedUnderLock(key) && !_keptPipelines.Contains(key);

    private bool IsLeasedUnderLock(string key) => _pipelineLeases.TryGetValue(key, out int held) && held > 0;

    /// <summary>Disposes evicted pipelines. A victim that throws is still dropped: left cached half-disposed, every later switch would pick it again.</summary>
    private void DisposeVictims(EvictedPipelines victims, ref List<Exception>? failures)
    {
        foreach (KeyValuePair<string, IRecipePipeline> victim in victims.Images)
        {
            ReleaseLogged($"pipeline '{victim.Key}'", victim.Value.Dispose, ref failures);
        }
        foreach (KeyValuePair<string, IVideoRecipePipeline> victim in victims.Videos)
        {
            ReleaseLogged($"pipeline '{victim.Key}'", victim.Value.Dispose, ref failures);
        }
    }

    /// <summary>Disposes the pipelines a model switch removed from the cache, then returns their device memory to the driver. The
    /// caller holds the device gate: a model switch runs inside its construction, so the device release needs no gate of its own.</summary>
    private void ReleaseEvicted(EvictedPipelines victims)
    {
        if (victims.Count == 0)
        {
            return;
        }

        List<Exception>? failures = null;
        DisposeVictims(victims, ref failures);
        // Disposal only drops the PIPELINE's references — the backend's device weight cache still holds the
        // promoted copies (keyed by Tensor, strong refs), so Dispose+GC+Trim alone freed ~nothing (measured
        // 2026-07-23: Z-Image still at 0.4% free after "evicting" Krea2's 13 GB). When the switch leaves NO
        // cached recipe pipelines (the normal one-model-at-a-time case), sweep the backend's caches outright —
        // weights/casts/activations all belonged to the victims. When same-checkpoint variants survive, the
        // sweep would nuke their resident weights too, so fall back to the soft release (they re-upload).
        GC.Collect();
        GC.WaitForPendingFinalizers();
        GC.Collect();
        try
        {
            if (_recipePipelines.Count == 0 && _videoRecipePipelines.Count == 0 && !HasResidentAudio)
            {
                _backend?.FreeAllDeviceMemory();
            }
            else
            {
                _backend?.TrimMemoryPool();
            }
        }
        catch (Exception ex)
        {
            Logs.Warning($"[Engine] Device release after model-switch eviction failed: {ex.Message}");
        }
        // The victims' weights also live on any placement backends they used (CFG-parallel replica, TE/VAE,
        // shard stages) — without this sweep each model switch stacked another full replica on the second GPU.
        foreach (IBackend extra in _placementBackends.Values)
        {
            try
            {
                if (_recipePipelines.Count == 0 && _videoRecipePipelines.Count == 0 && !HasResidentAudio)
                {
                    extra.FreeAllDeviceMemory();
                }
                else
                {
                    extra.TrimMemoryPool();
                }
            }
            catch (Exception ex)
            {
                Logs.Warning($"[Engine] Placement-backend release after model-switch eviction failed: {ex.Message}");
            }
        }
        // Host side: the victims' weight buffers are freed by now, but glibc keeps their arena heaps resident,
        // so family rotation ratchets anon RSS into the cgroup cap. See HostMemory.Trim.
        HostMemory.TrimAndLog("model-switch eviction");
        Logs.Info($"[Engine] Model switch: evicted {victims.Count} resident pipeline(s).");
    }

    /// <inheritdoc/>
    public void FreeMemory()
    {
        // A free between jobs never waits on a recipe request and never disposes a pipeline one holds. While any pipeline is leased, the
        // free is skipped and logged; the next free after that request finishes releases everything. The device release below
        // keeps its own timed gate, so a job that outlasts that wait keeps its device memory. Services such as mesh and
        // decisions drain their own running work before disposing pipelines.
        lock (_pipelineCacheLock)
        {
            if (RecipesBusyUnderLock || _resettingRecipes || _decisionShutdown is null)
            {
                Logs.Warning("[Engine] Free memory skipped: a request is still using a loaded pipeline. Retry when it finishes.");
                return;
            }
            // Keep admission closed until the final device sweep. A pipeline constructed after the
            // cache is emptied would otherwise lose its weights before the first generation.
            _freeingMemory = true;
        }
        try
        {
            ReleaseLoaded(disposeBackend: false);
        }
        finally
        {
            EndRecipeOperation(freeingMemory: true);
        }
    }

    /// <summary>Switches an idle engine or closes admission permanently when neither setting was supplied.</summary>
    private void ResetLoaded(string? selector = null, PlacementConfig? placement = null)
    {
        bool closing = selector is null && placement is null;
        CancellationTokenSource previous;
        string? selected = null;
        lock (_pipelineCacheLock)
        {
            if (_decisionShutdown is null)
            {
                ObjectDisposedException.ThrowIf(!closing, this);
                return;
            }
            previous = _decisionShutdown;
            if (closing)
            {
                Volatile.Write(ref _decisionShutdown, null);
                // A switch may itself be disposing a pipeline whose callbacks request shutdown.
                // Let that switch finish the teardown rather than recursively disposing the pipeline.
                if (_resettingRecipes) return;
                if (RecipesBusyUnderLock)
                    _recipeDrain = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            }
            else
            {
                if (_resettingRecipes) throw new RecipeInUseException();
                if (placement == _placement) return;
                // Validate against the same device pair this switch will publish, before closing admission.
                selected = selector is null ? _backendSelector : MemoryDevices.Primary(selector, MemoryPolicy);
                if (MemoryPolicy is not null && (placement is not null || !_placement.IsSingle))
                    MemoryDevices.ValidatePlacement(MemoryPolicy, selected, placement ?? _placement);
                if (RecipesBusyUnderLock) throw new RecipeInUseException();
                _resettingRecipes = true;
            }
        }
        // No lock is held across callbacks, service drains or device gates.
        using (previous)
        {
            if (closing)
            {
                previous.Cancel();
                if (_recipeDrain is null) FinishShutdown();
                else _ = FinishShutdownAfterRecipesAsync(_recipeDrain.Task);
                return;
            }
            try
            {
                previous.Cancel();
                if (placement is not null) _placement = placement;
                else
                {
                    RequestedBackend = selector!;
                    _backendSelector = selected!;
                }
                ReleaseLoaded(disposeBackend: true);
            }
            finally
            {
                lock (_pipelineCacheLock)
                {
                    if (_decisionShutdown is null) _constructionGate.Dispose();
                    else Volatile.Write(ref _decisionShutdown, new CancellationTokenSource());
                    _resettingRecipes = false;
                }
            }
        }
    }

    // A conversation can hold a lease between requests and release it from inside a device gate.
    // Never wait for it in Dispose or run teardown inline on the last lease owner's thread.
    private async Task FinishShutdownAfterRecipesAsync(Task drained)
    {
        await drained.ConfigureAwait(ConfigureAwaitOptions.ForceYielding);
        try { FinishShutdown(); }
        catch (Exception ex) { Logs.Error("[Engine] Deferred shutdown after the last recipe failed.", ex); }
    }

    /// <summary>Drops every loaded model across all modalities. With <paramref name="disposeBackend"/> the device goes
    /// too (teardown / backend switch); without it the backend survives and just has its device memory released, which
    /// is the "free memory" a host asks for between jobs.</summary>
    private void ReleaseLoaded(bool disposeBackend)
    {
        // Every step runs even when an earlier one throws: a failed dispose must not strand the device memory, the
        // services or the backend behind it.
        List<Exception>? failures = null;
        EvictedPipelines taken;
        lock (_pipelineCacheLock)
            taken = RemoveVictims([.. _recipePipelines.Keys], [.. _videoRecipePipelines.Keys]);
        DisposeVictims(taken, ref failures);
        // IsValueCreated throughout, so releasing memory never forces a service (and its caches) into existence.
        if (_vision.IsValueCreated)
            ReleaseLogged("the vision service", _vision.Value.Dispose, ref failures);
        // RestoreService caches the SeedVR2 pipeline + mmap-backed weight loaders bound to the backend.
        if (_restore.IsValueCreated)
            ReleaseLogged("the restore pipeline", _restore.Value.ReleasePipeline, ref failures);
        // A restore placed on another device keeps its weights and its device context in that service; the teardown below disposes them.
        // The mesh service first: a TRELLIS.2 or Pixal3D run it waits for can still load the shared matting model, which the preparation service releases after.
        if (_mesh.IsValueCreated)
            ReleaseLogged("the mesh service", _mesh.Value.Dispose, ref failures);
        if (_meshPreparation.IsValueCreated)
            ReleaseLogged("the mesh image preparation", _meshPreparation.Value.Dispose, ref failures);
        if (_world.IsValueCreated)
            ReleaseLogged("the world service", _world.Value.Dispose, ref failures);
        // TextService owns its own per-device backends and multi-GB dequantized host buffers, so it must be released
        // explicitly — nothing else here reaches its slots.
        if (_text.IsValueCreated)
            ReleaseLogged("the text service", _text.Value.Dispose, ref failures);
        // EmbeddingService's cached DecoderEmbeddingModels hold device-resident weights bound to the backend
        // being torn down/switched — same reasoning as TextService above.
        if (_embeddings.IsValueCreated)
            ReleaseLogged("the embedding service", _embeddings.Value.Dispose, ref failures);
        if (_signals.IsValueCreated)
            ReleaseLogged("the signal service", _signals.Value.Dispose, ref failures);
        // Audio pipelines are cached per-engine by the audio runtime; drop THIS engine's so none outlives the backend
        // it was constructed against. Other engines' resident audio models are untouched.
        if (_audioRuntime.IsValueCreated)
            ReleaseLogged("the audio models", () => _audioRuntime.Value.UnloadAll(AudioUnloadWaitSeconds), ref failures);
        // Before the teardown gate: a restore holds its service's slot and then the device gate, so waiting on the slot while
        // holding the gate would deadlock with it.
        if (disposeBackend && _restore.IsValueCreated)
            ReleaseLogged("the restore devices", _restore.Value.DisposeDeviceBackends, ref failures);
        // A decision admitted between clearing the cache and releasing the device would reopen on the old backend.
        if (disposeBackend)
        {
            DecisionExecution.Wait();
        }
        else if (!DecisionExecution.Wait(DeviceReleaseWait))
        {
            Logs.Warning("[Engine] A decision is still running. Skipped releasing its models and device memory.");
            return;
        }
        try
        {
            if (_decisions.IsValueCreated)
                ReleaseLogged("the decision service", _decisions.Value.ReleaseCached, ref failures);
            ReleaseBackends(disposeBackend, failures);
        }
        finally
        {
            DecisionExecution.Release();
        }
    }

    private void ReleaseBackends(bool disposeBackend, List<Exception>? failures)
    {
        if (disposeBackend)
        {
            using (IDisposable gate = AcquireForTeardown())
            {
                foreach (IBackend extra in _placementBackends.Values)
                    ReleaseLogged("a placement backend", extra.Dispose, ref failures);
                _placementBackends.Clear();
                if (_backend is not null)
                    ReleaseLogged("the backend", _backend.Dispose, ref failures);
                _backend = null;
            }
            // Teardown callers must know something leaked; a between-jobs free has already logged each failure.
            if (failures is not null)
                throw new AggregateException("The engine released everything it could, but some items failed to dispose.", failures);
            return;
        }
        // Disposal only drops host references; the promoted GPU copies are freed on the finalizer queue, so force it
        // before asking the driver for the memory back or the card stays full.
        GC.Collect();
        GC.WaitForPendingFinalizers();
        GC.Collect();
        ReleaseDeviceMemory();
        HostMemory.TrimAndLog("free-memory sweep");
    }

    /// <summary>The device gate for a teardown, taken once the jobs on the devices have stopped.</summary>
    /// <remarks>Teardown must not hang on a wedged job, and must not free memory under one either. So after the wait
    /// it refuses new ops on every owned backend: the job's op in flight finishes and its next one throws
    /// <see cref="ObjectDisposedException"/>, which ends the job and frees the gate. A job still holding the gate
    /// after a second wait is not inside an op on these backends (an op would have been refused), and each backend's
    /// dispose takes its residency lock, so teardown still never runs under an op.</remarks>
    private IDisposable AcquireForTeardown()
    {
        if (DeviceGate.TryAcquireAll(OwnedBackends(), DeviceReleaseWait, out IDisposable gate))
            return gate;
        Logs.Warning($"[Engine] A job still held the device after {DeviceReleaseWait.TotalSeconds:0}s; stopping it at "
            + "its next op before disposing the backend.");
        foreach (IBackend? backend in OwnedBackends())
            backend?.RefuseNewOps();
        if (DeviceGate.TryAcquireAll(OwnedBackends(), DeviceReleaseWait, out gate))
            return gate;
        Logs.Warning("[Engine] The job still held the device after being stopped; disposing the backend between its ops.");
        return gate;
    }

    /// <summary>The primary and every placement backend this engine has already built, without building any.</summary>
    private IEnumerable<IBackend?> OwnedBackends() => [_backend, .. _placementBackends.Values, .. RestoreDeviceBackends()];

    /// <summary>The backends SeedVR restores placed on other devices, when the restore service exists.</summary>
    private IEnumerable<IBackend> RestoreDeviceBackends() =>
        _restore.IsValueCreated ? _restore.Value.DeviceBackends : Array.Empty<IBackend>();

    /// <summary>Returns every owned backend's device memory, under the device gate every job holds.</summary>
    /// <remarks>Services and audio runners are released before this, and a request that arrives after them runs under
    /// the gate — an audio job takes it inside its generation lock, so the gap between the audio unload and this
    /// sweep is exactly where one starts. Sweeping without the gate emptied the residency cache under that job's
    /// lookups. A device still busy when the wait runs out is skipped: its memory is in use by that job anyway.</remarks>
    private void ReleaseDeviceMemory()
    {
        if (!DeviceGate.TryAcquireAll(OwnedBackends(), DeviceReleaseWait, out IDisposable gate))
        {
            Logs.Warning($"[Engine] A job still held the device after {DeviceReleaseWait.TotalSeconds:0}s; "
                + "skipped releasing its device memory rather than release it under that job.");
            return;
        }
        using (gate)
        {
            try
            {
                _backend?.FreeAllDeviceMemory();
                _backend?.TrimMemoryPool();
            }
            catch (Exception ex)
            {
                Logs.Warning($"[Engine] Releasing device memory failed: {ex.Message}");
            }
            foreach (IBackend extra in _placementBackends.Values)
            {
                try
                {
                    extra.FreeAllDeviceMemory();
                    extra.TrimMemoryPool();
                }
                catch (Exception ex)
                {
                    Logs.Warning($"[Engine] Releasing a placement backend's device memory failed: {ex.Message}");
                }
            }
            foreach (IBackend restoreDevice in RestoreDeviceBackends())
            {
                try
                {
                    restoreDevice.FreeAllDeviceMemory();
                    restoreDevice.TrimMemoryPool();
                }
                catch (Exception ex)
                {
                    Logs.Warning($"[Engine] Releasing a restore device's memory failed: {ex.Message}");
                }
            }
        }
    }

    /// <summary>Runs one release step of a sweep, logging and collecting its failure instead of letting it abort the rest.</summary>
    private static void ReleaseLogged(string what, Action release, ref List<Exception>? failures)
    {
        try
        {
            release();
        }
        catch (Exception ex)
        {
            Logs.Error($"[Engine] Releasing {what} failed; continuing with the rest.", ex);
            (failures ??= new List<Exception>()).Add(ex);
        }
    }

    /// <summary>Closes admission. A running recipe or open session keeps its model and backend until the last lease ends.</summary>
    public void Dispose() => ResetLoaded();

    private void FinishShutdown()
    {
        try
        {
            ReleaseLoaded(disposeBackend: true);
        }
        finally
        {
            _constructionGate.Dispose();
        }
    }
}
