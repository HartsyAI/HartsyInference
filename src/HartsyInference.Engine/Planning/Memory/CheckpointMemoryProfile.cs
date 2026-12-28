using System.Collections.Concurrent;
using HartsyInference.Core.Tensors;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Engine.Catalog;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.Engine.Variants;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.Quant;
using HartsyInference.ModelAssets.Registry;

namespace HartsyInference.Engine.Planning.Memory;

/// <summary>Everything about a model's memory that does not depend on the request or the device, read once from its
/// checkpoint header(s) and cached for the life of the process.</summary>
/// <remarks><para>Keyed by the spec's identity plus the checkpoint's size and modification time, so replacing a file on
/// disk is picked up on the next call while every other call is a dictionary hit. The key also holds the build each side
/// model with several builds has in use (<see cref="SideModels.Choices"/>), so the encoder a setting selects is the one
/// sized. Values are <see cref="Lazy{T}"/> so concurrent first requests for one model read its header once, not once each.</para>
/// <para>Unbounded by design: one entry per distinct checkpoint a process has been asked about, each a few dtype
/// buckets — the model library, not the request volume, sets the size.</para></remarks>
internal sealed class CheckpointMemoryProfile
{
    /// <summary>Generic denoiser working-memory floor for families that have not described their own.</summary>
    private const long GenericActivationBaseBytes = 1L << 30;

    /// <summary>Generic denoiser working memory per output pixel (x frames x batch). Coarse on purpose: it only has to
    /// rank a large video request above a still image; families that need precision describe themselves.</summary>
    private const long GenericActivationBytesPerPixel = 64;

    /// <summary>Generic decode working-memory floor.</summary>
    private const long GenericDecodeBaseBytes = 512L << 20;

    /// <summary>Generic decode working memory per output pixel: F32 feature maps at the VAE's widest stage.</summary>
    private const long GenericDecodeBytesPerPixel = 32;

    /// <summary>Text-encode working memory beside the encoder weights: one short sequence, dwarfed by the weights.</summary>
    internal const long TextEncodeActivationBytes = 512L << 20;

    /// <summary>Blocks the streaming window holds at once while streaming: the default prefetch depth plus two, the same count
    /// <see cref="Core.Memory.Vram.Streaming.StreamingWindow"/> reserves. The controller uploads block k + prefetchAhead before it evicts k - 1.</summary>
    internal const int StreamWindowBlocks = Core.Memory.Vram.Streaming.BlockStreamingOptions.DefaultPrefetchAhead + 2;

    /// <summary>Host memory a GPU run holds beside its weights: the CUDA context and the cuBLAS and cuDNN libraries with their host buffers.</summary>
    internal const long HostRuntimeBytes = 1536L << 20;

    private static readonly ConcurrentDictionary<ProfileKey, Lazy<CheckpointMemoryProfile>> Cache = new();

    private CheckpointMemoryProfile(string familyId, int defaultFrames, MemoryCapabilities capabilities,
        CheckpointWeightInventory checkpoint, CheckpointWeightInventory? textEncoder, CheckpointWeightInventory? vae,
        RecipeMemoryModel? model, HostMemoryModel? hostModel, CheckpointWeightInventory hostCheckpoint)
    {
        HostModel = hostModel;
        HostCheckpoint = hostCheckpoint;
        FamilyId = familyId;
        DefaultFrames = defaultFrames;
        Capabilities = capabilities;
        Checkpoint = checkpoint;
        TextEncoder = textEncoder;
        Vae = vae;
        Model = model;
    }

    /// <summary>The family the spec resolved to.</summary>
    public string FamilyId { get; }

    /// <summary>The frame count a request that leaves it unset generates: the video recipe's default, 1 for images.</summary>
    public int DefaultFrames { get; }

    /// <summary>The memory behaviours the family's recipe wires.</summary>
    public MemoryCapabilities Capabilities { get; }

    /// <summary>Exact resident DiT weights for layouts whose loader can consume the projected ranges.</summary>
    internal DitStageProfile? DitStages { get; private init; }

    internal bool StagesAllWeights => Model?.StagedWeightType is not null;

    /// <summary>The CPU-only load minimum for the single-file SD1.5 recipe.</summary>
    internal Sd15CpuProfile? Sd15Cpu { get; private init; }

    internal bool HasWanSideModels => Model is not null && Vae?.Has(MemoryComponent.Vae) == true
        && TextEncoder?.Has(MemoryComponent.TextEncoder) == true;

    /// <summary>A declared, separately staged component whose header could not be sized. The loader may fetch
    /// it during construction, so the partial totals cannot establish a fit.</summary>
    internal string? MissingStagedComponent => UsesPixVidEncoder && PixVidEncoder is null
        ? $"PixVid umT5 '{SideModels.Umt5Xxl.FileName}'"
        : MovieRoll is not null && Vae is null ? $"MovieRoll VAE '{SideModels.MovieRollVae.FileName}'"
        : MovieRoll is not null && MovieRollEncoder is null ? $"MovieRoll text encoder '{SideModels.Qwen25Vl7BHunyuan.FileName}'"
        : StagesAllWeights && Model?.Vae is { } asset && Vae is null ? $"VAE '{asset.FileName}'" : null;

    internal bool UsesPixVidEncoder { get; private init; }
    // This loader has verified geometry formulas but an incomplete side-model inventory. Keep HeaderOnly.
    private MovieRollRecipe? MovieRoll { get; init; }
    private HunyuanQwenWeights? MovieRollEncoder { get; init; }
    private long MovieRollDecoderBytes { get; init; }

    private bool UsesAuraFlow => FamilyId.Equals("auraflow", StringComparison.OrdinalIgnoreCase);
    internal bool TracksDenoiserRetention => UsesPixVidEncoder || UsesAuraFlow || Model?.RetainDenoiser is not null;
    private FastFramesEncoder? PixVidEncoder { get; init; }
    private readonly object _sidecarLock = new();
    private (string Path, long Length, DateTime Written, CheckpointMemoryProfile Profile)? _resolvedSidecar;

    private CheckpointWeightInventory Checkpoint { get; }

    private CheckpointWeightInventory? TextEncoder { get; }

    private CheckpointWeightInventory? Vae { get; }

    private RecipeMemoryModel? Model { get; }

    private HostMemoryModel? HostModel { get; }

    /// <summary>The checkpoint as the recipe loads it: every shard when the spec names one shard file, which <see cref="Checkpoint"/>
    /// reads alone.</summary>
    private CheckpointWeightInventory HostCheckpoint { get; }

    /// <summary>Return a host-only route only when the recipe declares the storage for every component.</summary>
    internal static CheckpointMemoryProfile? ForStagedCpu(ModelSpec spec) =>
        ForCpu(spec) is { StagesAllWeights: true } profile ? profile : null;

    /// <summary>Read the CPU recipe header. Only selected recipes have complete CPU projections.</summary>
    internal static CheckpointMemoryProfile? ForCpu(ModelSpec spec)
    {
        if (spec.Modality is not (Modality.Image or Modality.Video) || string.IsNullOrEmpty(spec.LocalPath)) return null;
        try
        {
            return For(HostMemoryPreflight.ShardSetSpec(spec));
        }
        catch (Exception unreadable) when (unreadable is not (OperationCanceledException or OutOfMemoryException))
        {
            Core.Logging.Logs.Debug($"[HostMemory] No CPU estimate for {spec.Requested}: {unreadable.Message}");
            return null;
        }
    }

    /// <summary>The cached profile for <paramref name="spec"/>, reading its header(s) on first use only.</summary>
    /// <exception cref="FileNotFoundException">The spec names no readable checkpoint.</exception>
    public static CheckpointMemoryProfile For(ModelSpec spec)
    {
        ArgumentNullException.ThrowIfNull(spec);
        if (string.IsNullOrEmpty(spec.LocalPath))
        {
            throw new FileNotFoundException($"No local checkpoint for '{spec.Requested}' to estimate memory from.");
        }
        ProfileKey key = ProfileKey.For(spec);
        Lazy<CheckpointMemoryProfile> entry = Cache.GetOrAdd(key,
            _ => new Lazy<CheckpointMemoryProfile>(() => Build(spec), LazyThreadSafetyMode.ExecutionAndPublication));
        try
        {
            CheckpointMemoryProfile profile = entry.Value.WithLocalSidecar();
            // A resolved MovieRoll VAE owns a second, independent file stamp for its mandatory Qwen encoder.
            return profile.MovieRoll is not null && profile.Vae is not null ? profile.WithLocalSidecar() : profile;
        }
        catch
        {
            // A failed read (file mid-copy, permissions) must not be cached forever: drop it so the next call retries.
            Cache.TryRemove(new KeyValuePair<ProfileKey, Lazy<CheckpointMemoryProfile>>(key, entry));
            throw;
        }
    }

    /// <summary>Keep the immutable main inventory, but resolve a staged VAE or PixVid encoder in the caller's models
    /// root on every lookup. A download, replacement or removal must change the next admission decision.</summary>
    private CheckpointMemoryProfile WithLocalSidecar()
    {
        ModelAsset? asset = UsesPixVidEncoder ? SideModels.Umt5Xxl : StagesAllWeights ? Model?.Vae : null;
        if (MovieRoll is not null) asset = Vae is null ? SideModels.MovieRollVae : SideModels.Qwen25Vl7BHunyuan;
        if (asset is null) return this;
        lock (_sidecarLock)
        {
            try
            {
                FileInfo file = new(ModelDownloader.TargetPath(asset));
                if (!file.Exists)
                {
                    _resolvedSidecar = null;
                    return this;
                }
                if (_resolvedSidecar is { } cached && cached.Path == file.FullName
                    && cached.Length == file.Length && cached.Written == file.LastWriteTimeUtc)
                    return cached.Profile;

                _resolvedSidecar = null;
                long length = file.Length;
                DateTime written = file.LastWriteTimeUtc;
                CheckpointMemoryProfile resolved;
                if (UsesPixVidEncoder)
                {
                    if (FastFramesEncoder.Read(file.FullName) is not { } encoder) return this;
                    resolved = WithPixVidEncoder(encoder);
                }
                else if (MovieRoll is not null && Vae is not null)
                {
                    if (HunyuanQwenWeights.Read(file.FullName) is not { } encoder) return this;
                    resolved = new CheckpointMemoryProfile(FamilyId, DefaultFrames, Capabilities, Checkpoint,
                        TextEncoder, Vae, Model, HostModel, HostCheckpoint)
                    {
                        MovieRoll = this.MovieRoll,
                        MovieRollEncoder = encoder,
                        MovieRollDecoderBytes = this.MovieRollDecoderBytes,
                    };
                }
                else
                {
                    GroupedInt8Header header = GroupedInt8HeaderView.Apply(file.FullName, CheckpointHeader.Read(file.FullName));
                    CheckpointWeightInventory vae = CheckpointWeightInventory.FromFiles(
                        [(header.Descriptors.Values, MemoryComponent.Vae, header.DecodedWeights)]);
                    if (!vae.Has(MemoryComponent.Vae)) return this;
                    long decoder = 0;
                    if (MovieRoll is not null)
                    {
                        // LoadWeights constructs both halves in host F32, but only decoder.* is uploaded.
                        decoder = CheckpointWeightInventory.FromDescriptors(header.Descriptors.Values.Where(static tensor =>
                            tensor.Name.StartsWith("decoder.", StringComparison.Ordinal)), MemoryComponent.Vae)
                            .StagedBytes(MemoryComponent.Vae, DType.F32);
                        if (decoder == 0 || !header.Descriptors.Keys.Any(static key => key.StartsWith("encoder.", StringComparison.Ordinal)))
                            return this;
                    }
                    resolved = new CheckpointMemoryProfile(FamilyId, DefaultFrames, Capabilities, Checkpoint,
                        TextEncoder, vae, Model, HostModel, HostCheckpoint)
                    {
                        DitStages = this.DitStages,
                        MovieRoll = this.MovieRoll,
                        MovieRollDecoderBytes = decoder,
                    };
                }
                file.Refresh();
                if (!file.Exists || file.Length != length || file.LastWriteTimeUtc != written) return this;
                _resolvedSidecar = (file.FullName, length, written, resolved);
                return resolved;
            }
            catch (Exception unreadable) when (unreadable is not (OperationCanceledException or OutOfMemoryException))
            {
                Core.Logging.Logs.Debug($"[HostMemory] Cannot size sidecar '{asset.FileName}': {unreadable.Message}");
                return this;
            }
        }
    }

    internal CheckpointMemoryProfile WithPixVidEncoder(FastFramesEncoder encoder) =>
        UsesPixVidEncoder ? new CheckpointMemoryProfile(FamilyId, DefaultFrames, Capabilities, Checkpoint,
            TextEncoder, Vae, Model, HostModel, HostCheckpoint) { UsesPixVidEncoder = true, PixVidEncoder = encoder }
            : throw new InvalidOperationException("Only PixVid uses this encoder profile.");

    /// <summary>The generic allowance for one request item. A recipe with measured load sizes
    /// can still need this fallback when its denoiser has no geometry-specific workspace model.</summary>
    internal static long DefaultDenoiserWorkspace(MemoryEstimateRequest request) =>
        checked(GenericActivationBaseBytes + (long)Math.Max(1, request.Width) * Math.Max(1, request.Height)
            * Math.Max(1, request.Frames ?? 1) * GenericActivationBytesPerPixel);

    /// <summary>Use the same workspace allowances for the bundled header and the prepared AuraFlow tensors.
    /// Use F32 for the tile since the header alone cannot establish BF16 support. The optional larger
    /// full-resolution attempt and image encoder scratch remain outside this header estimate.</summary>
    internal static MemoryEstimate AuraFlowEstimate(MemoryEstimateRequest request, VramPolicy policy,
        long denoiser, long text, long vae) => new()
    {
        FamilyId = "auraflow",
        Accuracy = MemoryEstimateAccuracy.HeaderOnly,
        RetainDenoiser = RecipeMemoryAdmission.RequiresDenoiserRetention(policy),
        Phases =
        [
            new(MemoryComponent.TextEncoder, text, TextEncodeActivationBytes, 0, false),
            new(MemoryComponent.Denoiser, denoiser, checked(GenericActivationBaseBytes + request.Workload * GenericActivationBytesPerPixel), 0, false),
            new(MemoryComponent.Vae, vae, VaeDecoder.EstimateTiledDecodeBytes(VaeConfig.AuraFlow,
                Math.Max(1, request.Height / 8), Math.Max(1, request.Width / 8), DType.F32.SizeInBytes, Math.Max(1, request.Batch)), 0, false),
        ],
    };

    /// <summary>The estimate for one geometry, with weights sized for a device described by
    /// <paramref name="supportsResidentQuant"/>.</summary>
    public MemoryEstimate Estimate(MemoryEstimateRequest request, Func<DType, bool> supportsResidentQuant, VramPolicy? policy = null)
    {
        ArgumentNullException.ThrowIfNull(supportsResidentQuant);
        request = request with { Frames = request.Frames ?? DefaultFrames };
        if (Model?.ResolveGeometry is { } resolve) request = resolve(request);
        else if (request.VideoInput is not null)
            throw new NotSupportedException("Initial image dimensions require a Wan checkpoint with a verified resolution policy.");
        if (TracksDenoiserRetention)
            policy ??= VramPolicyResolver.Apply(VramPolicy.For(VramTier.Auto),
                RecipeMemoryAdmission.Overrides(null, request.Memory, request.Vram));
        if (UsesAuraFlow)
            return AuraFlowEstimate(request, policy!, Checkpoint.ResidentBytes(MemoryComponent.Denoiser, supportsResidentQuant),
                ComponentBytes(MemoryComponent.TextEncoder, TextEncoder, supportsResidentQuant),
                ComponentBytes(MemoryComponent.Vae, Vae, supportsResidentQuant));
        int batch = Math.Max(1, request.Batch);
        bool streamable = Capabilities.HasFlag(MemoryCapabilities.BlockStreaming);
        long denoiserActivation = Model is not null
            ? Model.DenoiserActivationBytes(request) * batch
            : GenericActivationBaseBytes + request.Workload * GenericActivationBytesPerPixel;
        long decodeActivation = Model?.VaeActivationBytes is { } decode
            ? decode(request) * batch
            : GenericDecodeBaseBytes + request.Workload * GenericDecodeBytesPerPixel;

        if (MovieRoll is not null)
        {
            (long sampler, long decoder) = MovieRoll.Workspaces(request, Core.Configuration.EngineKnobs.MovieRollKv.Value);
            denoiserActivation = checked(sampler * batch);
            decodeActivation = checked(decoder * batch);
        }

        List<MemoryPhase> phases = [];
        long textEncoderBytes = MovieRollEncoder?.PreloadBytes ?? PixVidEncoder?.PreloadBytes
            ?? ComponentBytes(MemoryComponent.TextEncoder, TextEncoder, supportsResidentQuant);
        if (textEncoderBytes > 0)
        {
            long activation = UsesPixVidEncoder ? PixVidRecipePipeline.EncoderActivationBytes : TextEncodeActivationBytes;
            phases.Add(new MemoryPhase(MemoryComponent.TextEncoder, textEncoderBytes, activation, 0, false));
        }
        long denoiserBytes = Model?.StagedWeightType is DType staged
            ? Checkpoint.StagedBytes(MemoryComponent.Denoiser, staged)
            : Checkpoint.ResidentBytes(MemoryComponent.Denoiser, supportsResidentQuant, Model?.DenoiserLoadedDType);
        phases.Add(new MemoryPhase(MemoryComponent.Denoiser, denoiserBytes, denoiserActivation,
            Checkpoint.DenoiserStreamFloorBytes(supportsResidentQuant, StreamWindowBlocks, Model?.DenoiserLoadedDType), streamable));
        long vaeBytes = MovieRoll is not null ? MovieRollDecoderBytes : ComponentBytes(MemoryComponent.Vae, Vae, supportsResidentQuant);
        if (request.WanExperts is { } pair)
        {
            if (pair.Missing is null)
            {
                denoiserBytes = pair.DeviceBytes;
                // LoadWanVae retains the encoder and decoder in F32.
                vaeBytes = Vae?.StagedBytes(MemoryComponent.Vae, DType.F32) ?? vaeBytes;
            }
            phases[^1] = new MemoryPhase(MemoryComponent.Denoiser, denoiserBytes, denoiserActivation, 0, false);
        }
        if (!UsesPixVidEncoder) phases.Add(new MemoryPhase(MemoryComponent.Vae, vaeBytes, decodeActivation, 0, false));

        return new MemoryEstimate
        {
            FamilyId = FamilyId,
            Phases = phases,
            Accuracy = Model is null ? MemoryEstimateAccuracy.HeaderOnly : MemoryEstimateAccuracy.Recipe,
            RetainDenoiser = UsesPixVidEncoder
                ? RecipeMemoryAdmission.RequiresDenoiserRetention(policy!)
                : request.WanExperts is null && Model?.RetainDenoiser?.Invoke(policy!) == true,
        };
    }

    /// <summary>The host memory a run holds: the weight copies the load makes, the weights it reads as file views, the runtime, and
    /// when <paramref name="streamed"/> the streaming window's host staging.</summary>
    /// <remarks>Each text encoder's token embedding is counted as an F32 copy, which the encoder loaders make. The denoiser's copies
    /// come from the recipe's <see cref="HostMemoryModel"/>; a family that declares none is counted with its denoiser mapped.</remarks>
    /// <param name="keepsNvfp4Packed">Whether the device multiplies NVFP4 natively, so the text encoder's groups stay packed file views.</param>
    public HostMemoryEstimate HostEstimate(bool streamed, bool keepsNvfp4Packed = false, WanExpertPair? pair = null, HostMemoryDevice? device = null)
    {
        List<HostMemoryPart> parts = [];
        if (Model?.StagedWeightType is DType target)
        {
            void Stage(string name, MemoryComponent component, CheckpointWeightInventory? side)
            {
                CheckpointWeightInventory? source = ComponentSource(component, HostCheckpoint, side);
                if (source is not null)
                    parts.Add(new HostMemoryPart(name, source.StagedBytes(component, target), source.StoredBytes(component)));
            }
            Stage("denoiser", MemoryComponent.Denoiser, null);
            Stage("text encoder", MemoryComponent.TextEncoder, TextEncoder);
            Stage("VAE", MemoryComponent.Vae, Vae);
            long staged = parts.Sum(static part => part.OwnedBytes);
            parts.Add(new HostMemoryPart("runtime", HostRuntimeBytes, 0));
            return new HostMemoryEstimate
            {
                Declared = true, Parts = parts, StagedBytes = staged, ClosesMappingsAfterLoad = true,
                OwnedBytes = checked(staged + HostRuntimeBytes),
                MappedBytes = parts.Sum(static part => part.MappedBytes),
            };
        }
        (long ditOwned, long ditMapped) = HostCheckpoint.HostBytes(MemoryComponent.Denoiser, HostModel?.DenoiserCopiedAs,
            HostModel?.DenoiserNvfp4As, embeddingToF32: false);
        bool firm = HostModel?.Refuses == true;
        if (pair is { Missing: null })
        {
            parts.Add(pair.High);
            parts.Add(pair.Low);
        }
        else parts.Add(new HostMemoryPart("denoiser", ditOwned, ditMapped, firm));
        CheckpointWeightInventory? encoder = HostCheckpoint.Has(MemoryComponent.TextEncoder) ? HostCheckpoint : TextEncoder;
        long stagedPeak = 0, vaeSource = 0;
        if (MovieRollEncoder is { } qwen)
        {
            parts.Add(new HostMemoryPart("text encoder", qwen.Retained, qwen.Mapped, true));
            stagedPeak = qwen.Retained;
        }
        else if (PixVidEncoder is { } umt5)
        {
            // The mmap stays open after the F32 tables have been prepared. Both 512-token
            // prompts share one bias cache. CPU Linear widens one packed matrix at a time.
            parts.Add(new HostMemoryPart("umT5", umt5.Retained, umt5.Mapped, true));
            parts.Add(new HostMemoryPart("first prompt position bias", umt5.PromptBytes, 0, true));
            bool cpuText = RecipeDevicePlan.RunsOnCpu(device?.Placement?.TextEncoderDevice, device?.IsCpu == true);
            stagedPeak = umt5.ThroughPrompt(cpuText);
            if (cpuText)
                parts.Add(new HostMemoryPart("CPU prompt projection cast", umt5.CpuProjectionBytes, 0, true));
        }
        else if (encoder is not null)
        {
            (long owned, long mapped) = encoder.HostBytes(MemoryComponent.TextEncoder, null,
                keepsNvfp4Packed ? null : HostModel?.TextEncoderNvfp4As, embeddingToF32: true);
            parts.Add(new HostMemoryPart("text encoder", owned, mapped, firm));
        }
        CheckpointWeightInventory? vae = HostCheckpoint.Has(MemoryComponent.Vae) ? HostCheckpoint : Vae;
        if (vae is not null)
        {
            (long owned, long mapped) = vae.HostBytes(MemoryComponent.Vae, null, null, embeddingToF32: false);
            if (MovieRoll is not null)
            {
                owned = vae.StagedBytes(MemoryComponent.Vae, DType.F32);
                mapped = vae.StoredBytes(MemoryComponent.Vae);
                // The sampler retains both F32 VAE halves beside the widened text weights.
                // Its VAE source closes before the text encoder opens.
                stagedPeak = checked(stagedPeak + owned);
                vaeSource = mapped;
            }
            if (pair is { Missing: null })
            {
                // The VAE source remains open beside LoadWanVae's converted tensors.
                (owned, _) = vae.HostBytes(MemoryComponent.Vae, static _ => DType.F32, null, embeddingToF32: false);
            }
            parts.Add(new HostMemoryPart("VAE", owned, mapped, MovieRoll is not null));
        }
        long conversionScratch = 0;
        if (pair is { Missing: null })
        {
            long retained = parts.Sum(static part => part.OwnedBytes);
            stagedPeak = Math.Max(retained, pair.ConversionPeak);
            conversionScratch = stagedPeak - retained;
            if (conversionScratch > 0)
                parts.Add(new HostMemoryPart("patch conversion overlap", conversionScratch, 0));
        }
        if (!UsesPixVidEncoder || device?.IsCpu != true)
            parts.Add(new HostMemoryPart("runtime", HostRuntimeBytes, 0));
        if (streamed && HostCheckpoint.DenoiserBlockCount > 0 && HostCheckpoint.StoredBytes(MemoryComponent.Denoiser) is > 0 and long stored)
        {
            // The streaming window's blocks staged on the host, at the size the denoiser holds them.
            long window = HostCheckpoint.DenoiserWidestBlockBytes * Math.Min(StreamWindowBlocks, HostCheckpoint.DenoiserBlockCount);
            parts.Add(new HostMemoryPart("streaming staging", (long)((Int128)window * (ditOwned + ditMapped) / stored), 0));
        }
        long retainedBytes = parts.Sum(part => part.OwnedBytes);
        long mappedBytes = parts.Sum(part => part.MappedBytes) - vaeSource;
        long? loadPeak = null;
        if (vaeSource > 0)
        {
            long later = checked(retainedBytes + mappedBytes);
            long text = checked((MovieRollEncoder?.Retained ?? 0) + (MovieRollEncoder?.Mapped ?? 0));
            loadPeak = Math.Max(later, checked(later - text + vaeSource));
        }
        return new HostMemoryEstimate
        {
            OwnedBytes = retainedBytes,
            MappedBytes = mappedBytes,
            LoadPeakWithMappings = loadPeak,
            Declared = HostModel is not null,
            StagedBytes = stagedPeak, ConversionScratchBytes = conversionScratch,
            FirstPromptBytes = PixVidEncoder?.PromptBytes ?? 0,
            Parts = parts,
        };
    }

    /// <summary>For staged recipes the converter determines whether an external VAE is required.
    /// Generic prefix matching can see VAE-like keys that the converter skips.</summary>
    private CheckpointWeightInventory? ComponentSource(MemoryComponent component, CheckpointWeightInventory checkpoint,
        CheckpointWeightInventory? side) =>
        (component == MemoryComponent.Vae && StagesAllWeights && Model?.Vae is not null) || !checkpoint.Has(component)
            ? side : checkpoint;

    private long ComponentBytes(MemoryComponent component, CheckpointWeightInventory? side, Func<DType, bool> quant)
    {
        CheckpointWeightInventory? source = ComponentSource(component, Checkpoint, side);
        if (source is null) return 0;
        return Model?.StagedWeightType is DType target ? source.StagedBytes(component, target) : source.ResidentBytes(component, quant);
    }

    private static CheckpointMemoryProfile Build(ModelSpec spec)
    {
        bool video = spec.Modality == Modality.Video;
        string familyId = video ? RecipeResolution.VideoFamilyIdFor(spec) : InferenceEngine.ResolveFamilyId(spec);
        ModelLayout layout = ModelLayoutResolver.Resolve(spec.LocalPath!);
        CheckpointHeader representative = CheckpointHeader.Read(layout.RepresentativeFile);
        CheckpointWeightInventory checkpoint = CheckpointWeightInventory.FromFiles(layout.SafeTensorsFiles.Select(file =>
        {
            GroupedInt8Header header = DescriptorsOf(file, layout, representative);
            return ((IEnumerable<ModelAssets.SafeTensors.SafeTensorDescriptor>)header.Descriptors.Values, ComponentOf(file, layout),
                (IReadOnlySet<string>?)header.DecodedWeights);
        }));

        MemoryCapabilities capabilities;
        RecipeMemoryModel? model;
        HostMemoryModel? hostModel;
        int defaultFrames = 1;
        bool pixVid = false;
        MovieRollRecipe? movieRoll = null;
        if (video)
        {
            // An unregistered family has no frame count to size activations for; estimating one would route on fiction.
            IVideoRecipe recipe = VideoRecipeRegistry.Resolve(familyId)
                ?? throw new RecipeNotRegisteredException(Modality.Video, familyId, VideoRecipeRegistry.RegisteredNames);
            ResolvedModelVariant? variant = RecipeResolution.ResolveVariant(recipe.Variants, spec);
            capabilities = recipe.MemorySupportsFor(variant, representative);
            model = recipe.DescribeMemory(representative);
            hostModel = recipe.DescribeHostMemory;
            pixVid = recipe is PixVidRecipe;
            movieRoll = recipe as MovieRollRecipe;
            defaultFrames = recipe.DefaultsFor(variant).Frames;
        }
        else
        {
            IArchitectureRecipe? recipe = RecipeRegistry.Resolve(familyId);
            // Per variant: one family can serve builds whose pipelines place the denoiser differently.
            ResolvedModelVariant? variant = recipe is null ? null : RecipeResolution.ResolveVariant(recipe.Variants, spec);
            capabilities = recipe?.MemorySupportsFor(variant) ?? MemoryCapabilities.None;
            model = recipe?.DescribeMemoryFor(variant, representative);
            hostModel = recipe?.DescribeHostMemoryFor(variant);
        }
        // PixVid opens every sibling named by the shard index even when the caller selects one file.
        CheckpointWeightInventory hostCheckpoint = ShardSet(layout) ?? checkpoint;
        return new CheckpointMemoryProfile(familyId, defaultFrames, capabilities, pixVid ? hostCheckpoint : checkpoint,
            SideInventory(model?.TextEncoder, MemoryComponent.TextEncoder),
            SideInventory(model?.Vae is null || model.StagedWeightType is not null ? null : SideModelSet.Of(model.Vae),
                MemoryComponent.Vae), model, hostModel, hostCheckpoint)
        {
            UsesPixVidEncoder = pixVid,
            MovieRoll = movieRoll,
            Sd15Cpu = !video && layout.Kind == ModelLayoutKind.SingleFile && familyId.Equals("sd15", StringComparison.OrdinalIgnoreCase)
                ? Sd15CpuProfile.Read(representative, new FileInfo(layout.RepresentativeFile).Length) : null,
            DitStages = !video && layout.Kind == ModelLayoutKind.SingleFile && capabilities.HasFlag(MemoryCapabilities.DitSharding)
                ? DitStageProfile.Read(familyId, representative) : null,
        };
    }

    /// <summary>Every shard of the set a single-file spec names one of, as the recipes load it; null when the file stands alone or a
    /// sibling cannot be read.</summary>
    private static CheckpointWeightInventory? ShardSet(ModelLayout layout)
    {
        if (layout.Kind != ModelLayoutKind.SingleFile)
            return null;
        try
        {
            IReadOnlyList<string> shards = HfCheckpointDirectory.CheckpointFiles(layout.RepresentativeFile);
            return shards.Count > 1
                ? CheckpointWeightInventory.FromFiles(shards.Select(shard => GroupedInt8HeaderView.Apply(shard, CheckpointHeader.Read(shard))).Select(header =>
                    ((IEnumerable<ModelAssets.SafeTensors.SafeTensorDescriptor>)header.Descriptors.Values, MemoryComponent.Denoiser,
                        (IReadOnlySet<string>?)header.DecodedWeights)))
                : null;
        }
        catch (Exception unreadable) when (unreadable is IOException or UnauthorizedAccessException or InvalidDataException
            or FormatException or ArgumentException or NotSupportedException or System.Text.Json.JsonException or OverflowException
            or Core.Exceptions.HartsyInferenceException)
        {
            return null;
        }
    }

    /// <summary>One file's descriptors, reusing the representative header already read, with each grouped INT8 weight at the
    /// decoded size the load holds it in owned memory (<see cref="GroupedInt8HeaderView"/>).</summary>
    private static GroupedInt8Header DescriptorsOf(string file, ModelLayout layout, CheckpointHeader representative) =>
        GroupedInt8HeaderView.Apply(file, file == layout.RepresentativeFile ? representative : CheckpointHeader.Read(file));

    /// <summary>The component a file's unprefixed keys belong to: its diffusers component folder, else the denoiser.</summary>
    private static MemoryComponent ComponentOf(string file, ModelLayout layout)
    {
        if (layout.Kind != ModelLayoutKind.Diffusers)
        {
            return MemoryComponent.Denoiser;
        }
        string folder = Path.GetFileName(Path.GetDirectoryName(file)) ?? "";
        return folder.Equals("vae", StringComparison.OrdinalIgnoreCase) ? MemoryComponent.Vae
            : folder.StartsWith("text_encoder", StringComparison.OrdinalIgnoreCase) ? MemoryComponent.TextEncoder
            : MemoryComponent.Denoiser;
    }

    /// <summary>The inventory of a side model already on disk. One that is not downloaded yet contributes nothing: the
    /// estimate stays honest about what it could read rather than guessing a size.</summary>
    /// <remarks>A set of several files is read as it loads: a tensor a later file holds replaces the same-named tensor of an
    /// earlier one. A language model's <c>lm_head</c> is left out of a text encoder: the encoder reads hidden states and never loads it.</remarks>
    internal static CheckpointWeightInventory? SideInventory(SideModelSet? set, MemoryComponent component)
    {
        if (set is null || !ModelDownloader.IsOnDisk(set))
        {
            return null;
        }
        Dictionary<string, ModelAssets.SafeTensors.SafeTensorDescriptor> tensors = new(StringComparer.Ordinal);
        HashSet<string> decoded = new(StringComparer.Ordinal);
        foreach (ModelAsset file in set.Files)
        {
            string path = ModelDownloader.TargetPath(file);
            GroupedInt8Header header = GroupedInt8HeaderView.Apply(path, CheckpointHeader.Read(path));
            foreach (ModelAssets.SafeTensors.SafeTensorDescriptor descriptor in header.Descriptors.Values)
            {
                if (component == MemoryComponent.TextEncoder && descriptor.Name.StartsWith("lm_head.", StringComparison.Ordinal))
                    continue;
                tensors[descriptor.Name] = descriptor;
                if (header.DecodedWeights.Contains(descriptor.Name)) decoded.Add(descriptor.Name);
                else decoded.Remove(descriptor.Name);
            }
        }
        return CheckpointWeightInventory.FromFiles([(tensors.Values, component, decoded)]);
    }

    /// <summary>A spec's identity plus its checkpoint's stamp, so an edited or replaced file re-profiles, plus the build each
    /// side model with several builds has in use and whether it is on disk, so a changed setting or a newly landed build
    /// re-profiles too.</summary>
    private readonly record struct ProfileKey(Modality Modality, string Requested, string? CatalogId, string FullPath,
        long Length, DateTime LastWriteUtc, string SideBuilds)
    {
        public static ProfileKey For(ModelSpec spec)
        {
            string path = Path.GetFullPath(spec.LocalPath!);
            FileInfo file = new(path);
            (long length, DateTime written) = file.Exists
                ? (file.Length, file.LastWriteTimeUtc)
                : (0L, Directory.GetLastWriteTimeUtc(path));
            return new ProfileKey(spec.Modality, spec.Requested ?? "", spec.Catalog?.Id, path, length, written, SideBuildsInUse());
        }

        /// <summary>Each choice's build and whether it is on disk; a setting that names no build, or a file that cannot be checked, is
        /// keyed as unreadable rather than thrown, so one bad value never breaks the estimate of a model that does not use it.</summary>
        private static string SideBuildsInUse() => string.Join(",", SideModels.Choices.Select(choice =>
        {
            try
            {
                SideModelBuild build = choice.Selected;
                return $"{build.Value}:{(ModelDownloader.IsOnDisk(build.Set) ? 1 : 0)}";
            }
            catch (Exception unreadable) when (unreadable is ArgumentException or IOException or UnauthorizedAccessException)
            {
                return "unreadable";
            }
        }));
    }
}
