using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Runtime;
using HartsyInference.Cuda;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Recipes.Image;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.Engine.Requests;
using HartsyInference.LLM.DeepSeekV41;
using HartsyInference.LLM.GlmLoop;
using HartsyInference.LLM.Hy4Flash;
using HartsyInference.LLM.Ling33Flash;
using HartsyInference.LLM.Maxwell;
using HartsyInference.ModelAssets.Checkpoints;

namespace HartsyInference.Engine.Services;

/// <summary>Answers <see cref="IMemoryEstimationService"/> for one engine: estimates from cached checkpoint profiles,
/// fit judged against this engine's device, placement and effective VRAM policy.</summary>
/// <remarks><para>Capacity is total VRAM less the reserve and configured limits. A cold admission also checks free bytes
/// and competing reservations for profiled workloads.</para>
/// <para>This class gathers the device facts; <see cref="MemoryFitJudge"/> turns them into the verdict. Only levers
/// the engine actually acts on earn capacity — block streaming when the model wires it and the
/// backend has a streaming cache, phase unload unless the policy pins it off, DiT sharding and component placement
/// when the model wires them. <see cref="MemorySupportReport"/> lists the rest as accepted-but-unconsumed; counting
/// them here would promise memory no code frees.</para></remarks>
internal sealed class MemoryEstimationService : IMemoryEstimationService
{
    private readonly InferenceEngine _engine;

    /// <summary>The backend whose total was last read, and that total. A device's size never changes, so routing asks
    /// the driver once per backend instead of taking the backend's op scope for every queued request. A reference
    /// swapped whole, so a concurrent reader never sees one backend's total paired with another backend.</summary>
    private DeviceTotal? _deviceTotal;

    internal MemoryEstimationService(InferenceEngine engine) => _engine = engine;

    /// <summary>Vision previews take source pixels. An image-backed perception model admits the grid it actually generates.</summary>
    internal static (ModelSpec Spec, MemoryEstimateRequest Request) ResolveVision(ModelSpec spec, MemoryEstimateRequest request)
    {
        if (request.Threshold is double threshold)
        {
            if (!VisionService.IsSam3(spec)) throw new ArgumentException("A score threshold requires a SAM 3 preview.");
            VisionRequestValidator.CheckThreshold(threshold);
        }
        if (request.VisionMode is { } operation && (spec.Modality != Modality.Vision || !VisionService.IsBiRefNet(spec)
            || operation is not (VisionMode.Matting or VisionMode.BackgroundRemoval)))
            throw new ArgumentException("A vision mode requires a BiRefNet matting or background removal preview.");
        if (request.VideoInput is not null && spec.Modality != Modality.Video)
            throw new ArgumentException("Initial image dimensions require a video preview.");
        if (spec.Modality != Modality.Vision) return (spec, request);
        // Canonical .pt paths use the same standalone route as the catalog selector, without unrelated depth probes.
        if (VisionService.IsSam3(spec))
        {
            if (request.Batch != 1 || request.Frames is > 1)
                throw new ArgumentException("SAM 3 accepts one image per request.");
            return (spec.Catalog is null ? spec with { Catalog = Registry.ModelCatalog.Find("sam3") } : spec, request);
        }
        bool ovb = OvbPerception.Handles(spec);
        if (!ovb && !Rmbg3Matte.Handles(spec)) return (spec, request);
        if (request.Batch != 1 || request.Frames is > 1)
            throw new ArgumentException("This vision model processes one image at a time.");
        (int width, int height) = ovb
            ? OvbPerception.GenerationSize(request.Width, request.Height)
            : Fibo2EditImages.TrainedSize(request.Width, request.Height);
        ModelSpec image = ovb ? OvbPerception.ImageSpecFor(spec) : spec with { Modality = Modality.Image };
        return (image, request with { Width = width, Height = height });
    }

    /// <summary>Use the same checkpoint selection, request geometry and cache state for both preview calls.</summary>
    private MemoryFit? PrimaryPreview(ModelSpec spec, MemoryEstimateRequest request, CancellationToken cancel)
    {
        if (spec.Modality == Modality.Embedding && _engine.Embeddings is EmbeddingService embeddings)
            return embeddings.PreviewMemory(spec, request, cancel);
        if (spec.Modality != Modality.Vision) return null;
        if (VisionService.IsSam3(spec))
            return _engine.VisionInternal.AssessSam3(spec, request, PreviewTier(request.Vram));
        return _engine.VisionInternal.AssessBiRefNet(spec, request, cancel)
            ?? _engine.VisionInternal.AssessDa3(spec, request, cancel)
            ?? _engine.VisionInternal.AssessDino(spec, request, cancel);
    }

    private static void ValidateEncoder(ModelSpec spec, MemoryEstimateRequest request)
    {
        if (request.Components?.Ling is not string ling) return;
        if (string.IsNullOrWhiteSpace(ling) || spec.Modality != Modality.Image
            || !InferenceEngine.FamilyIdFor(spec).Equals("ming-image", StringComparison.OrdinalIgnoreCase))
            throw new ArgumentException("Components.Ling requires a Ming-Image model and a text encoder path.");
    }

    /// <inheritdoc/>
    public Task<MemoryEstimate> EstimateAsync(ModelSpec spec, MemoryEstimateRequest request,
        CancellationToken cancel = default)
    {
        cancel.ThrowIfCancellationRequested();
        ValidateEncoder(spec, request);
        (spec, request) = ResolveVision(spec, request);
        if (StandalonePreview(spec, request) is { } standalone)
            return Task.FromResult(standalone.Estimate ?? throw new NotSupportedException(standalone.Reason));
        if (spec.Modality == Modality.Transcribe)
        {
            if (request.Diarization) throw new NotSupportedException("Diarization adds a CAM++ speaker encoder with no verified peak.");
            if (!WhisperWeightInventory.TryRead(spec, out WhisperWeightInventory? weights, out string reason))
                throw new NotSupportedException(reason);
            return Task.FromResult(new MemoryEstimate
            {
                FamilyId = AudioModelSelector.Parse(spec).Id,
                Accuracy = MemoryEstimateAccuracy.HeaderOnly,
                Phases = [new MemoryPhase(MemoryComponent.Stage, weights.DeviceWeightBytes, weights.DecodeCacheBytes, 0, false)],
            });
        }
        if (PrimaryPreview(spec, request, cancel) is { } primary)
            return Task.FromResult(primary.Estimate ?? throw new NotSupportedException(primary.Reason));
        if (spec.Modality is Modality.Vision or Modality.Embedding)
            throw new NotSupportedException(PrimaryModelAdmission.MissingProfile(spec.Modality));
        if (spec.Modality == Modality.Mesh)
        {
            string id = MeshService.IdOf(spec);
            return Task.FromResult(MeshMemoryProfile.Estimate(id, MeshEstimate(id, request))
                ?? throw new NotSupportedException($"No device-memory peak is recorded for 3D model '{id}', so there is no estimate."));
        }
        if (spec.Modality == Modality.Text && Directory.Exists(spec.LocalPath)
            && HfCheckpointDirectory.TryProbe(spec.LocalPath) is { } pinned && HfTextDirectoryLoader.IsPinnedCpuStream(pinned))
        {
            TextRequest input = request.Text ?? new TextRequest { Messages = [], IsLoadOnly = true };
            MemoryPolicy limits = ResolveTextLimits(_engine.MemoryPolicy, request);
            TextService service = (TextService)_engine.Text;
            TextRequest text = service.ResolveAuto(spec.LocalPath, input with { Memory = limits }, preview: true);
            string selector = service.NormalizeDeviceKey(text.Device);
            HfTextDirectoryLoader.ValidateDirectoryPolicy(pinned, limits, selector, text.Placement,
                service.ResolveShardDevices(selector), BackendFactory.CudaKernelRefusal, _engine.Placement.TensorParallelDegree,
                streamedRequest: text);
            if (pinned.ModelType == GlmLoopTextModel.ModelType)
            {
                GlmLoopHostPlanner.RequireBudget(_engine.Options.Glm54StreamingBudgetBytes);
                CheckGlmPrompt(pinned.Root, text, null);
                return Task.FromResult(GlmLoopHostPlanner.Memory().Estimate());
            }
            Ling33FlashHostPlanner.RequireBudget(_engine.Options.Ling33FlashStreamingBudgetBytes);
            CheckLingPrompt(pinned.Root, text, null);
            return Task.FromResult(Ling33FlashHostPlanner.Memory.Estimate());
        }
        if (spec.Modality == Modality.Text && _engine.Options.Hy4FlashStreamingBudgetBytes.HasValue
            && Directory.Exists(spec.LocalPath) && HfCheckpointDirectory.TryProbe(spec.LocalPath) is { } hy4
            && HfTextDirectoryLoader.IsHy4Flash(hy4))
        {
            TextRequest streamed = request.Text ?? new TextRequest { Messages = [], IsLoadOnly = true };
            Hy4FlashHostPlanner.Context.Validate(ResolveTextLimits(_engine.MemoryPolicy, request), streamed);
            Hy4FlashHostPlanner.CheckPrompt(hy4.Root, streamed, null);
            return Task.FromResult(Hy4FlashHostPlanner.Estimate(
                Hy4FlashStreamingProfile.Inspect(hy4.Root, HfTextDirectoryLoader.MaxSequenceTokens)));
        }
        if (spec.Modality == Modality.Text && TextMemoryProfile.Handles(spec.LocalPath))
        {
            return Task.FromResult(TextMemoryProfile.Estimate(spec.LocalPath!));
        }
        if (FastFramesLoadProfile.RecipeFor(spec) is { } fastFrames)
        {
            request = request with { Frames = fastFrames.ResolveFrames(request) };
            if (FastFramesRecipe.IsTrainingCheckpoint(spec.LocalPath!))
                throw new NotSupportedException("FastFrames training checkpoints have a host load profile only. Use AssessAsync to inspect it.");
        }
        CheckpointMemoryProfile profile = CheckpointMemoryProfile.For(HostMemoryPreflight.ShardSetSpec(spec));
        if (profile.UsesPixVidEncoder && profile.MissingStagedComponent is string missing)
            throw new NotSupportedException(RecipeMemoryAdmission.MissingComponent(missing));
        if (spec.Modality == Modality.Video && VideoRecipeRegistry.Resolve(profile.FamilyId) is { } recipe
            && recipe is WanVideoRecipe or BerniniRecipe)
        {
            request = WanExpertPair.Preview(spec, recipe, request);
            if (request.WanExperts?.Missing is string unsupported) throw new NotSupportedException(unsupported);
        }
        VramPolicy? retention = profile.TracksDenoiserRetention
            ? VramPolicyResolver.Apply(VramPolicy.For(VramTier.Auto), RecipeMemoryAdmission.Overrides(_engine.MemoryPolicy, request.Memory, request.Vram))
            : null;
        return Task.FromResult(profile.Estimate(request, static _ => true, retention));
    }

    /// <inheritdoc/>
    public Task<MemoryFit> AssessAsync(ModelSpec spec, MemoryEstimateRequest request, CancellationToken cancel = default)
    {
        cancel.ThrowIfCancellationRequested();
        ValidateEncoder(spec, request);
        (spec, request) = ResolveVision(spec, request);
        if (StandalonePreview(spec, request) is { } standalone) return Task.FromResult(standalone);
        if (spec.Modality == Modality.Transcribe) return Task.FromResult(AssessTranscription(spec, request));
        if (spec.Modality is Modality.Vision or Modality.Embedding)
        {
            if (PrimaryPreview(spec, request, cancel) is { } primaryFit)
                return Task.FromResult(primaryFit);
            bool embedding = spec.Modality == Modality.Embedding;
            PrimaryModelAdmission.Validate(_engine, spec.Modality, request.Memory, preview: true, deferBackend: embedding, vram: request.Vram);
            return Task.FromResult(new MemoryFit
            {
                Verdict = MemoryFitVerdict.Unknown, Reason = PrimaryModelAdmission.MissingProfile(spec.Modality),
                EffectiveTier = embedding ? PreviewTier(request.Vram) : VramPolicyRegistry.Resolve(_engine.Backend, request.Vram).Tier,
            });
        }
        if (spec.Modality == Modality.Text && Directory.Exists(spec.LocalPath)
            && HfCheckpointDirectory.TryProbe(spec.LocalPath) is { } directory)
        {
            MemoryPolicy limits = ResolveTextLimits(_engine.MemoryPolicy, request);
            TextService service = (TextService)_engine.Text;
            TextRequest input = request.Text ?? new TextRequest { Messages = [], IsLoadOnly = true };
            TextRequest text = service.ResolveAuto(spec.LocalPath, input with { Memory = limits }, preview: true);
            string selector = service.NormalizeDeviceKey(text.Device);
            TextDeviceSlot? current = service.SlotFor(selector);
            VramTier tier = PreviewTier(request.Vram, current is not null && TextDeviceSlot.SameModelPath(current.LoadedPath, spec.LocalPath) ? current.Backend : null);
            if ((current?.SchedulerRefusal ?? current?.CollectiveReuseRefusal(spec.LocalPath)) is string refusal)
                return Task.FromResult(new MemoryFit { Verdict = MemoryFitVerdict.Unknown, EffectiveTier = tier, Reason = refusal });
            long? hy4Budget = HfTextDirectoryLoader.IsHy4Flash(directory) ? _engine.Options.Hy4FlashStreamingBudgetBytes : null;
            if (HfTextDirectoryLoader.ValidateDirectoryPolicy(directory, limits, selector, text.Placement,
                service.ResolveShardDevices(selector), BackendFactory.CudaKernelRefusal, _engine.Placement.TensorParallelDegree,
                streamedRequest: hy4Budget.HasValue || HfTextDirectoryLoader.IsPinnedCpuStream(directory) ? text : null))
            {
                if (directory.ModelType == DeepSeekV41Config.ModelType)
                    return Task.FromResult(TextFit(spec.LocalPath, tier, limits));
                if (directory.ModelType == GlmLoopTextModel.ModelType)
                    return Task.FromResult(AssessGlmLoop(directory.Root, current, text, limits, tier, cancel));
                if (directory.ModelType == Ling33FlashTextModel.ModelType)
                {
                    long limit = Ling33FlashHostPlanner.RequireBudget(_engine.Options.Ling33FlashStreamingBudgetBytes);
                    Ling33FlashTextModel? loadedLing = current is not null && TextDeviceSlot.SameModelPath(current.LoadedPath, spec.LocalPath)
                        ? current.HostReference as Ling33FlashTextModel : null;
                    StreamedTextMemory.Admission admission = Ling33FlashHostPlanner.Memory.Assess(limit, limits, _engine.HostMemoryProbe,
                        cancel, cached: loadedLing is not null);
                    if (admission.Plan.Verdict == MemoryFitVerdict.Streamed) CheckLingPrompt(directory.Root, text, loadedLing);
                    return Task.FromResult(admission.Preview(tier));
                }
                if (hy4Budget is long budget)
                {
                    HfTextDirectoryLoader.RequireSupported(directory, streamHy4: true);
                    Hy4FlashTextModel? warm = current is not null && TextDeviceSlot.SameModelPath(current.LoadedPath, spec.LocalPath)
                        ? current.HostReference as Hy4FlashTextModel : null;
                    if (warm is { Streaming: false }) throw new NotSupportedException("Unload Hy4 Flash before changing its streaming mode.");
                    Hy4FlashHostPlanner.CheckPrompt(directory.Root, text, warm);
                    return Task.FromResult(Hy4FlashHostPlanner.Assess(directory.Root, budget, limits, warm?.StreamingProfile,
                        _engine.HostMemoryProbe, cancel).Preview(tier));
                }
                return Task.FromResult(new MemoryFit
                {
                    Verdict = MemoryFitVerdict.Unknown, EffectiveTier = tier,
                    Reason = $"The {directory.ModelType} directory runs on CPU and has no host memory forecast.",
                });
            }
            if (directory.ModelType == MaxwellConfig.ModelType && selector == "cpu")
            {
                MaxwellTextModel? loaded = current is not null && current.Scheduler is not { IsStopping: true }
                    && TextDeviceSlot.SameModelPath(current.LoadedPath, spec.LocalPath)
                    ? current.HostReference as MaxwellTextModel : null;
                MaxwellCpuMemory maxwell;
                try
                {
                    maxwell = loaded is null ? MaxwellCpuMemory.Read(directory)
                        : new MaxwellCpuMemory(loaded.Model.CpuHead.ProjectionBytes, loaded.Model.CpuHead.HeadBytes);
                }
                catch (Exception unread) when (unread is IOException or UnauthorizedAccessException or HartsyInferenceException
                    or System.Text.Json.JsonException or InvalidDataException or OverflowException)
                {
                    // An incomplete directory can still identify the requested route. Loading validates it strictly.
                    return Task.FromResult(new MemoryFit
                    {
                        Verdict = MemoryFitVerdict.Unknown, EffectiveTier = tier,
                        Reason = "The Maxwell CPU projection header is unreadable. Check config.json, the shard index and weight files.",
                    });
                }
                return Task.FromResult(maxwell.Preview(_engine.HostMemoryProbe(), limits, tier, loaded is not null));
            }
            return Task.FromResult(new MemoryFit
            {
                Verdict = MemoryFitVerdict.Unknown, EffectiveTier = tier,
                Reason = $"The {directory.ModelType} directory has no memory forecast for {selector}.",
            });
        }
        if (spec.Modality == Modality.Text && spec.LocalPath is string path && TextService.IsGgufCheckpoint(path))
            return Task.FromResult(GgufTextFit(path, request));

        if (spec.Modality == Modality.Mesh)
            return Task.FromResult(AssessMesh(spec, MeshEstimate(MeshService.IdOf(spec), request), request.Vram));
        MemoryPolicy memory = RecipeMemoryAdmission.RecipeBudget(_engine.ResolvePrimaryMemory(request.Memory));
        IBackend backend = _engine.Backend;
        VramPolicy policy = VramPolicyRegistry.Resolve(backend, request.Vram);
        PlacementConfig placement = RecipeMemoryAdmission.EffectivePlacement(_engine.Placement, _engine.PlacementSelector,
            _engine.BackendSelector, _engine.MemoryPolicy is not null);
        if (_engine.MemoryPolicy is not null || request.Memory is not null)
        {
            placement = RecipeMemoryAdmission.ValidatePlacement(memory, _engine.PlacementSelector, placement,
                engineSelector: _engine.BackendSelector, pinSecondaries: _engine.MemoryPolicy is not null);
            policy = VramPolicyRegistry.Resolve(backend, RecipeMemoryAdmission.Overrides(_engine.MemoryPolicy, request.Memory, request.Vram));
        }
        if (FastFramesLoadProfile.RecipeFor(spec) is { } fastFrames)
        {
            if (memory.Mode == "split" || memory.SplitMode is not null)
                RecipeMemoryAdmission.ValidateSplit(memory, _engine.PlacementSelector, placement, fastFrames.MemorySupports, nWay: false);
            int frames = fastFrames.ResolveFrames(request);
            if (FastFramesLoadProfile.Supports(spec.LocalPath!, backend.Device.IsCpu))
            {
                FastFramesLoadProfile generator = FastFramesLoadProfile.Read(spec.LocalPath!, backend.Device.IsCpu,
                    RecipeDevicePlan.RunsOnCpu(placement.TextEncoderDevice, backend.Device.IsCpu), frames);
                long? missingBias = _engine.FastFramesMissingBias(spec, request, memory, generator.Estimate.FirstPromptBytes);
                return Task.FromResult(generator.Preview(_engine.HostMemoryProbe(), memory, policy.Tier, missingBias));
            }
            if (FastFramesLoadProfile.UnsupportedPolicy(memory, backend.Device.IsCpu) is string unsupportedPolicy)
                return Task.FromResult(new MemoryFit { Verdict = MemoryFitVerdict.Unknown, EffectiveTier = policy.Tier, Reason = unsupportedPolicy });
            request = request with { Frames = frames };
        }
        // Require the same warm identity on both sides of header reads and live host probing.
        string? movieRollKey = _engine.CachedMovieRollKey(spec, request, memory);
        if (backend.Device.IsCpu && spec.Modality is Modality.Image or Modality.Video)
        {
            if (CheckpointMemoryProfile.ForCpu(spec) is not { } cpuProfile)
                return Task.FromResult(new MemoryFit
                {
                    Verdict = MemoryFitVerdict.Unknown, EffectiveTier = policy.Tier,
                    Reason = $"A CPU memory profile could not be read for {spec.Requested}. Check the local checkpoint and its components.",
                });
            if (cpuProfile.FamilyId.Equals("ming-image", StringComparison.OrdinalIgnoreCase))
            {
                if (memory.Mode == "split" || memory.SplitMode is not null)
                    RecipeMemoryAdmission.ValidateSplit(memory, _engine.PlacementSelector, placement, cpuProfile.Capabilities, nWay: false);
                return Task.FromResult(MingEncoderMemory.Preview(request, _engine.LoadedMingEncoder(spec, request, memory),
                    _engine.HostMemoryProbe(), memory, policy.Tier,
                    usesGpu: !RecipeDevicePlan.RunsOnCpu(placement.TextEncoderDevice, primaryCpu: true)));
            }
            if (placement.IsSingle && cpuProfile.Sd15Cpu is { } minimum)
                return Task.FromResult(minimum.Preview(_engine.HostMemoryProbe(), memory, policy.Tier));
            if (cpuProfile.StagesAllWeights)
                return Task.FromResult(AssessStagedCpu(cpuProfile, request, backend, policy, memory, placement));
            return Task.FromResult(AssessCpuLoad(spec, cpuProfile, request, backend, policy, memory, placement, movieRollKey));
        }
        long totalBytes = TotalBytes(backend);
        if (totalBytes <= 0)
        {
            return Task.FromResult(new MemoryFit
            {
                Verdict = MemoryFitVerdict.Unknown,
                EffectiveTier = policy.Tier,
                Reason = $"{backend.Capabilities.Name} does not report its memory.",
            });
        }

        CheckpointMemoryProfile profile = CheckpointMemoryProfile.For(HostMemoryPreflight.ShardSetSpec(spec));
        if (profile.MissingStagedComponent is string missing)
            return Task.FromResult(new MemoryFit { Verdict = MemoryFitVerdict.Unknown, EffectiveTier = policy.Tier, Reason = RecipeMemoryAdmission.MissingComponent(missing) });
        MemoryCapabilities capabilities = profile.Capabilities;
        if (spec.Modality == Modality.Video && VideoRecipeRegistry.Resolve(profile.FamilyId) is { } recipe
            && recipe is WanVideoRecipe or BerniniRecipe)
        {
            request = WanExpertPair.Preview(spec, recipe, request);
            if (request.WanExperts?.Unavailable(profile, backend.Device.IsCpu, placement) is string unsupported)
                return Task.FromResult(new MemoryFit { Verdict = MemoryFitVerdict.Unknown, EffectiveTier = policy.Tier, Reason = unsupported });
            VideoRequest video = new() { Prompt = string.Empty, VideoSwapModel = request.VideoSwapModel };
            capabilities = WanVideoRecipe.ForExpertSwap(capabilities, video);
            bool stepCache = placement.ContextParallelDevices.Count == 2 && capabilities.HasFlag(MemoryCapabilities.ContextParallel)
                && Diffusion.Utilities.StepCacheEnv.ReadThreshold() > 0 && backend.SupportsDeviceStepCacheGate;
            placement = WanVideoRecipe.EffectivePlacement(placement, capabilities, video, request.Frames ?? profile.DefaultFrames, stepCache);
            if (!capabilities.HasFlag(MemoryCapabilities.BlockStreaming))
                policy = policy with { WeightStreaming = LeverState.Off };
        }
        MemoryEstimate estimate = profile.Estimate(request, backend.SupportsResidentQuant, policy);
        bool sharding = placement.EnableDitSharding && capabilities.HasFlag(MemoryCapabilities.DitSharding);
        bool nWay = sharding && spec.Modality == Modality.Image && RecipeRegistry.Resolve(profile.FamilyId) is QwenImageRecipe;
        string primarySelector = _engine.PlacementSelector;
        if (memory.Mode == "split" || memory.SplitMode is not null)
            RecipeMemoryAdmission.ValidateSplit(memory, primarySelector, placement, capabilities, nWay);
        long? room = RecipeMemoryAdmission.DeviceRoom(backend, memory, _engine.IdleResidentBytes());
        RecipeDevicePlan plan = RecipeDevicePlan.Create(estimate, placement, capabilities, primarySelector);
        long usable = Math.Max(0, totalBytes - PlacementPlanner.PerDeviceReserveBytes);
        long primary = backend.Device.IsGpu && profile.StagesAllWeights
            ? RecipeMemoryAdmission.StagedCapacity(usable, memory, backend.DeviceKey, room, plan.Primary, policy)
            : RecipeMemoryAdmission.Capacity(usable, memory, backend.DeviceKey, room);
        bool canStream = !nWay && capabilities.HasFlag(MemoryCapabilities.BlockStreaming) && backend.StreamingCache is not null;
        long? pooled = sharding ? PooledShardBytes(placement, primarySelector, nWay, CudaTopology.ProbeDevice) : 0;
        MemoryFit onDevice = MemoryFitJudge.Judge(estimate, policy, canStream, primary,
            checked(primary + (pooled ?? 0)), RecipeDevicePlan.OnPrimary(placement, capabilities, primarySelector));
        if (backend.Device.IsGpu && room.HasValue)
            onDevice = onDevice with { DeviceCapacityBytes = primary };
        if (pooled is null || backend.Device.IsGpu && room is null)
            onDevice = onDevice with
            {
                Verdict = MemoryFitVerdict.Unknown,
                Reason = sharding ? "Free VRAM is unavailable for one or more DiT stages. Check the selected GPU ordinals and device telemetry."
                    : $"Free VRAM is unknown on {backend.DeviceKey}. Check device telemetry before loading.",
            };
        if (nWay && profile.DitStages is { } stages)
            onDevice = RecipeDitAdmission.WithStages(onDevice, RecipeDitAdmission.Preview(stages, placement, backend));
        HostMemoryDevice target = HostMemoryDevice.Of(backend, primary, policy) with { Placement = placement, Primary = primarySelector };
        HostMemoryReading machine = _engine.HostMemoryProbe();
        if (profile.FamilyId.Equals("ming-image", StringComparison.OrdinalIgnoreCase))
        {
            MemoryFit encoder = MingEncoderMemory.Preview(request, _engine.LoadedMingEncoder(spec, request, memory),
                machine, memory, policy.Tier, usesGpu: true);
            // The DiT header alone cannot establish a resident fit for the encoder or its prompt workspace.
            bool deviceShortfall = onDevice.Verdict == MemoryFitVerdict.Infeasible && encoder.Verdict != MemoryFitVerdict.Infeasible;
            return Task.FromResult(onDevice with
            {
                Host = encoder.Host,
                Reason = deviceShortfall ? onDevice.Reason : encoder.Reason,
                Verdict = deviceShortfall ? onDevice.Verdict : encoder.Verdict,
            });
        }
        HostMemoryFit? host = HostFit(profile, target, machine, request);
        if (host is null && RecipeMemoryAdmission.RequiresProfile(memory))
            return Task.FromResult(onDevice with
            {
                Verdict = MemoryFitVerdict.Unknown,
                Reason = $"No host memory profile is available to enforce the requested limits for {profile.FamilyId}.",
            });
        if (host is not null)
        {
            bool streamed = HostMemoryPreflight.Streams(profile, target, estimate);
            if (streamed && policy.WeightStreaming == LeverState.On && onDevice.Verdict == MemoryFitVerdict.Resident)
                onDevice = onDevice with
                {
                    Verdict = MemoryFitVerdict.Streamed,
                    Reason = "Weight streaming is enabled by the selected policy." + (pooled > 0 ? MemoryFitJudge.PooledEstimateNote : ""),
                };
            try
            {
                IEnumerable<MemoryClaim> secondary = plan.SecondaryClaims(policy,
                    selector => (selector, RecipeDevicePlan.ProbeRoom(selector, CudaTopology.ProbeDevice)), activationsOnly: false);
                bool cached = movieRollKey is not null && movieRollKey == _engine.CachedMovieRollKey(spec, request, memory);
                RecipeMemoryAdmission.Preview(machine, target, backend, memory, host, plan.ForAdmission(sharding), streamed, room, secondary,
                    profile.UsesPixVidEncoder, cached);
            }
            catch (Exception failure) when (failure is OutOfHostMemoryException or OutOfVramException or NotSupportedException)
            {
                onDevice = onDevice with
                {
                    Verdict = failure is NotSupportedException ? MemoryFitVerdict.Unknown : MemoryFitVerdict.Infeasible,
                    Reason = failure.Message,
                };
            }
        }
        return Task.FromResult(WithHost(onDevice, host));
    }

    /// <summary>Keep standalone workloads out of the generic diffusion checkpoint classifier.</summary>
    private MemoryFit? StandalonePreview(ModelSpec spec, MemoryEstimateRequest request)
    {
        if (request.SpeechText is not null)
        {
            if (spec.Modality != Modality.Speech) throw new ArgumentException("Speech text requires a speech preview.");
            ArgumentException.ThrowIfNullOrWhiteSpace(request.SpeechText);
        }
        if (request.Voice is not null && spec.Modality != Modality.Speech)
            throw new ArgumentException("Voice is only available for speech previews.");
        if (spec.Modality is Modality.VoiceConvert or Modality.Signal or Modality.Decision
            or Modality.World or Modality.Restore)
        {
            return new MemoryFit
            {
                Verdict = MemoryFitVerdict.Unknown, EffectiveTier = PreviewTier(request.Vram),
                Reason = PrimaryModelAdmission.MissingProfile(spec.Modality),
            };
        }
        if (spec.Modality is Modality.Fx or Modality.LiveMusic)
        {
            if (request.Batch != 1 || request.Width != 1 || request.Height != 1 || request.Frames.HasValue
                || request.Duration.HasValue || request.CfgScale.HasValue || request.Diarization || request.Text is not null
                || request.VideoSwapModel is not null || request.GridResolution != 0 || request.Vram is not null)
                throw new ArgumentException("Audio effect and live music previews accept a single local checkpoint and memory policy.");
            return spec.Modality == Modality.Fx
                ? _engine.FxInternal.PreviewMemory(spec, request.Memory, PreviewTier(null))
                : _engine.LiveMusicInternal.PreviewMemory(spec, request.Memory, PreviewTier(null));
        }
        if (spec.Modality == Modality.Speech)
        {
            if (request.Batch != 1 || request.Width != 1 || request.Height != 1 || request.Frames.HasValue
                || request.Duration.HasValue || request.CfgScale.HasValue || request.Diarization || request.Text is not null
                || request.VideoSwapModel is not null || request.VideoInput is not null || request.GridResolution != 0 || request.Vram is not null)
                throw new ArgumentException("Speech previews accept a catalog model, optional voice and memory policy.");
            return _engine.SpeechInternal.PreviewMemory(spec, request, PreviewTier(null));
        }
        if (spec.Modality != Modality.Music)
        {
            if (request.Duration.HasValue || request.CfgScale.HasValue)
                throw new ArgumentException("Duration and cfgScale are only available for music previews.");
            return null;
        }
        if (request.Batch != 1 || request.Frames.HasValue || request.Text is not null || request.Diarization
            || request.VideoSwapModel is not null || request.GridResolution != 0 || request.Width != 1 || request.Height != 1)
            throw new ArgumentException("Music previews describe one song. Use duration and cfgScale to size the decoder.");
        MusicRequest work = new()
        {
            Prompt = "",
            Duration = request.Duration,
            CfgScale = request.CfgScale,
            Memory = request.Memory,
            Vram = request.Vram,
        };
        MusicService.RejectInvalidTunables(work);
        return _engine.MusicInternal.PreviewMemory(spec, work, PreviewTier(request.Vram),
            assumed: request.Duration is null || request.CfgScale is null);
    }

    /// <summary>Batch transcription uses a serial decode window. The runner can stream some weights,
    /// so the device inventory is a resident target. No full waveform or activation bound is implied.</summary>
    private MemoryFit AssessTranscription(ModelSpec spec, MemoryEstimateRequest request)
    {
        MemoryPolicy memory = _engine.ResolvePrimaryMemory(request.Memory);
        IBackend backend = _engine.Backend;
        MemoryFit unknown = new()
        {
            EffectiveTier = VramPolicyRegistry.Resolve(backend, request.Vram).Tier,
            Verdict = MemoryFitVerdict.Unknown,
            Reason = "Only batch Whisper and DistilWhisper have a transcription memory profile.",
        };
        (SttModelDescriptor descriptor, string repo) = TranscribeService.ResolveTarget(spec);
        if (TranscribeService.MissingProfile(backend.Device.IsGpu, memory, request.Diarization, descriptor.WritesScore) is string unsupportedJob)
            return unknown with { Reason = unsupportedJob };
        if (request.Diarization) return unknown with { Reason = "Diarization adds a CAM++ speaker encoder with no verified peak." };
        if (!SttCatalog.IsWhisperFamily(AudioModelSelector.Parse(spec).Id)) return unknown;
        if (request.Batch != 1 || request.Vram is not null)
            return unknown with { Reason = "Transcription preview covers a single clip with the audio runner's native settings." };
        try
        {
            AudioRuntime.ValidatePolicy(backend, memory, stages: null);
        }
        catch (NotSupportedException unsupported)
        {
            return unknown with { Reason = unsupported.Message };
        }
        AudioJob job = _engine.TranscribeInternal.BatchJob(spec, repo, backend.Device.IsCpu) with { Memory = memory };
        if (_engine.AudioRuntime.PreviewWeights(job, out AudioLoadProfile? profile, out long reclaimable) is not { } snapshot)
            return unknown with { Reason = "Audio is busy. Preview again after the current request finishes." };
        if (profile is null)
            return unknown with { Reason = "No verified local Whisper inventory for this runner. Check the selected variant and its local model files." };

        HostMemoryReading machine = _engine.HostMemoryProbe();
        bool gpu = backend.Device.IsGpu;
        long reserve = gpu ? memory.VramReserveBytes ?? 0 : 0;
        long? room = null;
        if (gpu)
        {
            (long free, long total) = AudioRuntime.SafeVramInfo(backend);
            if (total > 0) room = MemoryReservation.Available(backend.DeviceKey, Math.Clamp(free, 0, total));
        }
        (long peak, long required) = gpu
            ? AudioRuntime.PlanDeviceWeights(snapshot.ForecastBytes, snapshot.HeldBytes ?? 0, reserve) : (0L, 0L);
        long? hostRoom = machine.LoadRoom(allowStorage: true);
        AudioLoadProfile host = profile.TranscriptionHost(backend.Device.IsCuda);
        AudioMemoryPlan plan = new(backend.Device.ToString(), snapshot.Cached, profile.MappedBytes, profile.MaterializedBytes,
            profile.DecodeCacheBytes, host.RequiredHostBytes(snapshot.Cached), MemoryReservation.Available("host", hostRoom),
            MemoryReservation.Available("commit", machine.AvailableCommitBytes), profile.DeviceWeightBytes, snapshot.HeldBytes,
            required, room, reserve) { ReclaimableHostBytes = reclaimable };
        unknown = unknown with { Audio = plan };
        if (gpu && memory.ConstrainsVram)
        {
            if (!room.HasValue)
                return unknown with { Reason = "The requested audio device limit requires a runner weight forecast and free VRAM telemetry." };
            if (memory.VramLimitBytes is long cap && peak > cap)
                return unknown with { Verdict = MemoryFitVerdict.Infeasible, Reason = MemoryReservation.LimitReason(backend.DeviceKey, peak, cap, loadOnly: true) };
        }
        List<MemoryClaim> claims = [];
        host.AddHostClaims(claims, snapshot.Cached, hostRoom, machine.AvailableCommitBytes);
        try
        {
            RecipeMemoryAdmission.ValidateClaims(claims);
        }
        catch (OutOfHostMemoryException refused)
        {
            long deficit = AudioRuntime.HostDeficit(plan.RequiredHostBytes, plan.AvailableHostBytes, plan.AvailableCommitBytes, default);
            if (deficit > 0 && reclaimable >= deficit)
                return unknown with
                {
                    Reason = $"Unloading idle audio models could release up to {MemoryReservation.Size(reclaimable)}. "
                        + "The engine will recheck RAM and commit before transcription.",
                };
            return unknown with { Verdict = MemoryFitVerdict.Infeasible, Reason = refused.Message };
        }
        string device = !gpu ? "" : room is null ? " Free device memory is unknown."
            : required > room ? " The resident target exceeds free VRAM before any idle audio caches are released."
            : $" Additional device target is {MemoryReservation.Size(required)} including reserve.";
        string load = snapshot.Cached ? "Cached" : "Cold";
        return unknown with
        {
            Reason = $"{load} Whisper on {plan.Device} needs {MemoryReservation.Size(plan.RequiredHostBytes)} additional host memory "
                + $"for weights and one decode window.{device} Clip buffers and forward workspace are unprofiled.",
        };
    }

    /// <summary>CPU recipes without a generation profile can still reject the same host load as construction.
    /// An accepted load alone says nothing about the peak of the subsequent forward pass.</summary>
    private MemoryFit AssessCpuLoad(ModelSpec spec, CheckpointMemoryProfile profile, MemoryEstimateRequest request,
        IBackend backend, VramPolicy policy, MemoryPolicy memory, PlacementConfig placement, string? movieRollKey)
    {
        if (profile.MissingStagedComponent is string missing)
            return new MemoryFit { Verdict = MemoryFitVerdict.Unknown, EffectiveTier = policy.Tier, Reason = RecipeMemoryAdmission.MissingComponent(missing) };
        MemoryFit unknown = new()
        {
            Verdict = MemoryFitVerdict.Unknown, EffectiveTier = policy.Tier,
            Reason = $"The CPU generation peak for {profile.FamilyId} is unprofiled.",
        };
        if (spec.Modality == Modality.Video && VideoRecipeRegistry.Resolve(profile.FamilyId) is { } recipe
            && recipe is WanVideoRecipe or BerniniRecipe)
        {
            request = WanExpertPair.Preview(spec, recipe, request);
            if (request.WanExperts?.Unavailable(profile, cpu: true, placement) is string unsupported)
                return unknown with { Reason = unsupported };
        }
        HostMemoryReading machine = _engine.HostMemoryProbe();
        HostMemoryDevice cpu = HostMemoryDevice.Of(backend, 0, policy) with { Placement = placement, Primary = "cpu" };
        HostMemoryFit? host = HostFit(profile, cpu, machine, request);
        if (host is null) return unknown;
        if (host.Verdict == HostMemoryVerdict.Infeasible) return WithHost(unknown, host);
        long? free = MemoryReservation.Available("host", machine.LoadRoom(memory.AllowsStorage));
        string reading = free.HasValue ? $"{MemoryReservation.Size(free.Value)} of host RAM available." : "Available host RAM is unknown.";
        string reason = RecipeMemoryAdmission.HostBound(memory)
            ? RecipeMemoryAdmission.UnprofiledCpuGeneration(profile.FamilyId)
            : $"{unknown.Reason} {reading} The host estimate covers loading only.";
        if (profile.UsesPixVidEncoder)
            reason = $"{unknown.Reason} {reading} The host minimum includes umT5 through the first prompt."
                + (RecipeMemoryAdmission.HostBound(memory) ? " The requested host memory policy cannot be guaranteed." : "");
        bool cached = movieRollKey is not null && movieRollKey == _engine.CachedMovieRollKey(spec, request, memory);
        MemoryFit result = RecipeMemoryAdmission.PreviewHostLoad(machine, memory, policy.Tier, host.Estimate, reason, cached);
        if (!profile.UsesPixVidEncoder || placement.IsSingle || result.Verdict == MemoryFitVerdict.Infeasible
            || RecipeMemoryAdmission.HostBound(memory)) return result;
        RecipeDevicePlan plan = RecipeDevicePlan.Create(profile.Estimate(request, backend.SupportsResidentQuant, policy),
            placement, profile.Capabilities, "cpu");
        try
        {
            RecipeMemoryAdmission.ValidateClaims(plan.SecondaryClaims(policy,
                selector => (selector, RecipeDevicePlan.ProbeRoom(selector, CudaTopology.ProbeDevice)), activationsOnly: false));
            return result;
        }
        catch (Exception failure) when (failure is OutOfVramException or NotSupportedException)
        {
            return result with
            {
                Verdict = failure is NotSupportedException ? MemoryFitVerdict.Unknown : MemoryFitVerdict.Infeasible,
                Reason = failure.Message,
            };
        }
    }

    private MemoryFit AssessStagedCpu(CheckpointMemoryProfile profile, MemoryEstimateRequest request, IBackend backend,
        VramPolicy policy, MemoryPolicy memory, PlacementConfig placement)
    {
        if (profile.MissingStagedComponent is string missing)
            return new MemoryFit { Verdict = MemoryFitVerdict.Unknown, EffectiveTier = policy.Tier, Reason = RecipeMemoryAdmission.MissingComponent(missing) };
        MemoryEstimate estimate = profile.Estimate(request, backend.SupportsResidentQuant, policy);
        HostMemoryDevice cpu = HostMemoryDevice.Of(backend, 0, policy) with { Placement = placement, Primary = "cpu" };
        RecipeDevicePlan plan = RecipeDevicePlan.Create(estimate, placement, profile.Capabilities, "cpu");
        HostMemoryReading machine = _engine.HostMemoryProbe();
        HostMemoryFit host = HostMemoryPreflight.Assess(profile, cpu, machine, EngineKnobs.HostRamRefuse.Value, request);
        long? room = machine.LoadRoom(memory.AllowsStorage) is long available
            ? Math.Max(0, available - (memory.RamReserveBytes ?? 0)) : null;
        long capacity = Math.Min(MemoryReservation.Available("host", room) ?? 0, memory.RamLimitBytes ?? long.MaxValue);
        MemoryFit result = new()
        {
            EffectiveTier = policy.Tier, Estimate = estimate, Host = host, CapacityBytes = capacity,
            Verdict = MemoryFitVerdict.Unknown, Reason = "Available host RAM is unknown for this CPU request.",
        };
        try
        {
            RecipeMemoryAdmission.Preview(machine, cpu, backend, memory, host, plan.Primary, false, null,
                plan.SecondaryClaims(policy, selector => (selector, RecipeDevicePlan.ProbeRoom(selector, CudaTopology.ProbeDevice)), false));
        }
        catch (Exception failure) when (failure is OutOfHostMemoryException or OutOfVramException or NotSupportedException)
        {
            return result with
            {
                Verdict = failure is NotSupportedException ? MemoryFitVerdict.Unknown : MemoryFitVerdict.Infeasible,
                Reason = failure.Message,
            };
        }
        return room is null ? result : result with
        {
            Verdict = MemoryFitVerdict.Resident,
            Reason = $"CPU weights and workspace need {host.Estimate.OwnedBytes / 1073741824.0:F2} GiB. "
                + $"{capacity / 1073741824.0:F2} GiB of host RAM is available.",
        };
    }

    /// <summary>The host fit on this machine, or null when it could not be worked out: the device verdict then stands alone.</summary>
    private static HostMemoryFit? HostFit(CheckpointMemoryProfile profile, HostMemoryDevice device,
        HostMemoryReading machine, MemoryEstimateRequest request)
    {
        try
        {
            return HostMemoryPreflight.Assess(profile, device, machine, EngineKnobs.HostRamRefuse.Value, request);
        }
        catch (Exception unread) when (unread is not OperationCanceledException)
        {
            Logs.Debug($"[HostMemory] No host fit for {profile.FamilyId}: {unread.Message}");
            return null;
        }
    }

    /// <summary><paramref name="device"/> with the host fit attached: a host that cannot hold the run's copies makes it infeasible, as a
    /// device that cannot hold its weights does.</summary>
    internal static MemoryFit WithHost(MemoryFit device, HostMemoryFit? host) =>
        host is null ? device
        : host.Verdict == HostMemoryVerdict.Infeasible
            ? device with { Verdict = MemoryFitVerdict.Infeasible, Reason = host.Reason, Host = host }
            : device with { Host = host };

    private static MeshRequest MeshEstimate(string id, MemoryEstimateRequest request)
    {
        MeshRequestValidator.ValidateGrid(id, request.GridResolution);
        return new MeshRequest { Memory = request.Memory, GridResolution = request.GridResolution };
    }

    internal MemoryFit AssessMesh(ModelSpec spec, MeshRequest request, VramOverrides? vram = null) =>
        AssessMesh(spec, request, vram, out _);

    /// <summary>Check host and device separately. A partial host profile leaves the overall peak unknown,
    /// but a GPU-only constraint can still be checked against the recorded device peak.</summary>
    internal MemoryFit AssessMesh(ModelSpec spec, MeshRequest request, VramOverrides? vram, out bool requiresFit)
    {
        string id = MeshService.IdOf(spec);
        MemoryPolicy limits = _engine.ResolvePrimaryMemory(request.Memory);
        IBackend backend = _engine.Backend;
        limits = MeshService.ForMeshBackend(id, limits, backend.Device.IsCpu);
        bool hostBound = RecipeMemoryAdmission.HostBound(limits);
        bool deviceBound = limits.VramLimitBytes.HasValue || limits.VramReserveBytes.HasValue;
        requiresFit = deviceBound || hostBound;
        VramTier tier = VramPolicyRegistry.Resolve(backend, vram).Tier;
        bool constrained = request.Memory is not null || _engine.MemoryPolicy is not null;
        if (constrained) MemoryDevices.ValidatePlacement(limits, _engine.PlacementSelector, _engine.Placement);
        if (MeshModelIds.Hunyuan3D.Contains(id)
            && ((MeshService)_engine.Mesh).ShapeLoad(spec) is { } shape)
        {
            if (constrained) MeshMemoryProfile.ValidatePolicy(limits, hostLoad: true);
            return shape.Profile.Preview(_engine.HostMemoryProbe(), limits, tier, shape.Cached,
                shape.Profile.Workspace(request.GridResolution, backend.Device.IsCpu, EngineKnobs.Hy3dVaeChunk.Value, shape.Cached));
        }
        if (id == MeshModelIds.P3Sam && ((MeshService)_engine.Mesh).PartLoad(spec) is { } part)
        {
            if (constrained) MeshMemoryProfile.ValidatePolicy(limits, hostLoad: true);
            MemoryFit host = part.Profile.Preview(_engine.HostMemoryProbe(), limits, tier, part.Cached, backend.Device.IsCpu);
            if (backend.Device.IsCpu) return host;
            MemoryFit device = MeshDeviceFit(id, request, limits, backend, tier);
            if (device.Verdict == MemoryFitVerdict.Resident) requiresFit = hostBound;
            return PartFit(host, device, deviceBound);
        }
        if (backend is HartsyInference.Core.Backends.Cpu.CpuBackend && MeshModelIds.IsIdol(id)
            && spec.LocalPath is { } path && MeshService.IdolAdmission(MeshService.IdolFolder(path)) is { } admission)
        {
            if (constrained) MeshMemoryProfile.ValidatePolicy(limits, hostLoad: true, mappedPhases: true);
            return admission.Preview(_engine.HostMemoryProbe(), limits, tier);
        }
        if (constrained) MeshMemoryProfile.ValidatePolicy(limits);
        return MeshDeviceFit(id, request, limits, backend, tier);
    }

    /// <summary>The recorded whole-card peak is advisory on Auto. Attaching a host lower bound
    /// must not turn a sample from another card into a mandatory device allocation.</summary>
    internal static MemoryFit PartFit(MemoryFit host, MemoryFit device, bool deviceBound)
    {
        if (host.Verdict == MemoryFitVerdict.Infeasible)
            return host with
            {
                Estimate = device.Estimate,
                CapacityBytes = device.CapacityBytes,
                DeviceCapacityBytes = device.DeviceCapacityBytes,
            };
        return device with
        {
            Host = host.Host,
            Verdict = deviceBound && device.Verdict == MemoryFitVerdict.Infeasible
                ? MemoryFitVerdict.Infeasible : MemoryFitVerdict.Unknown,
            Reason = $"{device.Reason} {host.Reason}",
        };
    }

    /// <summary>Called under the pipeline and device gates, after the cold load and any wait.</summary>
    internal void RecheckPartDevice(MeshRequest request, MemoryPolicy memory)
    {
        if (memory.VramLimitBytes is null && memory.VramReserveBytes is null || !_engine.Backend.Device.IsGpu) return;
        MemoryFit device = MeshDeviceFit(MeshModelIds.P3Sam, request, memory, _engine.Backend, VramTier.Auto);
        if (device.Verdict == MemoryFitVerdict.Infeasible) throw new HartsyInferenceException(device.Reason);
        if (device.Verdict == MemoryFitVerdict.Unknown) throw new NotSupportedException(device.Reason);
    }

    private MemoryFit MeshDeviceFit(string id, MeshRequest request, MemoryPolicy limits, IBackend backend, VramTier tier)
    {
        MemoryEstimate? estimate = MeshMemoryProfile.Estimate(id, request);
        if (estimate is null)
        {
            return new MemoryFit { Verdict = MemoryFitVerdict.Unknown, EffectiveTier = tier, Reason = $"No device-memory peak is recorded for '{id}'." };
        }
        long totalBytes = TotalBytes(backend);
        if (totalBytes <= 0)
        {
            return new MemoryFit
            {
                Verdict = MemoryFitVerdict.Unknown,
                Estimate = estimate,
                EffectiveTier = tier,
                Reason = $"{backend.Capabilities.Name} does not report its memory.",
            };
        }
        MemoryFit fit = limits.VramLimitBytes is null && limits.VramReserveBytes is null
            ? MeshMemoryProfile.Judge(estimate, totalBytes, tier)
            : MeshMemoryProfile.BoundedFit(estimate, totalBytes, tier, limits,
                MemoryReservation.Available(backend.DeviceKey, RecipeMemoryAdmission.DeviceRoom(backend, limits, idleBytes: 0)));
        return MeshMemoryProfile.WithInputAssumptions(id, request, fit);
    }

    /// <summary>A language model's fit: its checkpoint's residency plan against free host RAM, read from headers before anything is mapped.</summary>
    private static MemoryFit TextFit(string path, VramTier tier, MemoryPolicy limits)
    {
        using DeepSeekV41Checkpoint checkpoint = DeepSeekV41Checkpoint.Open(path);
        MemoryEstimate estimate = TextMemoryProfile.Estimate(checkpoint);
        // Null is unreadable; zero is a full cgroup, a known fit question the planner answers.
        DeepSeekV41HostPlanner.DemandSupported(limits);
        if (MemoryReservation.Available("host", HostMemoryInfo.LoadRoomBytes()) is not { } availableBytes)
        {
            return new MemoryFit
            {
                Verdict = MemoryFitVerdict.Unknown,
                Estimate = estimate,
                EffectiveTier = tier,
                Reason = "Host memory is not readable, so the fit is unknown.",
            };
        }
        ResidencyPlan plan = DeepSeekV41HostPlanner.Plan(DeepSeekV41HostPlanner.Demand(checkpoint), availableBytes, limits);
        return new MemoryFit
        {
            Verdict = plan.Verdict,
            Estimate = estimate,
            CapacityBytes = plan.AvailableBytes,
            EffectiveTier = tier,
            Reason = plan.Reason,
        };
    }

    private MemoryFit AssessGlmLoop(string directory, TextDeviceSlot? slot, TextRequest text,
        MemoryPolicy limits, VramTier tier, CancellationToken cancel)
    {
        long budget = GlmLoopHostPlanner.RequireBudget(_engine.Options.Glm54StreamingBudgetBytes);
        // Keep the tokenizer and credited folded matrices alive while sampling the warm budget.
        TextDeviceSlot? warm = slot is not null && TextDeviceSlot.SameModelPath(slot.LoadedPath, directory) ? slot : null;
        if (warm is not null && !warm.Lock.Wait(0, cancel))
            return new MemoryFit { Verdict = MemoryFitVerdict.Unknown, EffectiveTier = tier, Reason = "The GLM-5.4 slot is busy. Retry the estimate when idle." };
        try
        {
            GlmLoopTextModel? loaded = warm is not null && TextDeviceSlot.SameModelPath(warm.LoadedPath, directory)
                ? warm.HostReference as GlmLoopTextModel : null;
            StreamedTextMemory.Admission admission = GlmLoopHostPlanner.Memory(loaded?.FoldedBytes ?? 0)
                .Assess(budget, limits, _engine.HostMemoryProbe, cancel, cached: loaded is not null);
            if (admission.Plan.Verdict == MemoryFitVerdict.Streamed) CheckGlmPrompt(directory, text, loaded);
            return admission.Preview(tier);
        }
        finally { warm?.Lock.Release(); }
    }

    private static void CheckGlmPrompt(string directory, TextRequest request, GlmLoopTextModel? loaded)
    {
        if (loaded is null) GlmLoopHostPlanner.RequireRelease(directory);
        if (request.RawTokenIds is not null || request.IsLoadOnly) return;
        (ModelAssets.Tokenizers.ILlmTokenizer tokenizer, LLM.ChatTemplates.IChatTemplate template) = loaded is null
            ? GlmLoopTextModel.ReadPromptAssets(directory) : (loaded.Tokenizer, loaded.Template);
        GlmLoopHostPlanner.Context.CheckPrompt(request, tokenizer, template);
    }

    private static void CheckLingPrompt(string directory, TextRequest request, Ling33FlashTextModel? loaded)
    {
        if (loaded is null) Ling33FlashHostPlanner.RequireRelease(directory);
        if (request.RawTokenIds is not null || request.IsLoadOnly) return;
        if (loaded is not null) Ling33FlashHostPlanner.Context.CheckPrompt(request, loaded.Tokenizer, loaded.Template);
        else
        {
            (ModelAssets.Tokenizers.ILlmTokenizer tokenizer, LLM.ChatTemplates.IChatTemplate template) = TextService.LingPromptAssets(directory);
            Ling33FlashHostPlanner.Context.CheckPrompt(request, tokenizer, template);
        }
    }

    /// <summary>Nested text options may narrow the estimate or server limits, never replace them.</summary>
    internal static MemoryPolicy ResolveTextLimits(MemoryPolicy? server, MemoryEstimateRequest estimate)
    {
        MemoryPolicy? nested = estimate.Text?.Memory;
        // Native and CLI previews carry the same policy in both fields. Bind its ratios once, in the
        // inherited device order, before the executor moves the primary stage to the front.
        if (nested is null || estimate.Memory is null || ReferenceEquals(nested, estimate.Memory))
            return MemoryPolicy.Resolve(server, nested ?? estimate.Memory);
        return MemoryPolicy.Resolve(MemoryPolicy.Resolve(server, estimate.Memory), nested);
    }

    /// <summary>Report the inherited policy without creating an unrelated recipe backend.
    /// Legacy low-VRAM modes change levers only, so their tier remains Auto.</summary>
    private VramTier PreviewTier(VramOverrides? overrides, IBackend? backend = null)
    {
        if (backend is not null) return VramPolicyRegistry.Resolve(backend, overrides).Tier;
        VramPolicy policy = VramPolicyScope.Current ?? _engine.Options.VramPolicy ?? VramPolicyRegistry.Resolve(null);
        return VramPolicyResolver.Apply(policy, overrides).Tier;
    }

    /// <summary>A GGUF language model's fit: the placement planner's answer for the engine's device, with the setting's mode and
    /// <see cref="TextPlacementPlanner.MinContextTokens"/> of context. A model already loaded fits as it was placed, since its own
    /// weights are already out of the free memory a fresh plan would read. A planning failure (no CUDA device, an unreadable
    /// header) reads as <see cref="MemoryFitVerdict.Unknown"/> rather than an exception.</summary>
    private MemoryFit GgufTextFit(string path, MemoryEstimateRequest estimate)
    {
        TextRequest input = estimate.Text ?? new TextRequest { Messages = [] };
        if (estimate.Memory is not null)
            input = input with { Memory = ResolveTextLimits(_engine.MemoryPolicy, estimate) };
        TextService service = (TextService)_engine.Text;
        input = service.ResolveAuto(path, input, preview: true);
        string device = service.NormalizeDeviceKey(input.Device);
        TextDeviceSlot? slot = service.SlotFor(device);
        VramTier tier = PreviewTier(estimate.Vram, slot is not null && TextDeviceSlot.SameModelPath(slot.LoadedPath, path) ? slot.Backend : null);
        if ((slot?.SchedulerRefusal ?? slot?.CollectiveReuseRefusal(path)) is string slotRefusal)
            return new MemoryFit { Verdict = MemoryFitVerdict.Unknown, EffectiveTier = tier, Reason = slotRefusal };
        string[] shards = service.ResolveShardDevices(device);
        string[] keys = shards.Length > 1 ? shards.Select(BackendFactory.CanonicalDeviceKey).ToArray() : [device];
        string arch = TextService.PeekArchitecture(path);
        if (GgufRouteAdmission.ValidateCurrent(path, arch, device, shards, _engine.Placement.TensorParallelDegree,
            input, slot) is string unsupported)
        {
            if (device == "cpu" && arch == LLM.Models.MossVl.MossVlConfig.ModelType && !TextDeviceSlot.SameModelPath(slot?.LoadedPath, path)
                && MossVlCpuProfile.Read(path) is { } moss)
                return moss.Preview(_engine.HostMemoryProbe(), input.Memory ?? new MemoryPolicy(), tier);
            return new MemoryFit { Verdict = MemoryFitVerdict.Unknown, EffectiveTier = tier, Reason = unsupported };
        }
        if (keys.Length > 1 && (LLM.Ssm.SsmLanguageModel.IsSsmArchitecture(arch) && !LLM.Ssm.SsmLanguageModel.SupportsLayerSplit(arch) || _engine.Placement.TensorParallelDegree > 1
            || keys.Any(static key => BackendFactory.Kind(key) != "cuda")))
            return new MemoryFit { Verdict = MemoryFitVerdict.Unknown, EffectiveTier = tier,
                Reason = $"This forecast does not support the configured split for {arch}." };
        bool cpu = keys[0] == "cpu";
        bool profiled = HybridMemoryProfile.Handles(arch, cpu) || cpu && CpuTransformerAdmission.Supports(arch, path, input);
        if (BackendFactory.Kind(keys[0]) != "cuda" && !profiled)
            return new MemoryFit { Verdict = MemoryFitVerdict.Unknown, EffectiveTier = tier,
                Reason = $"No {keys[0]} memory forecast for {arch} GGUF with the requested features." };
        foreach (LoadedModelPlacement loaded in _engine.Text.LoadedPlacements)
        {
            if (loaded.DeviceKey == device && slot?.Scheduler is not { IsStopping: true }
                && TextDeviceSlot.SameModelPath(loaded.ModelPath, path))
            {
                if (service.PreviewWarmPrefetchRefusal(loaded, input) is { } rejected)
                    return FitFromPlacement(IncludeRefusedCandidate(rejected, input), tier);
                TextService.ValidateReuse(loaded.Placement, input.Memory ?? new MemoryPolicy(), input);
                return FitFromPlacement(TextPlacementProbe.IncludeCpuRejection(service.PreviewLoaded(loaded, input), input.CpuRejection), tier);
            }
        }
        try
        {
            TextPlacement plan;
            if (keys.Length > 1)
                plan = TextService.PlanFixedSplit(path, input, keys, device.Contains('+') ? null : _engine.Placement.ShardRatios,
                    preview: true);
            else if (BackendFactory.Kind(device) == "vulkan")
            {
                // Vulkan needs live backend telemetry. Only borrow the primary when routing selected it.
                bool primary = device.Equals(_engine.BackendSelector, StringComparison.OrdinalIgnoreCase)
                    || (estimate.Text?.Device is null && input.Memory?.Devices is null && input.Memory?.PrimaryDevice is null);
                using IBackend? temporary = primary ? null : BackendFactory.Create(device);
                if (temporary is not null) _engine.ApplyVramPolicy(temporary);
                IBackend selected = temporary ?? _engine.Backend;
                tier = PreviewTier(estimate.Vram, selected);
                plan = service.PreviewSlot(device, path, input, selected);
            }
            else
                plan = service.PreviewSlot(device, path, input, autoCandidate: input.Memory?.Prefetch == "on");
            if (PreviewPrefetchRefusal(plan, input, tier) is { } refusal) return refusal;
            if (plan.AssumedContext) plan = plan with { AssumedContext = true, Reason = $"Default context. {plan.Reason}" };
            return FitFromPlacement(plan, tier);
        }
        catch (Exception ex) when (ex is not (OperationCanceledException or ArgumentException))
        {
            return new MemoryFit
            {
                Verdict = MemoryFitVerdict.Unknown,
                EffectiveTier = tier,
                Reason = $"The placement could not be planned: {ex.Message}",
            };
        }
    }

    /// <summary>Report the current request's probes even when prefetch is unavailable on an otherwise viable
    /// placement. A warm slot can carry probes from its original load. Never reuse those for a different request.</summary>
    internal static MemoryFit? PreviewPrefetchRefusal(TextPlacement plan, TextRequest input, VramTier tier)
    {
        if (input.Memory?.Prefetch != "on") return null;
        TextPlacement rejected = ExpertOffloadSetup.CheckPrefetch(plan, input.Memory, autoCandidate: true);
        return rejected.PrefetchRejected ? FitFromPlacement(IncludeRefusedCandidate(rejected, input), tier) : null;
    }

    private static TextPlacement IncludeRefusedCandidate(TextPlacement rejected, TextRequest input)
    {
        string primary = rejected.Devices[0];
        TextPlacementCandidate current = TextPlacementCandidate.Capture(primary, rejected);
        List<TextPlacementCandidate> probes = [.. input.AutoCandidates];
        int index = probes.FindIndex(candidate => candidate.Primary == primary);
        if (index < 0) probes.Add(current);
        else probes[index] = current;
        return rejected with { AutoCandidates = probes.AsReadOnly() };
    }

    /// <summary>A placement as a fit: one GPU and a split are both full-speed residency; expert offload works but runs part of the
    /// model on the CPU, so it reads as <see cref="MemoryFitVerdict.Streamed"/>; nothing fitting is
    /// <see cref="MemoryFitVerdict.Infeasible"/>.</summary>
    internal static MemoryFit FitFromPlacement(TextPlacement plan, VramTier tier) => new()
    {
        Verdict = plan.TelemetryMissing || plan.PrefetchRejected ? MemoryFitVerdict.Unknown
            : !plan.Feasible ? MemoryFitVerdict.Infeasible
            : plan.Mode == TextPlacementMode.Offload || plan.StorageBacked || plan.CpuExperts ? MemoryFitVerdict.Streamed
            : MemoryFitVerdict.Resident,
        CapacityBytes = plan.AvailableBytes,
        DeviceCapacityBytes = !plan.TelemetryMissing && plan.Mode != TextPlacementMode.Cpu
            && plan.DeviceBudgets is [var primary, ..] ? primary.AvailableBytes : null,
        Placement = plan,
        EffectiveTier = tier,
        Reason = plan.Reason,
    };

    /// <summary>Total VRAM of <paramref name="backend"/>, cached per backend instance (a SetBackend swap re-reads).</summary>
    private long TotalBytes(IBackend backend)
    {
        DeviceTotal? cached = Volatile.Read(ref _deviceTotal);
        if (cached is not null && ReferenceEquals(cached.Backend, backend))
        {
            return cached.TotalBytes;
        }
        long total = backend.GetVramInfo().TotalBytes;
        Volatile.Write(ref _deviceTotal, new DeviceTotal(backend, total));
        return total;
    }

    /// <summary>Only probe secondary CUDA stages used by the executor. A repeated ordinal shares its
    /// physical headroom and outstanding reservations across all stages.</summary>
    internal static long? PooledShardBytes(PlacementConfig placement, string primary, bool nWay, Func<int, GpuTopologyInfo?> probe)
    {
        long pooled = 0;
        string key = BackendFactory.CanonicalDeviceKey(primary);
        foreach (string device in RecipeMemoryAdmission.SecondaryShards(placement, nWay)
            .Select(BackendFactory.CanonicalDeviceKey).Distinct())
        {
            if (device == key) continue;
            if (RecipeDevicePlan.ProbeRoom(device, probe) is not long usable) return null;
            pooled = checked(pooled + (MemoryReservation.Available(device, usable) ?? 0));
        }
        return pooled;
    }

    /// <summary>One backend's total VRAM, immutable so it can be published with a single reference write.</summary>
    private sealed record DeviceTotal(IBackend Backend, long TotalBytes);
}
