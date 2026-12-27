using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Runtime;
using HartsyInference.Cuda;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Recipes.Image;
using HartsyInference.Engine.Requests;
using HartsyInference.LLM.DeepSeekV41;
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
    /// <summary>Total VRAM per CUDA ordinal, probed once per process: shard devices are sized from this rather than
    /// by constructing their backends, which would open a device context just to ask a question.</summary>
    private static readonly Lazy<IReadOnlyDictionary<int, long>> CudaTotals = new(() =>
        CudaTopology.Probe().ToDictionary(gpu => gpu.Ordinal, gpu => gpu.TotalMemoryBytes));

    private readonly InferenceEngine _engine;

    /// <summary>The backend whose total was last read, and that total. A device's size never changes, so routing asks
    /// the driver once per backend instead of taking the backend's op scope for every queued request. A reference
    /// swapped whole, so a concurrent reader never sees one backend's total paired with another backend.</summary>
    private DeviceTotal? _deviceTotal;

    internal MemoryEstimationService(InferenceEngine engine) => _engine = engine;

    /// <summary>Vision previews take source pixels. An image-backed perception model admits the grid it actually generates.</summary>
    internal static (ModelSpec Spec, MemoryEstimateRequest Request) ResolveVision(ModelSpec spec, MemoryEstimateRequest request)
    {
        if (spec.Modality != Modality.Vision) return (spec, request);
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

    /// <inheritdoc/>
    public Task<MemoryEstimate> EstimateAsync(ModelSpec spec, MemoryEstimateRequest request,
        CancellationToken cancel = default)
    {
        cancel.ThrowIfCancellationRequested();
        (spec, request) = ResolveVision(spec, request);
        if (spec.Modality == Modality.Vision && _engine.VisionInternal.HasDinov3Profile(spec, request))
        {
            PrimaryModelAdmission.Validate(_engine, spec.Modality, request.Memory, preview: true, vram: request.Vram, profiledCpu: true);
            return Task.FromResult(_engine.VisionInternal.Dinov3Estimate(spec.LocalPath!));
        }
        if (spec.Modality is Modality.Vision or Modality.Embedding)
            throw new NotSupportedException(PrimaryModelAdmission.MissingProfile(spec.Modality));
        if (spec.Modality == Modality.Mesh)
        {
            string id = MeshService.IdOf(spec);
            return Task.FromResult(MeshMemoryProfile.Estimate(id, new MeshRequest())
                ?? throw new NotSupportedException($"No device-memory peak is recorded for 3D model '{id}', so there is no estimate."));
        }
        if (spec.Modality == Modality.Text && TextMemoryProfile.Handles(spec.LocalPath))
        {
            return Task.FromResult(TextMemoryProfile.Estimate(spec.LocalPath!));
        }
        return Task.FromResult(CheckpointMemoryProfile.For(HostMemoryPreflight.ShardSetSpec(spec)).Estimate(request, static _ => true));
    }

    /// <inheritdoc/>
    public Task<MemoryFit> AssessAsync(ModelSpec spec, MemoryEstimateRequest request, CancellationToken cancel = default)
    {
        cancel.ThrowIfCancellationRequested();
        (spec, request) = ResolveVision(spec, request);
        if (spec.Modality is Modality.Vision or Modality.Embedding)
        {
            bool profiled = spec.Modality == Modality.Vision && _engine.VisionInternal.HasDinov3Profile(spec, request);
            PrimaryModelAdmission.Validate(_engine, spec.Modality, request.Memory, preview: true,
                vram: request.Vram, profiledCpu: profiled);
            if (profiled)
                return Task.FromResult(_engine.VisionInternal.AssessDinov3(spec.LocalPath!,
                    MemoryPolicy.Resolve(_engine.MemoryPolicy, request.Memory), cancel));
            return Task.FromResult(new MemoryFit
            {
                Verdict = MemoryFitVerdict.Unknown, Reason = PrimaryModelAdmission.MissingProfile(spec.Modality),
                EffectiveTier = VramPolicyRegistry.Resolve(_engine.Backend, request.Vram).Tier,
            });
        }
        IBackend backend = _engine.Backend;
        VramPolicy policy = VramPolicyRegistry.Resolve(backend, request.Vram);
        if (spec.Modality == Modality.Mesh)
            return Task.FromResult(AssessMesh(MeshService.IdOf(spec), new MeshRequest { Memory = request.Memory }, request.Vram));
        if (spec.Modality == Modality.Text && Directory.Exists(spec.LocalPath)
            && HfCheckpointDirectory.TryProbe(spec.LocalPath) is { } directory)
        {
            MemoryPolicy limits = ResolveTextLimits(_engine.MemoryPolicy, request);
            TextService service = (TextService)_engine.Text;
            TextRequest input = request.Text ?? new TextRequest { Messages = [] };
            TextRequest text = service.ResolveAuto(spec.LocalPath, input with { Memory = limits }, preview: true);
            string selector = service.NormalizeDeviceKey(text.Device);
            if (HfTextDirectoryLoader.ValidateDirectoryPolicy(directory, limits, selector, text.Placement,
                service.ResolveShardDevices(selector), BackendFactory.CudaKernelRefusal))
            {
                if (directory.ModelType == DeepSeekV41Config.ModelType)
                    return Task.FromResult(TextFit(spec.LocalPath, policy, limits));
                return Task.FromResult(new MemoryFit
                {
                    Verdict = MemoryFitVerdict.Unknown, EffectiveTier = policy.Tier,
                    Reason = $"The {directory.ModelType} directory runs on CPU and has no host memory forecast.",
                });
            }
            return Task.FromResult(new MemoryFit
            {
                Verdict = MemoryFitVerdict.Unknown, EffectiveTier = policy.Tier,
                Reason = $"The {directory.ModelType} directory has no memory forecast for {selector}.",
            });
        }
        if (spec.Modality == Modality.Text && GgufPlacementDevice(spec.LocalPath) is string device)
            return Task.FromResult(GgufTextFit(spec.LocalPath!, device, policy, request));

        MemoryPolicy memory = MemoryPolicy.Resolve(_engine.MemoryPolicy, request.Memory);
        if (_engine.MemoryPolicy is not null || request.Memory is not null)
        {
            RecipeMemoryAdmission.ValidatePlacement(memory, _engine.PlacementSelector, _engine.Placement);
            policy = VramPolicyRegistry.Resolve(backend, RecipeMemoryAdmission.Overrides(_engine.MemoryPolicy, request.Memory, request.Vram));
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
        MemoryEstimate estimate = profile.Estimate(request, backend.SupportsResidentQuant);
        PlacementConfig placement = _engine.Placement;
        long? room = RecipeMemoryAdmission.DeviceRoom(backend, memory, placement.IsSingle, _engine.IdleResidentBytes());
        long primary = RecipeMemoryAdmission.Capacity(Math.Max(0, totalBytes - PlacementPlanner.PerDeviceReserveBytes), memory,
            backend.DeviceKey, room);
        bool canStream = profile.Capabilities.HasFlag(MemoryCapabilities.BlockStreaming) && backend.StreamingCache is not null;
        MemoryFit onDevice = MemoryFitJudge.Judge(estimate, policy, canStream, primary,
            primary + PooledShardBytes(placement, profile.Capabilities), OnPrimary(placement, profile.Capabilities));
        HostMemoryDevice target = HostMemoryDevice.Of(backend, primary, policy);
        HostMemoryReading machine = _engine.HostMemoryProbe();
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
                onDevice = onDevice with { Verdict = MemoryFitVerdict.Streamed, Reason = "Weight streaming is enabled by the selected policy." };
            try
            {
                RecipeMemoryAdmission.Preview(machine, target, backend, memory, placement.IsSingle, host, estimate, streamed,
                    room);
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

    /// <summary>Whether a 3D request fits this engine's device by the peak recorded for it: <see cref="MemoryFitVerdict.Unknown"/> when the model has no recorded peak or the device reports no memory.</summary>
    internal MemoryFit AssessMesh(string id, MeshRequest request, VramOverrides? vram = null)
    {
        IBackend backend = _engine.Backend;
        VramTier tier = VramPolicyRegistry.Resolve(backend, vram).Tier;
        MemoryPolicy limits = MemoryPolicy.Resolve(_engine.MemoryPolicy, request.Memory);
        if (request.Memory is not null || _engine.MemoryPolicy is not null)
        {
            MemoryDevices.ValidatePlacement(limits, _engine.PlacementSelector, _engine.Placement);
            MeshMemoryProfile.ValidatePolicy(limits);
        }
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
        if (limits.VramLimitBytes is null && limits.VramReserveBytes is null)
            return MeshMemoryProfile.Judge(estimate, totalBytes, tier);
        long? room = RecipeMemoryAdmission.DeviceRoom(backend, limits, singleDevice: true, idleBytes: 0);
        return MeshMemoryProfile.BoundedFit(estimate, totalBytes, tier, limits, MemoryReservation.Available(backend.DeviceKey, room));
    }

    /// <summary>A language model's fit: its checkpoint's residency plan against free host RAM, read from headers before anything is mapped.</summary>
    private static MemoryFit TextFit(string path, VramPolicy policy, MemoryPolicy limits)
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
                EffectiveTier = policy.Tier,
                Reason = "Host memory is not readable, so the fit is unknown.",
            };
        }
        ResidencyPlan plan = DeepSeekV41HostPlanner.Plan(DeepSeekV41HostPlanner.Demand(checkpoint), availableBytes, limits);
        return new MemoryFit
        {
            Verdict = plan.Verdict,
            Estimate = estimate,
            CapacityBytes = plan.AvailableBytes,
            EffectiveTier = policy.Tier,
            Reason = plan.Reason,
        };
    }

    /// <summary>Nested text options may narrow the estimate or server limits, never replace them.</summary>
    internal static MemoryPolicy ResolveTextLimits(MemoryPolicy? server, MemoryEstimateRequest estimate) =>
        MemoryPolicy.Resolve(MemoryPolicy.Resolve(server, estimate.Memory), estimate.Text?.Memory);

    /// <summary>Keep GGUF requests on the text dispatch path so nested policy and explicit devices are checked on every backend.</summary>
    private string? GgufPlacementDevice(string? path)
    {
        if (path is null || !path.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase) || !File.Exists(path)) return null;
        return ((TextService)_engine.Text).NormalizeDeviceKey(null);
    }

    /// <summary>A GGUF language model's fit: the placement planner's answer for the engine's device, with the setting's mode and
    /// <see cref="TextPlacementPlanner.MinContextTokens"/> of context. A model already loaded fits as it was placed, since its own
    /// weights are already out of the free memory a fresh plan would read. A planning failure (no CUDA device, an unreadable
    /// header) reads as <see cref="MemoryFitVerdict.Unknown"/> rather than an exception.</summary>
    private MemoryFit GgufTextFit(string path, string device, VramPolicy policy, MemoryEstimateRequest estimate)
    {
        TextRequest input = estimate.Text ?? new TextRequest { Messages = [] };
        if (estimate.Memory is not null)
            input = input with { Memory = MemoryPolicy.Resolve(estimate.Memory, input.Memory) };
        input = ((TextService)_engine.Text).ResolveAuto(path, input, preview: true);
        TextService service = (TextService)_engine.Text;
        device = service.NormalizeDeviceKey(input.Device ?? device);
        string[] shards = service.ResolveShardDevices(device);
        string[] keys = shards.Length > 1 ? shards.Select(BackendFactory.CanonicalDeviceKey).ToArray() : [device];
        string arch = TextService.PeekArchitecture(path);
        if (GgufRouteAdmission.ValidateCurrent(path, arch, device, shards, _engine.Placement.TensorParallelDegree,
            input, service.SlotFor(device)) is string unsupported)
            return new MemoryFit { Verdict = MemoryFitVerdict.Unknown, EffectiveTier = policy.Tier, Reason = unsupported };
        if (keys.Length > 1 && (LLM.Ssm.SsmLanguageModel.IsSsmArchitecture(arch) && !LLM.Ssm.SsmLanguageModel.SupportsLayerSplit(arch) || _engine.Placement.TensorParallelDegree > 1
            || keys.Any(static key => BackendFactory.Kind(key) != "cuda")))
            return new MemoryFit { Verdict = MemoryFitVerdict.Unknown, EffectiveTier = policy.Tier,
                Reason = $"This forecast does not support the configured split for {arch}." };
        bool cpu = keys[0] == "cpu";
        bool profiled = HybridMemoryProfile.Handles(arch) || cpu && CpuTransformerAdmission.Supports(arch, path, input);
        if (BackendFactory.Kind(keys[0]) != "cuda" && !profiled)
            return new MemoryFit { Verdict = MemoryFitVerdict.Unknown, EffectiveTier = policy.Tier,
                Reason = $"No {keys[0]} memory forecast for {arch} GGUF with the requested features." };
        foreach (LoadedModelPlacement loaded in _engine.Text.LoadedPlacements)
        {
            if (loaded.DeviceKey == device &&
                string.Equals(Path.GetFullPath(loaded.ModelPath), Path.GetFullPath(path), StringComparison.Ordinal))
            {
                TextService.ValidateReuse(loaded.Placement, input.Memory ?? new MemoryPolicy(), input);
                return FitFromPlacement(TextPlacementProbe.IncludeCpuRejection(service.PreviewLoaded(loaded, input), input.CpuRejection), policy.Tier);
            }
        }
        try
        {
            TextPlacement plan = keys.Length > 1
                ? TextService.PlanFixedSplit(path, input, keys, device.Contains('+') ? null : _engine.Placement.ShardRatios)
                : ((TextService)_engine.Text).PreviewSlot(device, path, input,
                device.StartsWith("vulkan:", StringComparison.Ordinal) ? _engine.Backend : null);
            if (plan.AssumedContext) plan = plan with { AssumedContext = true, Reason = $"Default context. {plan.Reason}" };
            return FitFromPlacement(plan, policy.Tier);
        }
        catch (Exception ex) when (ex is not (OperationCanceledException or ArgumentException))
        {
            return new MemoryFit
            {
                Verdict = MemoryFitVerdict.Unknown,
                EffectiveTier = policy.Tier,
                Reason = $"The placement could not be planned: {ex.Message}",
            };
        }
    }

    /// <summary>A placement as a fit: one GPU and a split are both full-speed residency; expert offload works but runs part of the
    /// model on the CPU, so it reads as <see cref="MemoryFitVerdict.Streamed"/>; nothing fitting is
    /// <see cref="MemoryFitVerdict.Infeasible"/>.</summary>
    internal static MemoryFit FitFromPlacement(TextPlacement plan, VramTier tier) => new()
    {
        Verdict = plan.TelemetryMissing ? MemoryFitVerdict.Unknown
            : !plan.Feasible ? MemoryFitVerdict.Infeasible
            : plan.Mode == TextPlacementMode.Offload || plan.StorageBacked || plan.CpuExperts ? MemoryFitVerdict.Streamed
            : MemoryFitVerdict.Resident,
        CapacityBytes = plan.AvailableBytes,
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

    /// <summary>Which components count against the primary device: a text encoder or VAE placed on another device
    /// does not, provided the model actually honours component placement.</summary>
    private Func<MemoryComponent, bool> OnPrimary(PlacementConfig placement, MemoryCapabilities capabilities)
    {
        if (!capabilities.HasFlag(MemoryCapabilities.ComponentPlacement))
        {
            return static _ => true;
        }
        bool textEncoderAway = IsOtherDevice(placement.TextEncoderDevice);
        bool vaeAway = IsOtherDevice(placement.VaeDevice);
        return component => component switch
        {
            MemoryComponent.TextEncoder => !textEncoderAway,
            MemoryComponent.Vae => !vaeAway,
            _ => true,
        };
    }

    /// <summary>Usable VRAM the shard devices add to the denoiser's pool, when the model wires DiT sharding and it is
    /// enabled. Only CUDA shards are pooled, matching where sharding runs.</summary>
    private long PooledShardBytes(PlacementConfig placement, MemoryCapabilities capabilities)
    {
        if (!placement.EnableDitSharding || !capabilities.HasFlag(MemoryCapabilities.DitSharding))
        {
            return 0;
        }
        long pooled = 0;
        foreach (string device in placement.ShardDevices.Distinct(StringComparer.OrdinalIgnoreCase))
        {
            if (!IsOtherDevice(device) || BackendFactory.Kind(device) != "cuda")
            {
                continue;
            }
            if (CudaTotals.Value.TryGetValue(BackendFactory.ParseOrdinal(device), out long total))
            {
                pooled += Math.Max(0, total - PlacementPlanner.PerDeviceReserveBytes);
            }
        }
        return pooled;
    }

    private bool IsOtherDevice(string? selector) =>
        !string.IsNullOrWhiteSpace(selector)
        && !BackendFactory.CanonicalDeviceKey(selector).Equals(
            BackendFactory.CanonicalDeviceKey(_engine.BackendSelector), StringComparison.OrdinalIgnoreCase);

    /// <summary>One backend's total VRAM, immutable so it can be published with a single reference write.</summary>
    private sealed record DeviceTotal(IBackend Backend, long TotalBytes);
}
