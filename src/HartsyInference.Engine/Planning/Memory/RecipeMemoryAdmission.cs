using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Recipes.Image;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Planning.Memory;

/// <summary>Applies request restrictions and accounts for construction alongside other loads in this process.</summary>
internal static class RecipeMemoryAdmission
{
    /// <summary>Pass the same limits to a recipe's phase handoffs as to its admission gate.</summary>
    internal static MemoryPolicy? GenerationMemory(MemoryPolicy? server, MemoryPolicy? request) =>
        server is null && request is null ? null : MemoryPolicy.Resolve(server, request);

    /// <summary>Only the executing recipe receives the resolved policy. The caller's request stays unchanged.</summary>
    internal static ImageRequest GenerationRequest(IRecipePipeline pipeline, ImageRequest request, MemoryPolicy? server) =>
        pipeline is AuraFlowRecipePipeline or MingImageRecipePipeline && (server is not null || request.Memory is not null)
            ? request with { Memory = GenerationMemory(server, request.Memory) } : request;

    /// <summary>A pinned policy or explicit keep-models setting takes precedence over automatic phase eviction.</summary>
    internal static bool RequiresDenoiserRetention(VramPolicy policy) =>
        VramLevers.KeepResident(policy)
        && (policy.KeepResident == LeverState.On || KnobStore.SourceOf(EngineKnobs.KeepModels.Id) != "default");

    /// <summary>Recheck the prepared text, denoiser and VAE phases against the complete budget.
    /// Physical free memory cannot enforce a smaller cap on a warm pipeline.</summary>
    internal static (bool BeforeText, bool BeforeVae)? RetentionPlan(MemoryEstimate estimate, VramPolicy policy, MemoryPolicy memory)
    {
        if (memory.VramLimitBytes is not long limit) return null;
        _ = DeviceClaimBytes(estimate, policy, memory, streamed: false, limit);
        if (estimate.PeakBytes(false, static _ => true) <= limit) return null;
        long besideDenoiser = limit - estimate.Phases.Single(static p => p.Component == MemoryComponent.Denoiser).WeightBytes;
        return (estimate.Phases.Single(static p => p.Component == MemoryComponent.TextEncoder).ResidentBytes > besideDenoiser,
            estimate.Phases.Single(static p => p.Component == MemoryComponent.Vae).ResidentBytes > besideDenoiser);
    }

    /// <summary>Translates request constraints into the levers consumed by the construction and generation scopes.</summary>
    internal static VramOverrides? Overrides(MemoryPolicy? server, MemoryPolicy? request, VramOverrides? current)
    {
        if (server is null && request is null) return current;
        MemoryPolicy policy = MemoryPolicy.Resolve(server, request);
        bool resident = !policy.AllowsCpuOffload || policy.Mode == "gpu";
        if (resident && (current?.WeightStreaming == LeverState.On || current?.ActivationOffload == LeverState.On))
            throw new ArgumentException("The requested streaming or activation offload conflicts with resident GPU execution.");
        VramOverrides result = (current ?? new VramOverrides()) with
        {
            WeightStreaming = resident ? LeverState.Off : current?.WeightStreaming,
            ActivationOffload = resident ? LeverState.Off : current?.ActivationOffload,
            HeadroomBytes = policy.VramReserveBytes is long reserve ? Math.Max(current?.HeadroomBytes ?? 0, reserve) : current?.HeadroomBytes,
            PrefetchAhead = policy.Prefetch == "off" ? 0 : current?.PrefetchAhead,
            KeepResident = policy.Retention switch
            {
                "keep" => LeverState.On,
                "unload" => LeverState.Off,
                _ => current?.KeepResident,
            },
            FreeAfterGeneration = policy.Retention switch
            {
                "unload" => LeverState.On,
                "keep" => LeverState.Off,
                _ => current?.FreeAfterGeneration,
            },
        };
        return result.IsEmpty ? null : result;
    }

    /// <summary>Disambiguates construction settings that cannot be changed by pushing a generation scope on a warm pipeline.</summary>
    internal static string CacheSuffix(VramOverrides? overrides, string? retention = null)
    {
        string levers = overrides is null || overrides.IsEmpty ? "" : $"memory:{overrides};";
        // Identical low-level overrides can also come from a caller without an engine retention policy.
        return retention is null ? levers : $"{levers}retention:{retention};";
    }

    /// <summary>The engine owns final-lease disposal. Do not also ask a recipe to free a possibly shared pipeline.</summary>
    internal static VramPolicy ConstructionPolicy(VramPolicy policy, string? retention) =>
        retention == "unload" ? policy with { FreeAfterGeneration = LeverState.Off } : policy;

    /// <summary>Text layer and tensor-parallel devices do not participate in image or video work.
    /// Only DiT sharding asks the recipe and its device gate to open these devices.</summary>
    internal static PlacementConfig ForRecipe(PlacementConfig placement) =>
        placement.EnableDitSharding || (placement.ShardDevices.Count == 0 && placement.ShardRatios is null && placement.TensorParallelDegree == 1)
            ? placement : placement with { ShardDevices = [], ShardRatios = null, TensorParallelDegree = 1 };

    /// <summary>Features that use only the primary forward must not inherit a sharded budget or
    /// reuse a pipeline constructed without the sharded preload checks.</summary>
    internal static PlacementConfig ForImage(PlacementConfig placement, IArchitectureRecipe recipe, ImageRequest? request)
    {
        if (request is null || placement.IsSingle) return placement;
        bool control = request.ControlNets is { Count: > 0 };
        if (placement.EnableDitSharding && (recipe is QwenImageRecipe && control || recipe is Flux1Recipe &&
            (control || request.Inpaint is not null || RegionalPromptResolver.HasRegionParts(request.Prompt)
            || RequestExtras.Image(request.Extra, RequestExtras.FluxToolsControlImage) is not null
            || request.IpAdapter?.PromptImages is { Count: > 0 } && RequestExtras.Number(request.Extra, RequestExtras.ReduxApplyStart, 0) > 0)))
            placement = ForRecipe(placement with { EnableDitSharding = false });
        if (placement.ContextParallelDevices.Count > 0 && recipe is QwenImageRecipe
            && (control || request.ReferenceImages is { Count: > 0 }))
            placement = placement with { ContextParallelDevices = [] };
        return placement;
    }

    /// <summary>Remove selectors for which EnsureBackend returns the primary. A bare Vulkan
    /// secondary may rank a different GPU unless it is the engine selector or pinned by policy.</summary>
    internal static PlacementConfig EffectivePlacement(PlacementConfig placement, string primary, string? engineSelector, bool pinSecondaries)
    {
        placement = ForRecipe(placement);
        if (placement.IsSingle) return placement;
        string key = BackendFactory.CanonicalDeviceKey(primary);
        string? Effective(string? selector)
        {
            if (string.IsNullOrWhiteSpace(selector) || selector.Trim().Equals(engineSelector?.Trim(), StringComparison.OrdinalIgnoreCase))
                return null;
            if (!pinSecondaries && !BackendFactory.HasExplicitOrdinal(selector) && BackendFactory.Resolve(selector) == "vulkan")
                return selector;
            return BackendFactory.CanonicalDeviceKey(selector) == key ? null : selector;
        }
        string? encoder = Effective(placement.TextEncoderDevice);
        string? vae = Effective(placement.VaeDevice);
        string? cfg = Effective(placement.CfgParallelDevice);
        if (encoder == placement.TextEncoderDevice && vae == placement.VaeDevice && cfg == placement.CfgParallelDevice)
            return placement;
        return placement with { TextEncoderDevice = encoder, VaeDevice = vae, CfgParallelDevice = cfg };
    }

    /// <summary>Stage zero always runs on the primary. Only recipes consuming DitShardBackends take
    /// every remaining stage. Others receive just the single DitShardBackend.</summary>
    internal static IEnumerable<string> SecondaryShards(PlacementConfig placement, bool nWay) =>
        !placement.EnableDitSharding ? [] : placement.ShardDevices.Skip(1).Take(nWay ? int.MaxValue : 1);

    /// <summary>A bare Vulkan selector ranks devices. It cannot prove the work leaves a Vulkan primary.</summary>
    internal static bool IsOtherDevice(string primary, string? selector)
    {
        if (string.IsNullOrWhiteSpace(selector)) return false;
        string device = BackendFactory.CanonicalDeviceKey(selector);
        string key = BackendFactory.CanonicalDeviceKey(primary);
        if (BackendFactory.Kind(key) == "vulkan" && BackendFactory.Kind(device) == "vulkan"
            && !BackendFactory.HasExplicitOrdinal(selector)) return false;
        return device != key;
    }

    /// <summary>Validate the selected route before constructing any secondary backend or returning a cache hit.</summary>
    internal static PlacementConfig ValidatePlacement(MemoryPolicy memory, string primary, PlacementConfig placement,
        MemoryCapabilities? capabilities = null, bool nWay = true, string? engineSelector = null, bool pinSecondaries = false)
    {
        if (memory.Mode == "offload" || memory.SplitMode is "expert" or "tensor" || memory.SplitRatios is not null)
            throw new NotSupportedException("This recipe does not implement the requested text or expert split. Use component or block placement.");
        placement = EffectivePlacement(placement, primary, engineSelector, pinSecondaries);
        if (!placement.IsSingle && (memory.Devices is not null || !memory.AllowsMultiGpu || memory.Mode == "gpu"))
        {
            // EnsureBackend reuses the primary for its own selector. With an engine policy it also
            // pins secondaries to canonical ordinals. With only a request policy, bare Vulkan ranks
            // independently, so treating the selector as ordinal zero could open an excluded GPU.
            string Resolve(string selector)
            {
                if (string.IsNullOrWhiteSpace(selector) || selector.Trim().Equals(engineSelector?.Trim(), StringComparison.OrdinalIgnoreCase))
                    return primary;
                if (BackendFactory.HasExplicitOrdinal(selector) || BackendFactory.Resolve(selector) != "vulkan") return selector;
                if (pinSecondaries) return BackendFactory.CanonicalDeviceKey(selector);
                throw new ArgumentException($"Secondary device '{selector}' ranks Vulkan GPUs automatically. "
                    + "Configure an explicit permitted ordinal such as vulkan:0 before restricting devices.");
            }
            placement = placement with
            {
                TextEncoderDevice = placement.TextEncoderDevice is string encoder ? Resolve(encoder) : null,
                VaeDevice = placement.VaeDevice is string vae ? Resolve(vae) : null,
                CfgParallelDevice = placement.CfgParallelDevice is string cfg ? Resolve(cfg) : null,
                ShardDevices = [.. placement.ShardDevices.Select(Resolve)],
                ContextParallelDevices = [.. placement.ContextParallelDevices.Select(Resolve)],
            };
        }
        int gpus = MemoryDevices.ValidatePlacement(memory, primary, placement);
        if (memory.Mode == "split" || memory.SplitMode is not null)
        {
            if (gpus < 2)
                throw new NotSupportedException("A split requires an engine with multiple configured GPUs.");
            ValidateSplit(memory, primary, placement, capabilities, nWay);
        }
        if (!placement.IsSingle && memory.ConstrainsVram)
            throw new NotSupportedException("This recipe cannot enforce per-device memory limits on a component or multi-device placement.");
        return placement;
    }

    /// <summary>Additional GPUs for other roles cannot satisfy a forced split. A preview checks the
    /// configuration first and the recipe's capabilities once its checkpoint profile is available.</summary>
    internal static void ValidateSplit(MemoryPolicy memory, string primary, PlacementConfig placement, MemoryCapabilities? capabilities, bool nWay)
    {
        string key = BackendFactory.CanonicalDeviceKey(primary);
        bool OtherGpu(string? selector) => IsOtherDevice(key, selector)
            && BackendFactory.IsDeviceKind(BackendFactory.Kind(BackendFactory.CanonicalDeviceKey(selector)));

        bool Supports(MemoryCapabilities role) => capabilities is null || capabilities.Value.HasFlag(role);

        bool encoder = OtherGpu(placement.TextEncoderDevice);
        bool vae = OtherGpu(placement.VaeDevice);
        bool encoderOnly = capabilities?.HasFlag(MemoryCapabilities.TextEncoderOnly) == true;
        bool component = Supports(MemoryCapabilities.ComponentPlacement) && (encoder || vae && !encoderOnly);
        if (memory.SplitMode == "component")
        {
            if (!Supports(MemoryCapabilities.ComponentPlacement))
                throw new NotSupportedException("This recipe runs its components on the primary backend. Component placement is unavailable.");
            if (encoderOnly && IsOtherDevice(key, placement.VaeDevice))
                throw new NotSupportedException("This recipe keeps the VAE on the primary device. Only the text encoder can be placed separately.");
            if (!component)
                throw new NotSupportedException("Component placement requires a text encoder or VAE on a second GPU.");
        }
        // The primary is always stage zero. Only the following entries supply shard backends.
        bool layers = Supports(MemoryCapabilities.DitSharding) && SecondaryShards(placement, nWay).Any(OtherGpu);
        if (memory.SplitMode == "layer" && !layers)
            throw new NotSupportedException("Layer placement requires a recipe with DiT sharding and a second GPU for its blocks.");
        if (component || layers || (OtherGpu(placement.CfgParallelDevice) && Supports(MemoryCapabilities.CfgParallel))) return;

        // EnsureCpBackends disables context parallelism if rank zero differs from the primary or ranks alias.
        if (placement.ContextParallelDevices.Count == 2 && Supports(MemoryCapabilities.ContextParallel))
        {
            string[] ranks = placement.ContextParallelDevices.Select(BackendFactory.CanonicalDeviceKey).ToArray();
            if (ranks[0] == key && ranks.Distinct().Count() == ranks.Length && ranks.Skip(1).Any(OtherGpu)) return;
        }
        throw new NotSupportedException("The configured devices do not provide a supported split for this recipe.");
    }

    /// <summary>Raw device room before subtracting pending claims. Only measured idle bytes can be recovered on a model switch.</summary>
    internal static long? DeviceRoom(IBackend backend, MemoryPolicy memory, long idleBytes)
    {
        if (!backend.Device.IsGpu) return null;
        long free, total;
        try
        {
            (free, total) = backend.GetVramInfo();
            free = MemoryDeviceInventory.ConstrainFree(backend, free);
        }
        catch (NotSupportedException)
        {
            return null;
        }
        if (total <= 0) return null;
        free = Math.Clamp(free, 0, total);
        long reclaimable = Math.Min(idleBytes, Math.Max(0, total - free));
        return Math.Max(0, free + reclaimable - (memory.VramReserveBytes ?? 0));
    }

    /// <summary>Apply competing reservations before choosing resident or streaming. Acquisition independently rechecks the raw room.</summary>
    internal static long Capacity(long usable, MemoryPolicy memory, string device, long? room)
    {
        long reserve = memory.VramReserveBytes ?? 0;
        long additional = Math.Max(0, reserve - Placement.PlacementPlanner.PerDeviceReserveBytes);
        long ceiling = Math.Min(Math.Max(0, usable - additional), memory.VramLimitBytes ?? long.MaxValue);
        return Math.Min(ceiling, MemoryReservation.Available(device, room) ?? long.MaxValue);
    }

    /// <summary>The default split allowance covers activations and workspaces. On staged resident
    /// routes, require both the full phase peak and enough memory for the largest weight set plus
    /// that allowance. User reserves remain additional to the phase peak.</summary>
    internal static long StagedCapacity(long usable, MemoryPolicy memory, string key, long? room,
        MemoryEstimate local, VramPolicy policy)
    {
        bool unload = policy.PhaseUnload != LeverState.Off;
        long weights = unload ? local.Phases.Select(static phase => phase.WeightBytes).DefaultIfEmpty().Max()
            : local.Phases.Sum(static phase => phase.WeightBytes);
        long peak = local.PeakBytes(unload, static _ => true);
        long allowance = Placement.PlacementPlanner.PerDeviceReserveBytes;
        long accounted = Math.Min(allowance, Math.Max(0, peak - weights));
        long ceiling = Math.Min(checked(usable + accounted),
            Math.Max(0, checked(usable + allowance) - (memory.VramReserveBytes ?? 0)));
        return Math.Min(Math.Min(ceiling, memory.VramLimitBytes ?? long.MaxValue), MemoryReservation.Available(key, room) ?? long.MaxValue);
    }

    /// <summary>Validates the same construction claims as a live admission, without reserving anything.</summary>
    internal static void Preview(HostMemoryReading machine, HostMemoryDevice device, IBackend backend, MemoryPolicy memory,
        HostMemoryFit host, MemoryEstimate estimate, bool streamed, long? rawRoom, IEnumerable<MemoryClaim>? secondary = null,
        bool pixVid = false, bool cached = false)
    {
        List<MemoryClaim> claims = Claims(machine, device, backend, memory, cached, host, estimate, streamed, rawRoom, pixVid);
        if (secondary is not null) claims.AddRange(secondary);
        ValidateClaims(claims);
    }

    /// <summary>Check the same pending claims used by admission without acquiring them.</summary>
    internal static void ValidateClaims(IEnumerable<MemoryClaim> claims, (long Host, long Commit)? pendingHost = null)
    {
        foreach (MemoryClaim claim in claims)
        {
            if (claim.AvailableBytes is null && claim.Resource is not ("host" or "commit"))
                throw new NotSupportedException($"Free memory is unknown on {claim.Resource}. Check device telemetry before loading.");
            if (claim.AvailableBytes is not long available) continue;
            long? snapshot = claim.Resource switch
            {
                "host" => pendingHost?.Host,
                "commit" => pendingHost?.Commit,
                _ => null,
            };
            long free = snapshot is long pending ? Math.Max(0, available - pending)
                : MemoryReservation.Available(claim.Resource, available)!.Value;
            if (claim.RequiredBytes > free)
                throw MemoryReservation.Refusal(claim, free, snapshot ?? available - free);
        }
    }

    /// <summary>Recipes have no automatic host reserve to replace. After merging server and
    /// request constraints, zero additional RAM headroom needs no proof of a full-generation
    /// bound. Preserve zero limits, device headroom overrides and other workloads' defaults.</summary>
    internal static MemoryPolicy RecipeBudget(MemoryPolicy memory) =>
        memory.RamReserveBytes == 0 ? memory with { RamReserve = null } : memory;

    internal static bool HostBound(MemoryPolicy memory) =>
        memory.RamLimitBytes is not null || memory.RamReserveBytes is not null || !memory.AllowsStorage;

    internal static string UnprofiledCpuGeneration(string family) =>
        $"The CPU generation peak for {family} is unprofiled. The host estimate covers loading only. "
        + "The requested host memory policy cannot be guaranteed.";

    private static bool DeviceBound(MemoryPolicy memory) =>
        memory.ConstrainsVram || !memory.AllowsCpuOffload || memory.Mode == "gpu";

    /// <summary>An unprofiled recipe cannot claim to enforce a user-specified limit.</summary>
    internal static bool RequiresProfile(MemoryPolicy memory) =>
        HostBound(RecipeBudget(memory)) || DeviceBound(memory) || memory.PinnedRamLimitBytes is not null;

    internal static string MissingComponent(string name) =>
        $"The header for {name} is missing or unreadable. Make the component available locally and preview again to verify memory limits.";

    /// <summary>Reserves known allocations before a cold load. A cached pipeline is only checked against the request caps.</summary>
    internal static MemoryReservation? Admit(ModelSpec spec, MemoryEstimateRequest request, HostMemoryReading machine,
        HostMemoryDevice device, IBackend backend, MemoryPolicy memory, PlacementConfig placement, bool cached, long idleBytes,
        CancellationToken cancel, Func<string, IBackend> resolve)
    {
        cancel.ThrowIfCancellationRequested();
        MemoryDevices.ValidateBackend(backend, memory);
        memory = RecipeBudget(memory);
        bool limits = RequiresProfile(memory);
        if (FastFramesLoadProfile.RecipeFor(spec) is { } fastFrames)
        {
            int frames = fastFrames.ResolveFrames(request);
            if (cached && !limits) return null;
            if (FastFramesLoadProfile.Supports(spec.LocalPath!, backend.Device.IsCpu))
                return FastFramesLoadProfile.Read(spec.LocalPath!, backend.Device.IsCpu,
                    RecipeDevicePlan.RunsOnCpu(placement.TextEncoderDevice, backend.Device.IsCpu), frames)
                    .Admit(machine, memory, cached, cancel);
            if (FastFramesLoadProfile.UnsupportedPolicy(memory, backend.Device.IsCpu) is string unsupportedPolicy)
                throw new NotSupportedException(unsupportedPolicy);
            request = request with { Frames = frames };
        }
        if (cached && !limits) return null;
        if (backend.Device.IsCpu && placement.IsSingle && spec.Modality == Modality.Image
            && CheckpointMemoryProfile.ForCpu(spec)?.Sd15Cpu is { } minimum)
            return minimum.Admit(machine, memory, cached, cancel);
        long? rawRoom = cached ? null : DeviceRoom(backend, memory, idleBytes);
        if (!cached && DeviceBound(memory) && backend.Device.IsGpu && rawRoom is null)
            throw new NotSupportedException("The requested VRAM budget requires device telemetry.");
        long originalUsable = device.UsableBytes;
        device = device with
        {
            UsableBytes = Capacity(device.UsableBytes, memory, backend.DeviceKey, rawRoom),
            Placement = placement,
            Primary = backend.Device.ToString(),
        };
        HostMemoryFit? host = HostMemoryPreflight.Check(spec, device, machine, EngineKnobs.HostRamRefuse.Value, request,
            out CheckpointMemoryProfile? profile);
        if (host is null || profile is null)
        {
            if (limits) throw new NotSupportedException($"Cannot enforce memory limits for {spec.Requested}. Its memory profile is unavailable.");
            return null;
        }

        if (request.WanExperts?.Unavailable(profile, backend.Device.IsCpu, placement) is string unsupported)
        {
            if (WanExpertPair.RequiresBound(memory)) throw new NotSupportedException(unsupported);
            Core.Logging.Logs.Warning($"[Memory] {unsupported} Using Wan's existing expert swap.");
        }
        if (profile.MissingStagedComponent is string missing)
        {
            string reason = MissingComponent(missing);
            if (limits) throw new NotSupportedException(reason);
            Core.Logging.Logs.Warning($"[Memory] {reason}");
        }
        MemoryEstimate estimate = profile.Estimate(request, device.ResidentQuant, device.Policy);
        bool streamed = HostMemoryPreflight.Streams(profile, device, estimate);
        // A fallback header can price the load while exposing no bound for CPU generation. Preserve
        // a specific shortfall first. Neither a warm hit nor an optional tensor that disables a more
        // precise profile should turn a load-only estimate into authorization for a hard host budget.
        if (backend.Device.IsCpu && spec.Modality is (Modality.Image or Modality.Video)
            && !profile.StagesAllWeights && HostBound(memory))
        {
            ValidateClaims(HostClaims(machine, memory, cached, host.Estimate, streamed));
            throw new NotSupportedException(UnprofiledCpuGeneration(profile.FamilyId));
        }
        RecipeDevicePlan plan = RecipeDevicePlan.Create(estimate, placement, profile.Capabilities, device.Primary,
            selector => profile.Estimate(request, resolve(selector).SupportsResidentQuant, device.Policy));
        if (backend.Device.IsGpu && profile.StagesAllWeights)
            device = device with { UsableBytes = StagedCapacity(originalUsable, memory, backend.DeviceKey, rawRoom, plan.Primary, device.Policy) };
        bool sharded = placement.EnableDitSharding && profile.Capabilities.HasFlag(MemoryCapabilities.DitSharding);
        List<MemoryClaim> claims = Claims(machine, device, backend, memory, cached, host, plan.ForAdmission(sharded), streamed, rawRoom,
            profile.UsesPixVidEncoder, plan.SecondaryClaims(device.Policy, selector => SecondaryRoom(resolve(selector)), activationsOnly: false));
        return claims.Count == 0 ? null : MemoryReservation.Acquire(claims, cancel);
    }

    internal static (string Key, long? Room) SecondaryRoom(IBackend backend)
    {
        long? free = DeviceRoom(backend, new MemoryPolicy(), 0);
        return (backend.DeviceKey, free is long bytes ? Math.Max(0, bytes - Placement.PlacementPlanner.PerDeviceReserveBytes) : null);
    }

    /// <summary>After construction the weights already affect free readings. Hold the largest phase's incremental work
    /// through generation, including streamed frames, and account for actual dimensions on cache hits.</summary>
    internal static MemoryReservation? ReserveActivations(ModelSpec spec, MemoryEstimateRequest request, IBackend backend,
        MemoryPolicy memory, PlacementConfig placement, Func<string, IBackend> resolve, Func<HostMemoryReading> readHost, CancellationToken cancel)
    {
        if (!backend.Device.IsGpu && placement.IsSingle && CheckpointMemoryProfile.ForStagedCpu(spec) is null) return null;
        memory = RecipeBudget(memory);
        bool capped = memory.ConstrainsVram;
        MemoryEstimate estimate;
        CheckpointMemoryProfile profile;
        try
        {
            profile = CheckpointMemoryProfile.For(HostMemoryPreflight.ShardSetSpec(spec));
            estimate = profile.Estimate(request, backend.SupportsResidentQuant, VramPolicyRegistry.Resolve(backend, request.Vram));
        }
        catch (Exception unreadable) when (!capped && unreadable is not (OperationCanceledException or OutOfMemoryException))
        {
            // Unprofiled recipes retain their existing runtime checks.
            return null;
        }
        if (!capped && estimate.Accuracy == MemoryEstimateAccuracy.HeaderOnly) return null;
        if (memory.VramLimitBytes is long cap)
        {
            // Effective geometry can differ from the request used to construct a cached recipe.
            VramPolicy vram = VramPolicyRegistry.Resolve(backend, request.Vram);
            bool streams = request.WanExperts is null && backend.StreamingCache is not null && vram.WeightStreaming != LeverState.Off;
            _ = DeviceClaimBytes(estimate, vram, memory, streams, cap);
        }
        RecipeDevicePlan plan = RecipeDevicePlan.Create(estimate, placement, profile.Capabilities, backend.Device.ToString());
        List<MemoryClaim> claims = [];
        long cpuWork = profile.StagesAllWeights
            ? RecipeDevicePlan.CpuWorkingBytes(estimate, placement, profile.Capabilities, backend.Device.IsCpu) : 0;
        if (cpuWork > 0)
        {
            // Resident copies already affect the host reading. Hold only incremental generation
            // workspace, including when one component of a GPU pipeline runs on CPU.
            long required = checked(profile.HostEstimate(false).StagedBytes + cpuWork);
            if (memory.RamLimitBytes is long cpuCap && required > cpuCap)
                throw new OutOfHostMemoryException(MemoryReservation.LimitReason("CPU weights and workspace", required, cpuCap),
                    required, cpuCap, cpuCap);
            HostMemoryReading reading = readHost();
            long? room = reading.LoadRoom(memory.AllowsStorage) is long availableHost
                ? Math.Max(0, availableHost - (memory.RamReserveBytes ?? 0)) : null;
            if (room is null && HostBound(memory))
                throw new NotSupportedException("Available RAM is unknown. Cannot enforce the requested host budget.");
            claims.Add(new MemoryClaim("host", cpuWork, room));
            if (reading.AvailableCommitBytes is long commit) claims.Add(new MemoryClaim("commit", cpuWork, commit));
        }
        if (plan.Secondary.Count > 0)
            claims.AddRange(plan.SecondaryClaims(VramPolicyRegistry.Resolve(backend, request.Vram),
                selector => SecondaryRoom(resolve(selector)), activationsOnly: true));
        long activation = GenerationDeviceBytes(plan.Primary, request.WanExperts is { Missing: null });
        if (activation > 0 && backend.Device.IsGpu)
        {
            long? available = DeviceRoom(backend, memory, 0);
            if (activation > available)
            {
                backend.TrimMemoryPool();
                available = DeviceRoom(backend, memory, 0);
            }
            // AuraFlow makes a live weight + activation claim per pass under this gate. A second generic
            // activation claim would count its workspace twice and prevent reclaiming the previous DiT.
            if (memory.ConstrainsVram && placement.IsSingle && estimate.FamilyId == "auraflow")
            {
                if (available is null) throw new NotSupportedException("Free VRAM is unknown during generation.");
            }
            else if (available is long free)
                claims.Add(new MemoryClaim(backend.DeviceKey, activation, Math.Min(free, memory.VramLimitBytes ?? long.MaxValue)));
            else if (capped)
                throw new NotSupportedException("Free VRAM is unknown during generation.");
        }
        return claims.Count == 0 ? null : MemoryReservation.Acquire(claims, cancel);
    }

    /// <summary>Incremental work after construction. MovieRoll releases Qwen after each prompt and
    /// Wan swaps experts during denoising. Each upload overlaps its own phase's activations only.</summary>
    internal static long GenerationDeviceBytes(MemoryEstimate primary, bool swapExpert)
    {
        long bytes = RecipeDevicePlan.WorkingBytes(primary);
        if (swapExpert)
            bytes = Math.Max(bytes, primary.Phases.Single(static p => p.Component == MemoryComponent.Denoiser).ResidentBytes);
        if (primary.FamilyId.Equals("movieroll", StringComparison.OrdinalIgnoreCase))
            bytes = Math.Max(bytes, primary.Phases.SingleOrDefault(static p => p.Component == MemoryComponent.TextEncoder).ResidentBytes);
        return bytes;
    }

    /// <summary>BlockStreamingScope sizes its resident prefix against physical free memory. Its minimum window
    /// is not a per-request budget. With a limit or reserve, charge the full peak or refuse an unenforceable fit.</summary>
    internal static long DeviceClaimBytes(MemoryEstimate estimate, VramPolicy vram, MemoryPolicy memory, bool streamed, long usable)
    {
        bool unload = vram.PhaseUnload != LeverState.Off;
        long resident = estimate.PeakBytes(unload, static _ => true);
        long bytes = streamed ? estimate.FloorBytes(unload, static _ => true) : resident;
        if (DeviceBound(memory) && bytes > usable)
        {
            if (memory.VramLimitBytes is long limit && bytes > limit)
                throw new OutOfVramException(MemoryReservation.LimitReason($"{estimate.FamilyId} peak VRAM", bytes, limit), bytes, limit);
            throw MemoryReservation.Refusal(new MemoryClaim($"{estimate.FamilyId} peak VRAM", bytes, usable), usable, 0);
        }
        if (!streamed || !memory.ConstrainsVram) return bytes;
        if (resident > usable)
            throw new NotSupportedException($"Only the streaming window for {estimate.FamilyId} fits the {usable:N0} byte VRAM budget. "
                + $"The executor cannot bound the resident blocks under this policy. The resident peak is {resident:N0} bytes. "
                + "Use automatic VRAM limits and reserves or reduce the workload and preview again.");
        return resident;
    }

    /// <summary>Fitting the minimum cannot establish a fit for generation.</summary>
    internal static MemoryFit PreviewHostLoad(HostMemoryReading machine, MemoryPolicy memory, VramTier tier,
        HostMemoryEstimate estimate, string reason, bool cached = false, long cachedWorkBytes = 0)
    {
        bool refused = false, competing = false;
        (long host, long commit) = MemoryReservation.PendingHost();
        try
        {
            List<MemoryClaim> claims = HostClaims(machine, memory, cached, estimate, streamed: false);
            if (cached && cachedWorkBytes > 0)
            {
                long? roomLeft = machine.LoadRoom(memory.AllowsStorage) is long live
                    ? Math.Max(0, live - (memory.RamReserveBytes ?? 0)) : null;
                claims.Add(new MemoryClaim("host", cachedWorkBytes, roomLeft));
                claims.Add(new MemoryClaim("commit", cachedWorkBytes, machine.AvailableCommitBytes));
            }
            ValidateClaims(claims, (host, commit));
        }
        catch (Exception failure) when (failure is OutOfHostMemoryException or NotSupportedException)
        {
            reason = failure.Message;
            refused = failure is OutOfHostMemoryException;
            competing = failure is OutOfHostMemoryException { BlockedByReservation: true };
        }
        long reserve = memory.RamReserveBytes ?? 0;
        long? free = machine.LoadRoom(memory.AllowsStorage) is long room ? Math.Max(0, room - reserve) : null;
        // A rejected load still reports its minimum. Retained weights reduce current free memory already.
        long required = cached ? cachedWorkBytes : HostLoadBytes(estimate, memory, streamed: false, cached: false);
        return new MemoryFit
        {
            Verdict = refused ? MemoryFitVerdict.Infeasible : MemoryFitVerdict.Unknown,
            EffectiveTier = tier,
            Reason = reason,
            Host = new HostMemoryFit
            {
                Verdict = refused ? HostMemoryVerdict.Infeasible : HostMemoryVerdict.Unknown,
                Estimate = estimate,
                Load = new HostLoadBudget(cached, required, free.HasValue ? Math.Max(0, free.Value - host) : null,
                    Math.Min(required, estimate.OwnedBytes),
                    machine.AvailableCommitBytes is long capacity ? Math.Max(0, capacity - commit) : null, reserve)
                {
                    PendingBytes = host,
                    PendingCommitBytes = commit,
                    BlockedByReservation = competing,
                },
                TotalBytes = machine.TotalBytes,
                Reason = reason,
            },
        };
    }

    private static long HostLoadBytes(HostMemoryEstimate estimate, MemoryPolicy memory, bool streamed, bool cached)
    {
        long hostBytes = HostBound(memory) ? estimate.OwnedBytes : EngineKnobs.HostRamRefuse.Value && streamed ? estimate.FirmBytes : 0;
        hostBytes = Math.Max(hostBytes, checked(estimate.StagedBytes + estimate.CpuWorkspaceBytes));
        if (cached) hostBytes -= estimate.ConversionScratchBytes;
        if (!memory.AllowsStorage) hostBytes = checked(hostBytes + estimate.AdditionalMappedBytes(cached));
        return hostBytes;
    }

    /// <summary>Check retained allocations against warm caps without reserving their bytes again.</summary>
    internal static long CheckHostLimit(HostMemoryEstimate estimate, MemoryPolicy memory, bool streamed, bool cached)
    {
        long hostBytes = HostLoadBytes(estimate, memory, streamed, cached);
        if (memory.RamLimitBytes is long ramLimit && hostBytes > ramLimit)
        {
            string resource = estimate.Video is not null ? "Host RAM through video rollout"
                : estimate.FirstPromptBytes > 0 ? "Host RAM through the first prompt" : "Host RAM";
            throw new OutOfHostMemoryException(MemoryReservation.LimitReason(resource, hostBytes, ramLimit, loadOnly: !estimate.Declared),
                hostBytes, ramLimit, ramLimit);
        }
        return hostBytes;
    }

    /// <summary>Host RAM and commit claims for owned copies and any required file-backed inputs.</summary>
    internal static List<MemoryClaim> HostClaims(HostMemoryReading machine, MemoryPolicy memory, bool cached,
        HostMemoryEstimate estimate, bool streamed)
    {
        bool hostBound = HostBound(memory);
        long hostBytes = CheckHostLimit(estimate, memory, streamed, cached);
        List<MemoryClaim> claims = [];
        if (memory.PinnedRamLimitBytes is long pinLimit && streamed)
        {
            long staging = estimate.Parts.Where(static p => p.Name == "streaming staging").Sum(static p => p.OwnedBytes);
            if (staging == 0 || staging > Math.Max(0, pinLimit - machine.PinnedBytes))
                throw new NotSupportedException("The streaming staging window cannot be guaranteed within the pinned RAM limit.");
            if (!cached) claims.Add(new MemoryClaim("pinned", staging, pinLimit - machine.PinnedBytes));
        }
        if (!cached && hostBytes > 0)
        {
            long? room = machine.LoadRoom(memory.AllowsStorage) is long free
                ? Math.Max(0, free - (memory.RamReserveBytes ?? 0)) : null;
            if (hostBound && room is null) throw new NotSupportedException("Available RAM is unknown. Cannot enforce the requested host budget.");
            claims.Add(new MemoryClaim("host", hostBytes, room));
            // Keep owned bytes pending even if commit first becomes measurable after eviction.
            claims.Add(new MemoryClaim("commit", Math.Min(hostBytes, estimate.OwnedBytes), machine.AvailableCommitBytes));
        }
        return claims;
    }

    internal static List<MemoryClaim> Claims(HostMemoryReading machine, HostMemoryDevice device, IBackend backend, MemoryPolicy memory,
        bool cached, HostMemoryFit host, MemoryEstimate estimate, bool streamed, long? rawRoom, bool pixVid,
        IEnumerable<MemoryClaim>? secondary = null)
    {
        List<MemoryClaim> claims = HostClaims(machine, memory, cached, host.Estimate, streamed);
        bool gpuBound = DeviceBound(memory);
        long usable = device.UsableBytes;
        if (backend.Device.IsGpu)
        {
            long bytes = DeviceClaimBytes(estimate, device.Policy, memory, streamed, usable);
            // PixVid's DiT has a generic estimate, but umT5 must preload the entire encoder.
            // Charge its phase only on the GPU that runs it, including the activation allowance.
            long preload = pixVid && !gpuBound && estimate.Accuracy == MemoryEstimateAccuracy.HeaderOnly
                ? estimate.Phases.SingleOrDefault(static p => p.Component == MemoryComponent.TextEncoder).ResidentBytes : 0;
            if (!cached && preload > 0)
            {
                if (rawRoom is not null && preload > usable)
                    throw MemoryReservation.Refusal(new MemoryClaim(backend.DeviceKey, preload, usable), usable, 0);
                claims.Add(new MemoryClaim(backend.DeviceKey, preload, rawRoom));
            }
            else if (host.Estimate.StagedBytes > 0 && estimate.Accuracy != MemoryEstimateAccuracy.HeaderOnly && rawRoom is not null && bytes > usable)
                throw MemoryReservation.Refusal(new MemoryClaim(backend.DeviceKey, bytes, usable), usable, 0);
            else if (!cached && (gpuBound || rawRoom == 0 || estimate.Accuracy != MemoryEstimateAccuracy.HeaderOnly))
            {
                if (rawRoom is null && gpuBound) throw new NotSupportedException("The requested VRAM budget requires device telemetry.");
                if (rawRoom is not null) claims.Add(new MemoryClaim(backend.DeviceKey, bytes, rawRoom));
            }
        }
        if (!cached && secondary is not null)
        {
            foreach (MemoryClaim claim in secondary)
                if (pixVid || gpuBound || estimate.Accuracy != MemoryEstimateAccuracy.HeaderOnly || claim.AvailableBytes is null or 0)
                    claims.Add(claim);
        }
        return claims;
    }
}
