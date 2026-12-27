using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Recipes;

namespace HartsyInference.Engine.Planning.Memory;

/// <summary>Applies request restrictions and accounts for construction alongside other loads in this process.</summary>
internal static class RecipeMemoryAdmission
{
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
        if (!placement.IsSingle && (memory.VramLimitBytes is not null || memory.VramReserveBytes is not null))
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
        if (placement.ContextParallelDevices.Count >= 2 && Supports(MemoryCapabilities.ContextParallel))
        {
            string[] ranks = placement.ContextParallelDevices.Select(BackendFactory.CanonicalDeviceKey).ToArray();
            if (ranks[0] == key && ranks.Distinct().Count() == ranks.Length && ranks.Skip(1).Any(OtherGpu)) return;
        }
        throw new NotSupportedException("The configured devices do not provide a supported split for this recipe.");
    }

    /// <summary>Raw device room before subtracting pending claims. Only measured idle bytes can be recovered on a model switch.</summary>
    internal static long? DeviceRoom(IBackend backend, MemoryPolicy memory, bool singleDevice, long idleBytes)
    {
        if (!singleDevice || !backend.Device.IsGpu) return null;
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

    /// <summary>Validates the same construction claims as a live admission, without reserving anything.</summary>
    internal static void Preview(HostMemoryReading machine, HostMemoryDevice device, IBackend backend, MemoryPolicy memory,
        bool singleDevice, HostMemoryFit host, MemoryEstimate estimate, bool streamed, long? rawRoom)
    {
        foreach (MemoryClaim claim in Claims(machine, device, backend, memory, singleDevice, false, host, estimate, streamed, rawRoom))
        {
            if (MemoryReservation.Available(claim.Resource, claim.AvailableBytes) is long free && claim.RequiredBytes > free)
                throw MemoryReservation.Refusal(claim, free, claim.AvailableBytes!.Value - free);
        }
    }

    private static bool HostBound(MemoryPolicy memory) =>
        memory.RamLimitBytes is not null || memory.RamReserveBytes is not null || !memory.AllowsStorage;

    private static bool DeviceBound(MemoryPolicy memory) =>
        memory.VramLimitBytes is not null || memory.VramReserveBytes is not null || !memory.AllowsCpuOffload || memory.Mode == "gpu";

    /// <summary>An unprofiled recipe cannot claim to enforce a user-specified limit.</summary>
    internal static bool RequiresProfile(MemoryPolicy memory) =>
        HostBound(memory) || DeviceBound(memory) || memory.PinnedRamLimitBytes is not null;

    /// <summary>Reserves known allocations before a cold load. A cached pipeline is only checked against the request caps.</summary>
    internal static MemoryReservation? Admit(ModelSpec spec, MemoryEstimateRequest request, HostMemoryReading machine,
        HostMemoryDevice device, IBackend backend, MemoryPolicy memory, bool singleDevice, bool cached, long idleBytes, CancellationToken cancel)
    {
        cancel.ThrowIfCancellationRequested();
        MemoryDevices.ValidateBackend(backend, memory);
        bool limits = RequiresProfile(memory);
        if (cached && !limits) return null;
        long? rawRoom = cached ? null : DeviceRoom(backend, memory, singleDevice, idleBytes);
        if (!cached && DeviceBound(memory) && backend.Device.IsGpu && singleDevice && rawRoom is null)
            throw new NotSupportedException("The requested VRAM budget requires device telemetry.");
        device = device with { UsableBytes = Capacity(device.UsableBytes, memory, backend.DeviceKey, rawRoom) };
        HostMemoryFit? host = HostMemoryPreflight.Check(spec, device, machine, EngineKnobs.HostRamRefuse.Value, request);
        if (host is null)
        {
            if (limits) throw new NotSupportedException($"Cannot enforce memory limits for {spec.Requested}. Its memory profile is unavailable.");
            return null;
        }

        CheckpointMemoryProfile profile = CheckpointMemoryProfile.For(HostMemoryPreflight.ShardSetSpec(spec));
        MemoryEstimate estimate = profile.Estimate(request, device.ResidentQuant);
        bool streamed = HostMemoryPreflight.Streams(profile, device, estimate);
        List<MemoryClaim> claims = Claims(machine, device, backend, memory, singleDevice, cached, host, estimate, streamed, rawRoom);
        return claims.Count == 0 ? null : MemoryReservation.Acquire(claims, cancel);
    }

    /// <summary>After construction the weights already affect free readings. Hold the largest phase's incremental work
    /// through generation, including streamed frames, and account for actual dimensions on cache hits.</summary>
    internal static MemoryReservation? ReserveActivations(ModelSpec spec, MemoryEstimateRequest request, IBackend backend,
        MemoryPolicy memory, CancellationToken cancel)
    {
        if (!backend.Device.IsGpu) return null;
        bool capped = memory.VramLimitBytes is not null || memory.VramReserveBytes is not null;
        MemoryEstimate estimate;
        try
        {
            estimate = CheckpointMemoryProfile.For(HostMemoryPreflight.ShardSetSpec(spec)).Estimate(request, backend.SupportsResidentQuant);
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
            bool streams = backend.StreamingCache is not null && vram.WeightStreaming != LeverState.Off;
            _ = DeviceClaimBytes(estimate, vram, memory, streams, cap);
        }
        long activation = estimate.Phases.Select(static phase => phase.ActivationBytes).DefaultIfEmpty().Max();
        if (activation == 0) return null;
        long? available = DeviceRoom(backend, memory, true, 0);
        if (activation > available)
        {
            backend.TrimMemoryPool();
            available = DeviceRoom(backend, memory, true, 0);
        }
        if (available is not long free)
        {
            if (capped) throw new NotSupportedException("Free VRAM is unknown during generation.");
            return null;
        }
        long room = Math.Min(free, memory.VramLimitBytes ?? long.MaxValue);
        return MemoryReservation.Acquire([new MemoryClaim(backend.DeviceKey, activation, room)], cancel);
    }

    /// <summary>BlockStreamingScope sizes its resident prefix against physical free memory. Its minimum window
    /// is not a per-request budget. With a limit or reserve, charge the full peak or refuse an unenforceable fit.</summary>
    internal static long DeviceClaimBytes(MemoryEstimate estimate, VramPolicy vram, MemoryPolicy memory, bool streamed, long usable)
    {
        bool unload = vram.PhaseUnload != LeverState.Off;
        long resident = estimate.PeakBytes(unload, static _ => true);
        long bytes = streamed ? estimate.FloorBytes(unload, static _ => true) : resident;
        if (DeviceBound(memory) && bytes > usable)
            throw new OutOfVramException($"The {estimate.FamilyId} peak needs {bytes:N0} bytes, exceeding its {usable:N0} byte budget.")
                { RetryCannotHelp = true };
        if (!streamed || (memory.VramLimitBytes is null && memory.VramReserveBytes is not > 0)) return bytes;
        if (resident > usable)
            throw new NotSupportedException($"Only the streaming window for {estimate.FamilyId} fits the {usable:N0} byte VRAM budget. "
                + $"The executor cannot bound the resident blocks under this policy. The resident peak is {resident:N0} bytes. "
                + "Use automatic VRAM limits and reserves or reduce the workload and preview again.");
        return resident;
    }

    private static List<MemoryClaim> Claims(HostMemoryReading machine, HostMemoryDevice device, IBackend backend, MemoryPolicy memory,
        bool singleDevice, bool cached, HostMemoryFit host, MemoryEstimate estimate, bool streamed, long? rawRoom)
    {
        bool hostBound = HostBound(memory);
        bool gpuBound = DeviceBound(memory);
        long usable = device.UsableBytes;
        long hostBytes = hostBound ? host.Estimate.OwnedBytes : EngineKnobs.HostRamRefuse.Value && streamed ? host.Estimate.FirmBytes : 0;
        if (!memory.AllowsStorage) hostBytes = checked(hostBytes + host.Estimate.MappedBytes);
        if (memory.RamLimitBytes is long ramLimit && hostBytes > ramLimit)
            throw new OutOfHostMemoryException($"Host RAM needs {hostBytes:N0} bytes, exceeding its {ramLimit:N0} byte limit.", hostBytes, ramLimit);
        List<MemoryClaim> claims = [];
        if (memory.PinnedRamLimitBytes is long pinLimit && streamed)
        {
            long staging = host.Estimate.Parts.Where(static p => p.Name == "streaming staging").Sum(static p => p.OwnedBytes);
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
            if (machine.AvailableCommitBytes is long commit)
                claims.Add(new MemoryClaim("commit", Math.Min(hostBytes, host.Estimate.OwnedBytes), commit));
        }
        if (singleDevice && backend.Device.IsGpu)
        {
            long bytes = DeviceClaimBytes(estimate, device.Policy, memory, streamed, usable);
            if (!cached && (gpuBound || estimate.Accuracy != MemoryEstimateAccuracy.HeaderOnly))
            {
                if (rawRoom is null && gpuBound) throw new NotSupportedException("The requested VRAM budget requires device telemetry.");
                if (rawRoom is not null) claims.Add(new MemoryClaim(backend.DeviceKey, bytes, rawRoom));
            }
        }
        return claims;
    }
}
