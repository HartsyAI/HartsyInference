using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Logging;
using HartsyInference.Cuda;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.ModelAssets.Checkpoints;

namespace HartsyInference.Engine.Services;

public sealed partial class TextService
{
    /// <summary>Choose a slot before acquiring its lock. The lock holder rechecks the choice against live budgets before upload.</summary>
    internal TextRequest ResolveAuto(string? path, TextRequest input, bool preview,
        Func<string, TextRequest, TextPlacement>? forecast = null)
    {
        // A bare Auto requests the same search as an omitted selector. Keep auto:N pinned,
        // and preserve the original intent for the CPU fallback check on CPU-only machines.
        string? requested = input.Device;
        if (string.Equals(requested?.Trim(), "auto", StringComparison.OrdinalIgnoreCase))
            input = input with { Device = null };
        // A device list needs the original selector to distinguish a pinned ordinal from a default.
        bool restricted = input.Memory?.Devices is not null || _engine.MemoryPolicy?.Devices is not null;
        string primary = input.Device ?? input.Memory?.PrimaryDevice ?? _engine.MemoryPolicy?.PrimaryDevice
            ?? (restricted ? _engine.RequestedBackend : PrimaryDeviceKey());
        // Resolve a ranked Vulkan selection before comparing it with the GPU allowlist.
        TextRequest source = input.Device is { } selector && !BackendFactory.HasExplicitOrdinal(selector)
            && BackendFactory.CanonicalDeviceKey(selector) == "vulkan:0"
            ? input with { Device = NormalizeDeviceKey(selector) } : input;
        TextRequest request = ResolveMemory(source, _engine.MemoryPolicy, primary);
        MemoryPolicy policy = request.Memory ?? new MemoryPolicy();
        string device = NormalizeDeviceKey(request.Device);
        ValidateCpuSelection(requested, _engine.RequestedBackend, device, policy);
        bool pinned = input.Device is not null || BackendFactory.HasExplicitOrdinal(_engine.RequestedBackend);
        if (pinned && device != "cpu" && Directory.Exists(path)
            && ProbeHfDirectory(path) is { } directory
            && (HfTextDirectoryLoader.IsPinnedCpuStream(directory)
                || (HfTextDirectoryLoader.IsHy4Flash(directory) && _engine.Options.Hy4FlashStreamingBudgetBytes.HasValue)))
            throw new NotSupportedException($"The {directory.ModelType} streaming loader runs only on CPU. Use CPU or Auto placement.");
        if (policy.Prefetch == "on" && (path is null || !IsGgufCheckpoint(path)))
            throw new NotSupportedException(ExpertOffloadSetup.PrefetchRequirement);
        if (input.Device is not null || policy.PrimaryDevice is not null || device.Contains('+')
            || BackendFactory.HasExplicitOrdinal(_engine.RequestedBackend) || BackendFactory.Kind(device) != "cuda"
            || _engine.Placement.TensorParallelDegree > 1)
            return request;
        TextPlacementMode mode = TextPlacementModes.Parse(request.Placement ?? EngineKnobs.TextPlacement.Value);
        if (path is null || mode != TextPlacementMode.Auto && (_engine.Placement.ShardDevices.Count > 0
            || !TextPlacementProbe.SearchesAllowedGpus(mode, policy))) return request;
        if (_engine.Placement.ShardDevices.Count > 1)
            return ResolveVisionShard(path, request, device, policy, preview);
        if (!IsGgufCheckpoint(path)) return request;
        string architecture = PeekArchitecture(path);
        bool hybrid = HybridMemoryProfile.Handles(architecture);
        bool cpu = mode == TextPlacementMode.Auto && BackendFactory.Kind(_engine.RequestedBackend) == "auto"
            && policy.AllowsCpuCompute && policy.AllowsCpuFallback
            && policy.Prefetch != "on"
            && (HybridMemoryProfile.Handles(architecture, cpu: true) || CpuTransformerAdmission.Supports(architecture, path, request));
        if (!hybrid && SingleDeviceOnly(architecture))
        {
            // A looped GPU executor has no general split planner. Keep its existing default
            // unless the requested limits rule it out on every GPU. CPU admission still has
            // to validate the exact layout and live budgets before allocating anything.
            if (!cpu) return request;
            try
            {
                GgufRouteAdmission.Validate(path, architecture, device, [], 1, request);
                return request;
            }
            catch (NotSupportedException unsupported)
            {
                GgufRouteAdmission.Validate(path, architecture, "cpu", [], 1, request);
                TextPlacementCandidate rejected = new(device, device, TextPlacementMode.Gpu, false, false, 0, 0, unsupported.Message);
                if (!preview) Logs.Warning($"[TextService] Checking slower CPU execution. {unsupported.Message}");
                return request with { Device = "cpu", AutoCandidates = [rejected], AutoFallbackReason = unsupported.Message };
            }
        }
        if (!cpu && policy.Devices is { Count: 1 }) return request;

        // Check idle resident copies before opening a second copy. Only probe the full CUDA topology
        // after cheaper warm candidates and the primary have failed to produce a resident plan.
        IEnumerable<string> warm = _slots.Where(pair => pair.Value.Scheduler is not { IsStopping: true }
            && TextDeviceSlot.SameModelPath(pair.Value.LoadedPath, path) && pair.Key.StartsWith("cuda:", StringComparison.Ordinal)
            && !pair.Key.Contains('+') && (policy.Devices is null || policy.Devices.Contains(pair.Key)))
            .Select(pair => pair.Key).OrderBy(key => key == device ? 0 : 1).ThenBy(BackendFactory.ParseOrdinal);
        IEnumerable<string> Eligible()
        {
            if (policy.Devices is { } allowed) return allowed.Where(key => BackendFactory.Kind(key) == "cuda");
            return CudaTopology.Probe().Where(static gpu => TextPlacementProbe.AllowsCudaStage(gpu, false))
                .OrderByDescending(static gpu => gpu.FreeMemoryBytes)
                .ThenBy(static gpu => gpu.Ordinal).Select(static gpu => $"cuda:{gpu.Ordinal}");
        }
        TextPlacement Forecast(string key) => forecast?.Invoke(key, request) ?? AutoCandidate(key, path, request, policy);
        (string selected, TextPlacement best) = SelectAutoGpu(device, warm, Eligible, Forecast);
        request = request with { AutoCandidates = best.AutoCandidates };
        if (best.Feasible || !cpu) return selected == device ? request : request with { Device = selected };
        try
        {
            TextPlacement fallback = Forecast("cpu");
            request = request with { AutoCandidates = [.. best.AutoCandidates, TextPlacementCandidate.Capture("cpu", fallback)] };
            if (!fallback.Feasible) return request with { CpuRejection = fallback.Reason };
        }
        catch (NotSupportedException unsupported)
        {
            TextPlacementCandidate rejected = new("cpu", "cpu", TextPlacementMode.Cpu, false, false, 0, 0, unsupported.Message);
            return request with { CpuRejection = unsupported.Message, AutoCandidates = [.. best.AutoCandidates, rejected] };
        }
        if (!preview) Logs.Warning($"[TextService] No allowed GPU fits. Using slower CPU execution. {best.Reason}");
        return request with { Device = "cpu", AutoFallbackReason = best.Reason };
    }

    /// <summary>Keep the historical first-stage preference for unpinned MOSS-VL and Unlimited-SVG.
    /// Resolve it before locking so the slot, gate, capability probe and backend name the same GPU.</summary>
    private TextRequest ResolveVisionShard(string path, TextRequest request, string device, MemoryPolicy policy, bool preview)
    {
        if (!policy.AllowsMultiGpu || policy.AllowFallback == false) return request;
        string[] stages = ResolveShardDevices(device);
        if (stages.Length < 2 || stages.Any(static key => !BackendFactory.IsValidSelector(key) || BackendFactory.Kind(key) != "cuda"))
            return request;
        string first = BackendFactory.CanonicalDeviceKey(stages[0]);
        if (first == device) return request;
        bool vision = Directory.Exists(path)
            ? HfTextDirectoryLoader.IsSingleDeviceVision(HfCheckpointDirectory.TryProbe(path)?.ModelType)
            : IsGgufCheckpoint(path) && PeekArchitecture(path) == LLM.Models.MossVl.MossVlConfig.ModelType;
        if (!vision) return request;
        string[] keys = stages.Select(BackendFactory.CanonicalDeviceKey).ToArray();
        if (keys.Distinct().Count() != keys.Length) throw new ArgumentException("A split needs distinct devices.");
        foreach (string key in keys) MemoryDevices.RequireAllowed(key, policy);
        if (!preview) Logs.Warning($"[TextService] This vision-language model loads on one device. Using '{first}' only.");
        return request with { Device = first };
    }

    /// <summary>A warm slot must satisfy this request's policy, context and incremental costs. A busy slot
    /// remains queued on its current device and is checked again under the slot lock before execution.</summary>
    private TextPlacement AutoCandidate(string key, string path, TextRequest request, MemoryPolicy policy)
    {
        _slots.TryGetValue(key, out TextDeviceSlot? slot);
        if (slot?.SchedulerRefusal is string busy)
            return new TextPlacement(TextPlacementMode.Auto, false, [key], 0, 0, 0, busy) { TelemetryMissing = true };
        if (slot is null || slot.Scheduler is { IsStopping: true }
            || !TextDeviceSlot.SameModelPath(slot.LoadedPath, path) || slot.PlannedPlacement is not { } loaded)
            return PreviewSlot(key, path, request, autoCandidate: true);
        LoadedModelPlacement resident = new(key, path, loaded);
        if (PreviewWarmPrefetchRefusal(resident, request) is { } rejected) return rejected;
        try
        {
            ValidateReuse(loaded, policy, request);
        }
        catch (Exception error) when (error is ArgumentException or NotSupportedException or HartsyInferenceException)
        {
            return loaded with { Feasible = false, Reason = error.Message };
        }
        if (slot.Scheduler is not null && ScheduledRouteAllowed(request, LastImage(request) is not null))
            return loaded;
        TextPlacement current = PreviewLoaded(resident, request);
        // An active scheduler, or a slot whose model is changing, cannot supply a stable snapshot. Avoid
        // creating another copy for a transient busy signal. The caller still performs normal admission.
        return current.TelemetryMissing && (slot.HasLeases || slot.Lock.CurrentCount == 0 || !ReferenceEquals(slot.PlannedPlacement, loaded))
            ? loaded : current;
    }

    /// <summary>Visit each GPU once, preserve warm residency on ties and return the primary refusal when no GPU fits.</summary>
    internal static (string Device, TextPlacement Plan) SelectAutoGpu(string primary, IEnumerable<string> warm,
        Func<IEnumerable<string>> eligible, Func<string, TextPlacement> forecast)
    {
        IEnumerable<string> Candidates()
        {
            foreach (string key in warm) yield return key;
            yield return primary;
            foreach (string key in eligible()) yield return key;
        }
        string selected = primary;
        TextPlacement? best = null;
        List<TextPlacementCandidate> examined = [];
        foreach (string key in Candidates().Distinct(StringComparer.Ordinal))
        {
            TextPlacement next = forecast(key);
            examined.Add(TextPlacementCandidate.Capture(key, next));
            if (next.Feasible && next.Mode == TextPlacementMode.Gpu)
                return (key, next with { AutoCandidates = examined.AsReadOnly() });
            if (best is null || PreferCandidate(next, best) || !best.Feasible && key == primary)
            {
                selected = key;
                best = next;
            }
        }
        return (selected, best! with { AutoCandidates = examined.AsReadOnly() });
    }

    /// <summary>An explicit CPU selection is distinct from Auto resolving to CPU on a machine without an allowed GPU.</summary>
    internal static void ValidateCpuSelection(string? requested, string configured, string actual, MemoryPolicy policy)
    {
        if (actual != "cpu") return;
        string selector = string.IsNullOrWhiteSpace(requested) ? configured : requested;
        if (!policy.AllowsCpuFallback && BackendFactory.Kind(selector) == "auto")
            throw new ArgumentException("Auto resolved to CPU but CPU fallback is disabled.");
        MemoryDevices.RequireAllowed(actual, policy);
    }

    /// <summary>Consult an idle slot without waiting behind a generation. Never credit another engine or a global pool.</summary>
    internal TextPlacement PreviewSlot(string key, string path, TextRequest request, IBackend? backend = null, bool autoCandidate = false)
    {
        long replaceable = 0;
        bool? liveCudaF16 = null;
        if ((key == "cpu" || BackendFactory.Kind(key) == "cuda") && _slots.TryGetValue(key, out TextDeviceSlot? slot) && slot.Lock.Wait(0))
        {
            try
            {
                replaceable = ReplaceableWeights(slot, key, path);
                liveCudaF16 = LiveCudaKvSupport(slot, key);
            }
            finally
            {
                slot.Lock.Release();
            }
        }
        return PlanPlacement(key, path, request, backend, replaceable, autoCandidate, liveCudaF16);
    }

    /// <summary>Capture only capabilities from a backend the next single-device load can reuse.</summary>
    private static bool? LiveCudaKvSupport(TextDeviceSlot slot, string key) =>
        key.StartsWith("cuda:", StringComparison.Ordinal) && slot.ExtraStageBackends is null
            && slot.Backend is { } backend && backend.DeviceKey == key ? backend.SupportsF16KvCache : null;

    /// <summary>Only a uniquely owned backend of the model being replaced can contribute measured cache bytes.</summary>
    internal static long ReplaceableWeights(TextDeviceSlot slot, string key, string path)
    {
        if (key == "cpu") return ReplaceableCpuWeights(slot, path);
        if (slot.HasLeases || slot.Backend is not { } backend || slot.LoadedPath is null || slot.ExtraStageBackends is not null
            || backend.DeviceKey != key || !ReplacesLoadedModel(slot, path) || BackendFactory.Kind(key) != "cuda") return 0;
        return Math.Max(0, backend.GetDeviceMemoryUsage().WeightBytes);
    }

    /// <summary>Keep the earlier candidate on ties. Prefer a resident split over repeated transfers.</summary>
    internal static bool PreferCandidate(TextPlacement candidate, TextPlacement current)
    {
        if (!candidate.Feasible || current.Feasible && current.Mode == TextPlacementMode.Gpu) return false;
        if (!current.Feasible || candidate.Mode == TextPlacementMode.Gpu) return true;
        if (candidate.StorageBacked != current.StorageBacked) return !candidate.StorageBacked;
        if (candidate.CpuExperts != current.CpuExperts) return !candidate.CpuExperts;
        if (candidate.Mode != current.Mode) return candidate.Mode == TextPlacementMode.Split;
        return candidate.ExpertBudgetBytes > current.ExpertBudgetBytes;
    }
}
