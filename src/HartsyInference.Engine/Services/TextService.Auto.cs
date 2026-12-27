using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Logging;
using HartsyInference.Cuda;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Services;

public sealed partial class TextService
{
    /// <summary>Choose a slot before acquiring its lock. The lock holder rechecks the choice against live budgets before upload.</summary>
    internal TextRequest ResolveAuto(string? path, TextRequest input, bool preview)
    {
        string primary = BackendFactory.CanonicalDeviceKey(PrimaryDeviceKey());
        TextRequest request = ResolveMemory(input, _engine.MemoryPolicy, primary);
        MemoryPolicy policy = request.Memory ?? new MemoryPolicy();
        string device = NormalizeDeviceKey(request.Device);
        ValidateCpuSelection(input.Device, _engine.RequestedBackend, device, policy);
        if (input.Device is not null || policy.PrimaryDevice is not null || device.Contains('+')
            || BackendFactory.HasExplicitOrdinal(_engine.RequestedBackend) || BackendFactory.Kind(device) != "cuda"
            || _engine.Placement.ShardDevices.Count > 1 || _engine.Placement.TensorParallelDegree > 1
            || TextPlacementModes.Parse(request.Placement ?? EngineKnobs.TextPlacement.Value) != TextPlacementMode.Auto
            || path is null || !path.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase) || !File.Exists(path))
            return request;
        if (_slots.TryGetValue(device, out TextDeviceSlot? current) && current.LoadedPath == path) return request;
        string architecture = PeekArchitecture(path);
        bool hybrid = HybridMemoryProfile.Handles(architecture);
        if (!hybrid && (SingleDeviceOnly(architecture) || architecture == LLM.Models.MossVl.MossVlConfig.ModelType)) return request;
        bool cpu = BackendFactory.Kind(_engine.RequestedBackend) == "auto" && policy.AllowsCpuCompute && policy.AllowsCpuFallback
            && (hybrid || CpuTransformerAdmission.Supports(architecture, path, request));
        if (!cpu && policy.Devices is { Count: 1 }) return request;

        // A split is useful only when no allowed card can keep the model resident by itself.
        // Evaluate a different primary without implicitly forcing the first plan's stage list.
        TextPlacement first = PreviewSlot(device, path, request);
        if (first is { Feasible: true, Mode: TextPlacementMode.Gpu }) return request;
        string selected = device;
        TextPlacement? best = first.Feasible ? first : null;
        IEnumerable<string> eligible = policy.Devices ?? CudaTopology.Probe().OrderByDescending(static gpu => gpu.FreeMemoryBytes)
            .ThenBy(static gpu => gpu.Ordinal).Select(static gpu => $"cuda:{gpu.Ordinal}").ToArray();
        foreach (string other in eligible)
        {
            if (other == device || BackendFactory.Kind(other) != "cuda") continue;
            if (_slots.TryGetValue(other, out TextDeviceSlot? warm) && warm.LoadedPath == path)
                return request with { Device = other };
            TextPlacement next = PreviewSlot(other, path, request);
            if (!next.Feasible) continue;
            if (next.Mode == TextPlacementMode.Gpu) return request with { Device = other };
            if (best is null || PreferCandidate(next, best))
            {
                selected = other;
                best = next;
            }
        }
        if (best is not null) return selected == device ? request : request with { Device = selected };
        if (!cpu) return request;
        if (!_slots.TryGetValue("cpu", out TextDeviceSlot? host) || host.LoadedPath != path)
        {
            try
            {
                TextPlacement fallback = PlanPlacement("cpu", path, request);
                if (!fallback.Feasible) return request with { CpuRejection = fallback.Reason };
            }
            catch (NotSupportedException unsupported)
            {
                return request with { CpuRejection = unsupported.Message };
            }
        }
        if (!preview) Logs.Warning($"[TextService] No allowed GPU fits. Using slower CPU execution. {first.Reason}");
        return request with { Device = "cpu", AutoFallbackReason = first.Reason };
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
    internal TextPlacement PreviewSlot(string key, string path, TextRequest request, IBackend? backend = null)
    {
        long replaceable = 0;
        if (BackendFactory.Kind(key) == "cuda" && _slots.TryGetValue(key, out TextDeviceSlot? slot) && slot.Lock.Wait(0))
        {
            try
            {
                replaceable = ReplaceableWeights(slot, key, path);
            }
            finally
            {
                slot.Lock.Release();
            }
        }
        return PlanPlacement(key, path, request, backend, replaceable);
    }

    /// <summary>Only a uniquely owned backend of the model being replaced can contribute measured cache bytes.</summary>
    internal static long ReplaceableWeights(TextDeviceSlot slot, string key, string path)
    {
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
