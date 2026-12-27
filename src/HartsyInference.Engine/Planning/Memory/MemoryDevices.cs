using HartsyInference.Core.Backends;

namespace HartsyInference.Engine.Planning.Memory;

/// <summary>Resolves engine device constraints before constructing a backend or evicting a cached model.</summary>
internal static class MemoryDevices
{
    /// <summary>Preserves explicit ordinals, including auto:N. An unpinned selector prefers the policy's primary.</summary>
    internal static string Primary(string selector, MemoryPolicy? policy)
    {
        if (policy is null) return selector;
        string kind = BackendFactory.Kind(selector);
        if (!BackendFactory.HasExplicitOrdinal(selector) && kind != "cpu")
        {
            if (policy.PrimaryDevice is string preferred)
            {
                if (kind != "auto" && BackendFactory.Kind(preferred) != kind)
                    throw new ArgumentException($"The configured backend {selector} conflicts with preferred device {preferred}.");
                return preferred;
            }
            if (policy.Devices is not null)
            {
                return policy.Devices.FirstOrDefault(device => kind == "auto" || BackendFactory.Kind(device) == kind)
                    ?? throw new ArgumentException($"The allowed GPU list contains no {selector} device.");
            }
        }
        if (kind == "auto" && policy.Devices is null && policy.PrimaryDevice is null
            && policy.AllowsCpuCompute && policy.AllowsCpuFallback && policy.Mode != "gpu")
            return selector;
        string canonical = BackendFactory.CanonicalDeviceKey(selector);
        RequireAllowed(canonical, policy);
        if (kind == "auto" && canonical == "cpu" && !policy.AllowsCpuFallback)
            throw new ArgumentException("No GPU is available and CPU fallback is disabled.");
        if (policy.PrimaryDevice is string primary && primary != canonical)
            throw new ArgumentException($"The configured backend {selector} conflicts with preferred device {primary}.");
        return selector;
    }

    /// <summary>Ensures that all actual stage, component, and auxiliary devices satisfy the same policy.</summary>
    internal static int ValidatePlacement(MemoryPolicy memory, string primary, PlacementConfig placement)
    {
        IEnumerable<string> devices = new[] { primary, placement.TextEncoderDevice ?? primary, placement.VaeDevice ?? primary,
            placement.CfgParallelDevice ?? primary }.Concat(placement.ShardDevices).Concat(placement.ContextParallelDevices);
        string[] distinct = [.. devices.Select(BackendFactory.CanonicalDeviceKey).Distinct(StringComparer.OrdinalIgnoreCase)];
        foreach (string device in distinct) RequireAllowed(device, memory);
        string selected = BackendFactory.CanonicalDeviceKey(primary);
        if (selected == "cpu" && !memory.AllowsCpuFallback && BackendFactory.Kind(primary) == "auto")
            throw new ArgumentException("No GPU is available and CPU fallback is disabled.");
        if (memory.PrimaryDevice is string requested && requested != selected)
            throw new ArgumentException($"This engine runs on {primary}. Select {requested} when constructing the engine.");
        int gpus = distinct.Count(static device => device != "cpu");
        if ((!memory.AllowsMultiGpu || memory.Mode == "gpu") && gpus > 1)
            throw new ArgumentException("The configured multi-GPU placement conflicts with single-device execution.");
        return gpus;
    }

    /// <summary>Check a fixed engine's actual primary before opening a lazy logical device. A request may
    /// narrow the allowed devices, but unlike engine construction it cannot retarget an existing engine.</summary>
    internal static void ValidatePrimary(string selector, MemoryPolicy policy, IBackend? existing,
        Func<string, string> resolve, Func<int> rankVulkan)
    {
        bool restricted = policy.PrimaryDevice is not null || policy.Devices is not null;
        if (!restricted && policy.Mode != "gpu" && policy.AllowsCpuCompute && policy.AllowsCpuFallback) return;

        string key;
        if (existing is not null)
            key = existing.Device.ToString();
        else
        {
            string kind = resolve(selector);
            if (kind == "vulkan" && !BackendFactory.HasExplicitOrdinal(selector))
            {
                if (!restricted) return;
                // Reject a disallowed API before opening even a Vulkan instance. When the API is
                // permitted, match the physical device rank the backend will actually select.
                _ = Primary("vulkan", policy);
                key = $"vulkan:{rankVulkan()}";
            }
            else
                key = BackendFactory.IsDeviceKind(kind) ? $"{kind}:{BackendFactory.ParseOrdinal(selector)}" : kind;
        }
        ValidateSelected(key, policy);
        if (key == "cpu" && BackendFactory.Kind(selector) == "auto" && !policy.AllowsCpuFallback)
            throw new ArgumentException("No GPU is available and CPU fallback is disabled.");
    }

    /// <summary>Validate the actual primary device, including the result of Vulkan device ranking.
    /// Policies name ordinals. <see cref="IBackend.DeviceKey"/> can instead be a physical UUID for reservations.</summary>
    internal static void ValidateBackend(IBackend backend, MemoryPolicy policy) => ValidateSelected(backend.Device.ToString(), policy);

    private static void ValidateSelected(string selector, MemoryPolicy policy)
    {
        RequireAllowed(selector, policy);
        if (policy.PrimaryDevice is string primary && primary != selector)
            throw new ArgumentException($"This engine runs on {selector}. Select {primary} when constructing the engine.");
    }

    /// <summary>Reject an unpermitted canonical selector before the backend opens a context.</summary>
    internal static void RequireAllowed(string device, MemoryPolicy policy)
    {
        if (device == "cpu")
        {
            if (!policy.AllowsCpuCompute || policy.Mode == "gpu")
                throw new ArgumentException("CPU execution is disabled for this request.");
        }
        else if (policy.Devices is not null && !policy.Devices.Contains(device, StringComparer.OrdinalIgnoreCase))
            throw new ArgumentException($"The configured device {device} is outside the allowed GPU list.");
    }
}
