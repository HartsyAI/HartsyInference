using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Planning.Memory;

/// <summary>SeedVR2 can run on a separate device, but never splits a restore across devices.</summary>
internal static class RestoreMemoryAdmission
{
    /// <summary>Resolve explicit selectors before looking up a cached backend. A null device means the engine primary.</summary>
    internal static RestoreRequest Resolve(MemoryPolicy? server, RestoreRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        if (request.TargetWidth is <= 0 || request.TargetHeight is <= 0)
            throw new ArgumentException("Restore target dimensions must be positive.", nameof(request));

        MemoryPolicy limits = MemoryPolicy.Resolve(server, request.Memory);
        if (limits.Mode is "split" or "offload" || limits.SplitMode is not null || limits.SplitRatios is not null)
            throw new NotSupportedException("SeedVR2 restoration uses one device. Split and expert offload are unavailable.");
        if (limits.RamLimitBytes.HasValue || limits.RamReserveBytes > 0 || limits.PinnedRamLimitBytes.HasValue || limits.ConstrainsVram)
            throw new NotSupportedException("SeedVR2 cannot verify a RAM or VRAM limit or reserve for the complete restore.");
        if (!limits.AllowsStorage)
            throw new NotSupportedException("SeedVR2 cannot guarantee restoration without rereading mapped weights.");
        if (limits.Retention is not null || limits.Prefetch is not null)
            throw new NotSupportedException("SeedVR2 does not support explicit retention or prefetch settings.");

        string? selector = string.IsNullOrWhiteSpace(request.Device) ? limits.PrimaryDevice : request.Device.Trim();
        string? key = null;
        if (selector is not null)
        {
            if (!BackendFactory.IsValidSelector(selector))
                throw new ArgumentException($"Invalid restore device '{selector}'. Select one CPU, CUDA or Vulkan device.");
            // Explicit bare selectors on RestoreRequest historically name ordinal zero. An unpinned Auto
            // may use the policy's primary or first permitted device instead of opening a disallowed GPU.
            string target = BackendFactory.Kind(selector) == "auto" ? MemoryDevices.Primary(selector, limits) : selector;
            key = BackendFactory.CanonicalDeviceKey(target);
            MemoryDevices.RequireAllowed(key, limits);
            if (key == "cpu" && BackendFactory.Kind(selector) == "auto" && !limits.AllowsCpuFallback)
                throw new ArgumentException("Auto resolved to CPU but CPU fallback is disabled.");
            if (limits.PrimaryDevice is string primary && primary != key)
                throw new ArgumentException($"The requested restore device {key} conflicts with the required primary {primary}.");
        }
        return request with
        {
            Device = key,
            Memory = limits,
            Vram = RecipeMemoryAdmission.Overrides(server, request.Memory, request.Vram),
        };
    }
}
