using HartsyInference.Core.Backends;
using HartsyInference.Core.Memory.Vram;

namespace HartsyInference.Engine.Planning.Memory;

/// <summary>Device contract for vision and embedding models that execute on the engine's primary backend.
/// They do not use a diffusion recipe's secondary devices, streaming plan or memory estimates.</summary>
internal static class PrimaryModelAdmission
{
    internal static string MissingProfile(Modality modality) =>
        $"No memory profile is available for this {modality} model. RAM and VRAM limits and reserves cannot be verified.";

    /// <summary>Check a request before opening a checkpoint or reusing its weights. A streaming transport can
    /// validate known restrictions outside its queue, then check the live backend when the producer starts.</summary>
    internal static void Validate(InferenceEngine engine, Modality modality, MemoryPolicy? request,
        bool preview = false, bool deferBackend = false, VramOverrides? vram = null, bool profiledCpu = false)
    {
        if (vram is { IsEmpty: false })
            throw new NotSupportedException($"Standalone {modality} does not use diffusion VRAM overrides. Use memory limits or reserves on a supported route.");
        if (request is null && engine.MemoryPolicy is null) return;

        MemoryPolicy policy = MemoryPolicy.Resolve(engine.MemoryPolicy, request);
        if (policy.Mode is "split" or "offload" || policy.SplitMode is not null || policy.SplitRatios is not null)
            throw new NotSupportedException($"{modality} runs on the primary device only. Split and expert offload are unavailable.");
        if (policy.Retention == "unload" && !profiledCpu)
            throw new NotSupportedException($"{modality} does not support per-request unload. Release the engine's loaded models when idle.");

        // Bare CUDA is device zero. Bare Vulkan ranks devices, so only its kind is known before opening it.
        string selector = engine.BackendSelector;
        string kind = BackendFactory.Kind(selector);
        if (BackendFactory.HasExplicitOrdinal(selector) || kind is "cpu" or "cuda")
            MemoryDevices.ValidatePlacement(policy, selector, PlacementConfig.Single);
        else if (kind == "vulkan")
            _ = MemoryDevices.Primary(selector, policy);
        bool hostBound = policy.RamLimitBytes is not null || policy.RamReserveBytes > 0 || policy.PinnedRamLimitBytes is not null;
        bool gpuBound = policy.VramLimitBytes is not null || policy.VramReserveBytes > 0;
        if (!preview && !profiledCpu && (hostBound || gpuBound && (kind is "cuda" or "vulkan")))
            throw new NotSupportedException(MissingProfile(modality));
        if (deferBackend) return;

        IBackend backend = engine.Backend;
        MemoryDevices.ValidateBackend(backend, policy);
        if (backend.Device.IsCpu && !policy.AllowsCpuFallback && kind == "auto")
            throw new ArgumentException("No GPU is available and CPU fallback is disabled.");
        if (!preview && gpuBound && backend.Device.IsGpu)
            throw new NotSupportedException(MissingProfile(modality));
    }
}
