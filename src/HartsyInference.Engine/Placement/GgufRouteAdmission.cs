using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.LLM.Models.MossVl;
using HartsyInference.LLM.Ssm;

namespace HartsyInference.Engine.Placement;

/// <summary>Identify GGUF executors without a full memory forecast. The loader retains its legacy checks
/// on an unrestricted request. A preview reports the missing profile instead of pricing a different executor.</summary>
internal static class GgufRouteAdmission
{
    /// <summary>Returns the reason for an unknown forecast, or null to use the planner. A hard constraint
    /// the executor cannot honor is a refusal in both preview and load, including a warm slot.</summary>
    internal static string? Validate(string path, string architecture, string device, IReadOnlyList<string> stages,
        int tensorParallelDegree, TextRequest request, TextDeviceSlot? warm = null)
    {
        if (warm?.LoadedPath != path) warm = null;
        MemoryPolicy policy = request.Memory ?? new MemoryPolicy();
        TextPlacementMode mode = TextPlacementModes.Parse(policy.Mode ?? request.Placement ?? EngineKnobs.TextPlacement.Value);
        bool moss = architecture == MossVlConfig.ModelType;
        if (!moss) TextService.RequireNoVideo(request);
        bool image = TextService.LastImage(request) is not null;
        bool hybrid = HybridMemoryProfile.Handles(architecture);
        bool cpu = device == "cpu";
        bool multi = stages.Count >= 2;
        if (multi && !policy.AllowsMultiGpu)
            throw new ArgumentException("The requested placement uses multiple devices while multi-GPU is disabled.");
        foreach (string stage in stages)
            MemoryDevices.RequireAllowed(BackendFactory.CanonicalDeviceKey(stage), policy);
        if (multi && policy.PrimaryDevice is string primary && BackendFactory.CanonicalDeviceKey(stages[0]) != primary)
            throw new ArgumentException($"The first GGUF stage must run on {primary}.");
        if (warm is not null && warm.PlannedPlacement is null)
            ValidateLegacySlot(warm, policy);

        if (cpu)
        {
            if (image && CpuTransformerProfile.Handles(architecture)
                && (warm is null ? TextService.FindMmproj(path) : warm.VisionPath) is null)
                throw new NotSupportedException($"This {architecture} GGUF has no image projector. Use a vision checkpoint with its matching mmproj sidecar.");
            bool profiled = warm is null ? hybrid || CpuTransformerAdmission.Supports(architecture, path, request)
                : warm.PlannedPlacement?.Hybrid is not null || (!image && warm.PlannedPlacement?.CpuTransformer is not null);
            CpuTransformerAdmission.Validate(policy, mode, profiled);
            if (profiled) return null;
            if (!policy.AllowsStorage)
                throw new NotSupportedException($"The {architecture} CPU loader cannot verify that all mapped weights remain in RAM.");
            return $"No CPU memory forecast for this {architecture} GGUF layout or its sidecar.";
        }

        bool singleOnly = TextService.SingleDeviceOnly(architecture);
        bool tp = tensorParallelDegree > 1 && !device.Contains('+') && stages.Count == tensorParallelDegree
            && !singleOnly && !moss && !SsmLanguageModel.IsSsmArchitecture(architecture);
        if (tp && image)
            throw new NotSupportedException("Tensor-parallel GGUF generation is text-only. The image projector is not loaded.");
        bool cuda = multi ? stages.All(static key => BackendFactory.Kind(key) == "cuda") : BackendFactory.Kind(device) == "cuda";
        bool planned = warm is not null ? warm.PlannedPlacement is not null
            : hybrid ? !multi && tensorParallelDegree <= 1
            : cuda && !singleOnly && !moss && tensorParallelDegree <= 1;
        bool eagerTower = !hybrid && !moss && !tp && architecture != SsmLanguageModel.Qwen4GgufArchitecture
            && (warm is null ? TextService.FindMmproj(path) : warm.VisionPath) is not null;
        bool media = eagerTower || image && !hybrid;
        if (planned && !media) return null;

        string route = tp ? "tensor parallelism" : media ? "the vision tower" : $"{device} execution";
        string reason = $"No complete memory forecast for {architecture} GGUF with {route}.";
        if (policy.VramLimitBytes.HasValue || policy.VramReserveBytes > 0 || policy.RamLimitBytes.HasValue
            || policy.RamReserveBytes > 0 || policy.PinnedRamLimitBytes.HasValue)
            throw new NotSupportedException($"{reason} The requested memory limit or reserve cannot be verified.");
        // An unprofiled projector does not disable the backbone's existing placement and expert-cache checks.
        if (planned) return reason;
        if (policy.ExpertCacheRamBytes.HasValue || policy.ExpertCacheVramBytes.HasValue)
            throw new NotSupportedException($"{reason} The requested expert cache limits cannot be verified.");
        if (!policy.AllowsStorage)
            throw new NotSupportedException($"{reason} Storage offload is disabled and mapped weight residency cannot be verified.");
        if (mode == TextPlacementMode.Offload || policy.SplitRatios is not null || policy.SplitMode is "layer" or "expert" or "component"
            || (policy.SplitMode == "tensor" && !tp) || (mode == TextPlacementMode.Split && !tp)
            || (mode == TextPlacementMode.Gpu && multi))
            throw new NotSupportedException($"{reason} This executor cannot honor the requested placement.");
        return reason;
    }

    private static void ValidateLegacySlot(TextDeviceSlot slot, MemoryPolicy policy)
    {
        if (slot.Placement?.Stages[0].Backend is { } first) MemoryDevices.ValidateBackend(first, policy);
        else if (slot.Backend is { } primary) MemoryDevices.ValidateBackend(primary, policy);
        if (slot.Backend is { } last) MemoryDevices.RequireAllowed(last.Device.ToString(), policy);
        if (slot.ExtraStageBackends is not { Count: > 0 } extra) return;
        if (!policy.AllowsMultiGpu || policy.Mode == "gpu")
            throw new ArgumentException("The loaded GGUF uses multiple devices. Unload it before requesting one GPU.");
        foreach (IBackend backend in extra) MemoryDevices.RequireAllowed(backend.Device.ToString(), policy);
    }
}
