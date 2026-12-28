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
    /// <summary>Run policy and executor checks before consulting live CUDA capabilities. Explicit ranks
    /// are checked together before constructing any backend, including on unprofiled and TP routes.</summary>
    internal static string? ValidateCurrent(string path, string architecture, string device, IReadOnlyList<string> stages,
        int tensorParallelDegree, TextRequest request, TextDeviceSlot? warm = null, Func<int, string?>? cudaRefusal = null)
    {
        string? unsupported = Validate(path, architecture, device, stages, tensorParallelDegree, request, warm);
        bool split = stages.Count >= 2 && !TextService.SingleDeviceOnly(architecture);
        if (split)
        {
            foreach (string stage in stages) TextPlacementProbe.RequireCudaKernels(stage, cudaRefusal);
        }
        else if (BackendFactory.Kind(device) == "cuda")
        {
            // A best-effort single-device loader uses the requested device and ignores other configured stages.
            if (request.Memory is { } policy) MemoryDevices.RequireAllowed(BackendFactory.CanonicalDeviceKey(device), policy);
            TextPlacementProbe.RequireCudaKernels(device, cudaRefusal);
        }
        return unsupported;
    }

    /// <summary>Returns the reason for an unknown forecast, or null to use the planner. A hard constraint
    /// the executor cannot honor is a refusal in both preview and load, including a warm slot.</summary>
    internal static string? Validate(string path, string architecture, string device, IReadOnlyList<string> stages,
        int tensorParallelDegree, TextRequest request, TextDeviceSlot? warm = null)
    {
        if (!TextDeviceSlot.SameModelPath(warm?.LoadedPath, path)) warm = null;
        MemoryPolicy policy = request.Memory ?? new MemoryPolicy();
        TextPlacementMode mode = TextPlacementModes.Parse(policy.Mode ?? request.Placement ?? EngineKnobs.TextPlacement.Value);
        bool moss = architecture == MossVlConfig.ModelType;
        if (!moss) TextService.RequireNoVideo(request);
        bool image = request.Messages.Any(static message => message.Images is { Count: > 0 });
        bool cpu = device == "cpu";
        bool hybrid = HybridMemoryProfile.Handles(architecture, cpu);
        bool multi = stages.Count >= 2;
        bool composite = device.Contains('+');
        // ResolveShardDevices removes empty entries. Reject a missing rank before a malformed
        // composite can become a one-device selector or a shorter split.
        if (composite && (!multi || device.Split('+').Length != stages.Count))
            throw new ArgumentException("A GGUF composite needs a CUDA device on each side of every '+'.");
        if (multi && (cpu || stages.Any(static key => !BackendFactory.IsValidSelector(key) || BackendFactory.Kind(key) != "cuda")))
            throw new ArgumentException("A GGUF split requires CUDA devices. Select CPU without a split for CPU execution.");
        if (multi && !policy.AllowsMultiGpu)
            throw new ArgumentException("The requested placement uses multiple devices while multi-GPU is disabled.");
        if (multi && stages.Select(BackendFactory.CanonicalDeviceKey).Distinct().Count() != stages.Count)
            throw new ArgumentException("A GGUF split needs distinct devices.");
        foreach (string stage in stages)
            MemoryDevices.RequireAllowed(BackendFactory.CanonicalDeviceKey(stage), policy);
        if (multi && policy.PrimaryDevice is string primary && BackendFactory.CanonicalDeviceKey(stages[0]) != primary)
            throw new ArgumentException($"The first GGUF stage must run on {primary}.");
        // Engine-wide layer placement may be best-effort for a one-device loader. A composite
        // explicitly requests every stage, and configured TP ranks must never turn into layers.
        bool singleOnly = TextService.SingleDeviceOnly(architecture);
        bool tp = multi && tensorParallelDegree > 1;
        if (tp && (composite || stages.Count != tensorParallelDegree))
            throw new NotSupportedException($"Tensor parallelism requires {tensorParallelDegree} configured ranks. Omit the composite selector or disable tensor parallelism for a layer split.");
        if (tp && (singleOnly || SsmLanguageModel.IsSsmArchitecture(architecture)))
            throw new NotSupportedException($"The {architecture} GGUF loader does not support tensor parallelism. Set TensorParallelDegree to 1.");
        if (multi && singleOnly && (composite || hybrid || policy.AllowFallback == false))
            throw new NotSupportedException($"The {architecture} GGUF loader has no layer split. Select a single device.");
        if (warm is not null)
            ValidateWarmDevices(warm, policy);

        if (cpu)
        {
            if (policy.Prefetch == "on") throw new NotSupportedException(ExpertOffloadSetup.PrefetchRequirement);
            if (image && architecture == "muse-glimmer")
                throw new NotSupportedException("CPU admission for Muse Glimmer currently covers text. No CPU memory forecast for the vision tower and image prompt.");
            if (image && CpuTransformerProfile.Handles(architecture)
                && (warm is null ? TextService.FindMmproj(path) : warm.VisionPath) is null)
                throw new NotSupportedException($"This {architecture} GGUF has no image projector. Use a vision checkpoint with its matching mmproj sidecar.");
            bool profiled = warm is null ? hybrid || CpuTransformerAdmission.Supports(architecture, path, request)
                : warm.PlannedPlacement?.Hybrid is not null || (!image && warm.PlannedPlacement?.CpuTransformer is not null);
            // Cold MOSS-VL checks the mandatory decoder copies before refusing an unverified
            // hard budget. A warm decoder must never be charged for those allocations again.
            CpuTransformerAdmission.Validate(policy, mode, profiled || (moss && warm is null));
            if (profiled) return null;
            if (!policy.AllowsStorage)
                throw new NotSupportedException($"The {architecture} CPU loader cannot verify that all mapped weights remain in RAM.");
            return $"No CPU memory forecast for this {architecture} GGUF layout or its sidecar.";
        }

        if (tp && image)
            throw new NotSupportedException("Tensor-parallel GGUF generation is text-only. The image projector is not loaded.");
        bool cuda = multi || BackendFactory.Kind(device) == "cuda";
        bool planned = warm is not null ? warm.PlannedPlacement is not null
            : hybrid ? !multi && tensorParallelDegree <= 1
            : cuda && !singleOnly && tensorParallelDegree <= 1;
        if (policy.Prefetch == "on" && (!planned || !cuda))
            throw new NotSupportedException(ExpertOffloadSetup.PrefetchRequirement);
        bool eagerTower = planned && !hybrid && architecture != SsmLanguageModel.Qwen4GgufArchitecture
            && (warm is null ? TextService.FindMmproj(path) : warm.VisionPath) is not null;
        // ReserveTextRun releases a previous Qwen4 image upload for capped text. The host encoder remains.
        bool releasesTower = architecture == SsmLanguageModel.Qwen4GgufArchitecture && !image
            && policy.ConstrainsVram && policy.RamLimitBytes is null && policy.RamReserveBytes is not > 0
            && policy.PinnedRamLimitBytes is null && policy.AllowsStorage;
        bool media = eagerTower || (image && !hybrid) || (warm?.Qwen4Tower?.Loaded == true && !releasesTower);
        if (planned && !media) return null;

        string route = tp ? "tensor parallelism" : media ? "the vision tower" : $"{device} execution";
        string reason = $"No complete memory forecast for {architecture} GGUF with {route}.";
        if (policy.ConstrainsVram || policy.RamLimitBytes.HasValue
            || policy.RamReserveBytes > 0 || policy.PinnedRamLimitBytes.HasValue)
            throw new NotSupportedException($"{reason} The requested memory limit or reserve cannot be verified.");
        // An unprofiled projector does not disable the backbone's existing placement and expert-cache checks.
        if (planned) return reason;
        if (policy.ExpertCacheRamBytes.HasValue || policy.ExpertCacheVramBytes.HasValue)
            throw new NotSupportedException($"{reason} The requested expert cache limits cannot be verified.");
        if (!policy.AllowsStorage)
            throw new NotSupportedException($"{reason} Storage offload is disabled and mapped weight residency cannot be verified.");
        if (!policy.AllowsCpuOffload || mode == TextPlacementMode.Gpu)
            throw new NotSupportedException($"{reason} Full GPU residency cannot be verified.");
        if (mode == TextPlacementMode.Offload || policy.SplitRatios is not null || policy.SplitMode is "layer" or "expert" or "component"
            || (policy.SplitMode == "tensor" && !tp) || (mode == TextPlacementMode.Split && (!tp || policy.SplitMode != "tensor")))
            throw new NotSupportedException($"{reason} This executor cannot honor the requested placement.");
        return reason;
    }

    private static void ValidateWarmDevices(TextDeviceSlot slot, MemoryPolicy policy)
    {
        // Layer splits keep the final stage in Backend. Tensor parallelism keeps rank zero there.
        if (slot.Placement?.Stages[0].Backend is { } first)
        {
            MemoryDevices.ValidateBackend(first, policy);
            if (slot.Backend is { } last) MemoryDevices.RequireAllowed(last.Device.ToString(), policy);
        }
        else if (slot.Backend is { } primary) MemoryDevices.ValidateBackend(primary, policy);
        if (slot.ExtraStageBackends is not { Count: > 0 } extra) return;
        if (!policy.AllowsMultiGpu || policy.Mode == "gpu")
            throw new ArgumentException("The loaded GGUF uses multiple devices. Unload it before requesting one GPU.");
        foreach (IBackend backend in extra) MemoryDevices.RequireAllowed(backend.Device.ToString(), policy);
    }
}
