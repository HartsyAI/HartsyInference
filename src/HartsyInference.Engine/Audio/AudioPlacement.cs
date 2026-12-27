using HartsyInference.Core.Backends;
using HartsyInference.Engine.Planning.Memory;

namespace HartsyInference.Engine.Audio;

/// <summary>Validates the primary and all configured speech or music stages before opening a backend.</summary>
internal static class AudioPlacement
{
    internal static void Validate(InferenceEngine engine, MemoryPolicy memory, bool supportsLayerSharding)
    {
        AudioRuntime.ValidateConstraints(memory);
        if (memory.Prefetch == "on")
            throw new NotSupportedException("Audio runners do not implement explicit weight prefetch.");
        bool split = memory.Mode == "split" || memory.SplitMode == "layer";
        bool sharded = engine.Placement.ShardDevices.Count >= 2 && supportsLayerSharding;
        if (sharded && !memory.AllowsMultiGpu)
            throw new ArgumentException("The configured audio layer split conflicts with multi-GPU disabled.");
        if (sharded && (memory.Devices is not null || !memory.AllowsCpuCompute || !memory.AllowsCpuFallback || split))
            ValidateStages(engine, memory, split);
        if (split || memory.Mode == "gpu" || !memory.AllowsCpuOffload || memory.ConstrainsVram)
            ValidateDevice(memory, engine.PrimaryIsGpu, sharded);
    }

    internal static void ValidateDevice(MemoryPolicy memory, bool gpu, bool sharded)
    {
        AudioRuntime.ValidateDevicePolicy(memory, gpu, sharded);
        // Repository sizes are a switch heuristic. They do not describe dtype conversions,
        // independently loaded conditioners or which weights coexist on the device.
        if ((gpu || sharded) && memory.ConstrainsVram)
            throw new NotSupportedException("Audio runners cannot verify the requested VRAM limit or reserve for all stages.");
    }

    private static void ValidateStages(InferenceEngine engine, MemoryPolicy memory, bool split)
    {
        HashSet<string> devices = new(StringComparer.Ordinal);
        foreach (string selector in engine.Placement.ShardDevices)
        {
            string device = BackendFactory.CanonicalDeviceKey(selector);
            // With only a request policy a bare Vulkan secondary is ranked by the backend,
            // not pinned to ordinal zero. Do not open it to find out whether it was allowed.
            if (engine.MemoryPolicy is null && memory.Devices is not null && BackendFactory.Kind(device) == "vulkan"
                && !BackendFactory.HasExplicitOrdinal(selector))
                throw new ArgumentException("Select explicit Vulkan ordinals for audio stages when restricting GPUs.");
            MemoryDevices.RequireAllowed(device, memory);
            if (device != "cpu") devices.Add(device);
            else if (!memory.AllowsCpuFallback && BackendFactory.Kind(selector) == "auto")
                throw new ArgumentException("An audio stage resolved to CPU but CPU fallback is disabled.");
        }
        if (split && devices.Count < 2)
            throw new NotSupportedException("The requested audio split requires at least two distinct GPU stages.");
    }
}
