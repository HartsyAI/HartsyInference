using System.ComponentModel;
using System.Globalization;
using HartsyInference.Engine.Planning.Memory;
using Spectre.Console.Cli;

namespace HartsyInference.Cli.Infra;

/// <summary>Shared text and memory preview controls.</summary>
public abstract class MemoryCliSettings : DeviceMemoryCliSettings
{
    /// <summary>Control speculative expert admission or streaming block lookahead.</summary>
    [CommandOption("--prefetch")]
    [Description("Text expert cache prefetch (auto, on or off). Image and video streaming support auto or off.")]
    public string? Prefetch { get; init; }

    /// <summary>Whether a text backend retains widened CUDA projections between calls.</summary>
    [CommandOption("--cache-weight-casts")]
    [Description("Retain converted CUDA text weights between calls (auto, on or off).")]
    public string? CacheWeightCasts { get; init; }

    /// <summary>Use the same conversion preference for the CLI prompt and the forecast.</summary>
    internal void PutCastPreference(ParamState parameters)
    {
        switch (CacheWeightCasts?.Trim().ToLowerInvariant())
        {
            case null or "auto": return;
            case "on": parameters.Put("cache-weight-casts", "true"); break;
            case "off": parameters.Put("cache-weight-casts", "false"); break;
            default: throw new ArgumentException("--cache-weight-casts accepts auto, on or off.");
        }
    }

    /// <summary>Allow multiple GPUs (auto, on or off).</summary>
    [CommandOption("--multi-gpu")]
    [Description("Allow multiple GPUs (auto, on or off).")]
    public string? MultiGpu { get; init; }

    /// <summary>How to split a model across GPUs (auto or layer).</summary>
    [CommandOption("--split-mode")]
    [Description("How to split a model across GPUs (auto or layer).")]
    public string? SplitMode { get; init; }

    /// <summary>Relative weights in device order, e.g. 70,30.</summary>
    [CommandOption("--split-ratios")]
    [Description("Relative weights in device order, e.g. 70,30.")]
    public string? SplitRatios { get; init; }

    /// <summary>Allow model weights in system memory (auto, on or off).</summary>
    [CommandOption("--cpu-offload")]
    [Description("Allow model weights in system memory (auto, on or off).")]
    public string? CpuOffload { get; init; }

    /// <summary>Allow supported offloaded operations on CPU (auto, on or off).</summary>
    [CommandOption("--cpu-compute")]
    [Description("Allow supported offloaded operations on CPU (auto, on or off).")]
    public string? CpuCompute { get; init; }

    /// <summary>Allow a CPU-only plan (auto, on or off).</summary>
    [CommandOption("--cpu-fallback")]
    [Description("Allow a CPU-only plan (auto, on or off).")]
    public string? CpuFallback { get; init; }

    /// <summary>Allow supported file-backed weight streaming (auto, on or off).</summary>
    [CommandOption("--storage-offload")]
    [Description("Allow supported file-backed weight streaming (auto, on or off).")]
    public string? StorageOffload { get; init; }

    /// <summary>Retention after generation.</summary>
    [CommandOption("--retention")]
    [Description("Model retention after generation (auto, keep or unload).")]
    public string? Retention { get; init; }

    /// <summary>VRAM budget for routed experts, e.g. 6GiB.</summary>
    [CommandOption("--expert-cache-vram")]
    [Description("VRAM budget for routed experts, e.g. 6GiB.")]
    public string? ExpertCacheVram { get; init; }

    /// <summary>RAM budget for copies of routed experts, e.g. 2GiB.</summary>
    [CommandOption("--expert-cache-ram")]
    [Description("RAM budget for copies of routed experts, e.g. 2GiB.")]
    public string? ExpertCacheRam { get; init; }

    /// <summary>Maximum planned host memory, e.g. 24GiB.</summary>
    [CommandOption("--ram-limit")]
    [Description("Maximum planned host memory, e.g. 24GiB.")]
    public string? RamLimit { get; init; }

    /// <summary>Leave this much host memory free, e.g. 4GiB.</summary>
    [CommandOption("--ram-reserve")]
    [Description("Leave this much host memory free, e.g. 4GiB.")]
    public string? RamReserve { get; init; }

    /// <summary>Explicit host budget for supported CPU text loaders, independent of device selection.</summary>
    [CommandOption("--text-streaming-budget <SIZE>")]
    [Description("Opt in to CPU layer streaming for local Hy4 Flash, Ling-3.3-flash or GLM-5.4 text. " +
        "Positive host budget including headroom (e.g. 16GiB). Layers are read from storage per token. --ram-limit still applies.")]
    public string? TextStreamingBudget { get; init; }

    /// <summary>Configure the same loader opt-in for execution and preview. Leave omitted settings to the engine.</summary>
    internal EngineOptions? MemoryOptions()
    {
        MemoryPolicy? memory = Policy();
        return memory is null && TextStreamingBudget is null ? null : EngineOptions.ForMemory(memory, TextStreamingBudget);
    }

    /// <summary>Preserve the unset policy so runs without these options inherit the engine defaults.</summary>
    internal MemoryPolicy? Policy()
    {
        MemoryPolicy policy = DevicePolicy() with
        {
            MultiGpu = MultiGpu,
            SplitMode = SplitMode,
            SplitRatios = SplitRatios?.Split(',').Select(ParseRatio).ToArray(),
            CpuOffload = CpuOffload,
            CpuCompute = CpuCompute,
            CpuFallback = CpuFallback,
            Retention = Retention,
            StorageOffload = StorageOffload,
            ExpertCacheVram = ExpertCacheVram,
            ExpertCacheRam = ExpertCacheRam,
            Prefetch = Prefetch,
            RamLimit = RamLimit,
            RamReserve = RamReserve,
        };
        return policy == new MemoryPolicy() ? null : policy;
    }

    private static float ParseRatio(string value) =>
        float.TryParse(value, NumberStyles.Float, CultureInfo.InvariantCulture, out float ratio) && float.IsFinite(ratio) && ratio > 0
            ? ratio : throw new ArgumentException("--split-ratios requires comma-separated positive numbers.");
}
