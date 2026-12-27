using System.ComponentModel;
using System.Globalization;
using HartsyInference.Engine.Planning.Memory;
using Spectre.Console.Cli;

namespace HartsyInference.Cli.Infra;

/// <summary>Shared text and memory preview controls.</summary>
public abstract class MemoryCliSettings : CommandSettings
{
    /// <summary>Allowed GPU selectors separated by commas, e.g. cuda:0,cuda:2.</summary>
    [CommandOption("--devices")]
    [Description("Allowed GPU selectors separated by commas, e.g. cuda:0,cuda:2.")]
    public string? Devices { get; init; }

    /// <summary>Preferred device within the allowed set.</summary>
    [CommandOption("--primary-device")]
    [Description("Preferred device within the allowed set.")]
    public string? PrimaryDevice { get; init; }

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

    /// <summary>Maximum planned GPU memory, e.g. 10GiB.</summary>
    [CommandOption("--vram-limit")]
    [Description("Maximum planned GPU memory, e.g. 10GiB.")]
    public string? VramLimit { get; init; }

    /// <summary>Maximum planned host memory, e.g. 24GiB.</summary>
    [CommandOption("--ram-limit")]
    [Description("Maximum planned host memory, e.g. 24GiB.")]
    public string? RamLimit { get; init; }

    /// <summary>Leave this much GPU memory free, e.g. 2GiB.</summary>
    [CommandOption("--vram-reserve")]
    [Description("Leave this much GPU memory free, e.g. 2GiB.")]
    public string? VramReserve { get; init; }

    /// <summary>Leave this much host memory free, e.g. 4GiB.</summary>
    [CommandOption("--ram-reserve")]
    [Description("Leave this much host memory free, e.g. 4GiB.")]
    public string? RamReserve { get; init; }

    /// <summary>Preserve the unset policy so runs without these options inherit the engine defaults.</summary>
    internal MemoryPolicy? Policy()
    {
        MemoryPolicy policy = new()
        {
            Devices = MemoryCliSettings.DeviceList(Devices),
            PrimaryDevice = PrimaryDevice,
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
            VramLimit = VramLimit,
            RamLimit = RamLimit,
            VramReserve = VramReserve,
            RamReserve = RamReserve,
        };
        return policy == new MemoryPolicy() ? null : policy;
    }

    /// <summary>An automatic selection leaves the set of allowed devices to the engine.</summary>
    internal static string[]? DeviceList(string? devices) =>
        devices is null || devices.Trim().Equals("auto", StringComparison.OrdinalIgnoreCase)
            ? null : devices.Split(',', StringSplitOptions.TrimEntries);

    private static float ParseRatio(string value) =>
        float.TryParse(value, NumberStyles.Float, CultureInfo.InvariantCulture, out float ratio) && float.IsFinite(ratio) && ratio > 0
            ? ratio : throw new ArgumentException("--split-ratios requires comma-separated positive numbers.");
}
