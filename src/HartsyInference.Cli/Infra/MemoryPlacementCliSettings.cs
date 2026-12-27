using System.ComponentModel;
using HartsyInference.Engine.Planning.Memory;
using Spectre.Console.Cli;

namespace HartsyInference.Cli.Infra;

/// <summary>Memory budgets for image and video generation with multi-device placement.</summary>
public abstract class MemoryPlacementCliSettings : PlacementCliSettings
{
    /// <summary>Allowed GPU selectors separated by commas, e.g. cuda:0,cuda:2.</summary>
    [CommandOption("--devices")]
    [Description("Allowed GPU selectors separated by commas, e.g. cuda:0,cuda:2.")]
    public string? Devices { get; init; }

    /// <summary>Allow multiple GPUs (auto, on or off).</summary>
    [CommandOption("--multi-gpu")]
    [Description("Allow multiple GPUs (auto, on or off).")]
    public string? MultiGpu { get; init; }

    /// <summary>Allow model weights in system memory (auto, on or off).</summary>
    [CommandOption("--cpu-offload")]
    [Description("Allow model weights in system memory (auto, on or off).")]
    public string? CpuOffload { get; init; }

    /// <summary>Allow a plan that depends on rereading data from storage.</summary>
    [CommandOption("--storage-offload")]
    [Description("Allow supported file-backed weight streaming (auto, on or off).")]
    public string? StorageOffload { get; init; }

    /// <summary>Disable lookahead when streaming blocks.</summary>
    [CommandOption("--prefetch")]
    [Description("Block streaming prefetch (auto or off).")]
    public string? Prefetch { get; init; }

    /// <summary>Retention after generation.</summary>
    [CommandOption("--retention")]
    [Description("Model retention after generation (auto, keep or unload).")]
    public string? Retention { get; init; }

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
            MultiGpu = MultiGpu,
            CpuOffload = CpuOffload,
            StorageOffload = StorageOffload,
            Prefetch = Prefetch,
            Retention = Retention,
            VramLimit = VramLimit,
            RamLimit = RamLimit,
            VramReserve = VramReserve,
            RamReserve = RamReserve,
        };
        return policy == new MemoryPolicy() ? null : policy;
    }
}
