using System.ComponentModel;
using HartsyInference.Engine.Planning.Memory;
using Spectre.Console.Cli;

namespace HartsyInference.Cli.Infra;

/// <summary>Device constraints for commands that support a profiled GPU budget.</summary>
public abstract class DeviceMemoryCliSettings : CommandSettings
{
    /// <summary>Allowed GPU selectors separated by commas, e.g. cuda:0,cuda:2.</summary>
    [CommandOption("--devices")]
    [Description("Allowed GPU selectors separated by commas, e.g. cuda:0,cuda:2.")]
    public string? Devices { get; init; }

    /// <summary>Preferred device within the allowed set.</summary>
    [CommandOption("--primary-device")]
    [Description("Preferred device within the allowed set.")]
    public string? PrimaryDevice { get; init; }

    /// <summary>Maximum planned GPU memory, e.g. 10GiB.</summary>
    [CommandOption("--vram-limit")]
    [Description("Maximum planned GPU memory, e.g. 10GiB.")]
    public string? VramLimit { get; init; }

    /// <summary>Leave this much GPU memory free, e.g. 2GiB.</summary>
    [CommandOption("--vram-reserve")]
    [Description("Leave this much GPU memory free, e.g. 2GiB.")]
    public string? VramReserve { get; init; }

    /// <summary>An automatic selection leaves the set of allowed devices to the engine.</summary>
    internal static string[]? DeviceList(string? devices) =>
        devices is null || devices.Trim().Equals("auto", StringComparison.OrdinalIgnoreCase)
            ? null : devices.Split(',', StringSplitOptions.TrimEntries);

    internal MemoryPolicy DevicePolicy() => new()
    {
        Devices = DeviceList(Devices),
        PrimaryDevice = PrimaryDevice,
        VramLimit = VramLimit,
        VramReserve = VramReserve,
    };
}
