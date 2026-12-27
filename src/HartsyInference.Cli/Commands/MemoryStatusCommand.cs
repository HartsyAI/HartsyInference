using System.Text.Json;
using static HartsyInference.Cli.Commands.MemoryPlanCommand;
using HartsyInference.Cuda;
using HartsyInference.Engine.Planning.Memory;
using Spectre.Console.Cli;

namespace HartsyInference.Cli.Commands;

/// <summary>Report currently available memory, with missing readings left unknown.</summary>
public sealed class MemoryStatusCommand : Command<MemoryStatusCommand.Settings>
{
    /// <summary>Output options for hartsy memory status.</summary>
    public sealed class Settings : CommandSettings
    {
        [CommandOption("--json")]
        public bool Json { get; init; }
    }

    /// <inheritdoc/>
    public override int Execute(CommandContext context, Settings settings)
    {
        MemoryDeviceInventory devices = MemoryDeviceInventory.Read();
        if (settings.Json)
        {
            Console.WriteLine(JsonSerializer.Serialize(devices, MemoryJsonContext.Default.MemoryDeviceInventory));
            return 0;
        }
        Console.WriteLine($"RAM: {Size(devices.HostAvailableBytes)} free of {Size(devices.HostTotalBytes)}");
        Console.WriteLine($"Host commit available: {Size(devices.HostAvailableCommitBytes)}");
        foreach (GpuTopologyInfo gpu in devices.CudaDevices)
            Console.WriteLine($"cuda:{gpu.Ordinal} {gpu.Name}: {Size(gpu.FreeMemoryBytes)} free of {Size(gpu.TotalMemoryBytes)}");
        if (devices.CudaDevices.Count == 0) Console.WriteLine("No CUDA devices reported.");
        return 0;
    }
}
