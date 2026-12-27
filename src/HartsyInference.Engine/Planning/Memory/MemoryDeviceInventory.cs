using HartsyInference.Core.Backends;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Cuda;
using HartsyInference.Engine.Placement;

namespace HartsyInference.Engine.Planning.Memory;

/// <summary>A point-in-time host and CUDA inventory. Missing host readings remain null.</summary>
public sealed record MemoryDeviceInventory(long? HostTotalBytes, long? HostAvailableBytes, long? HostAvailableCommitBytes,
    IReadOnlyList<GpuTopologyInfo> CudaDevices)
{
    /// <summary>Use the tighter reading before adding reusable device-pool pages. A known zero is exhaustion.</summary>
    internal static long ConstrainFree(IBackend backend, long free) =>
        backend is CudaBackend cuda ? Math.Min(free, cuda.Context.PhysicalFreeBytes() ?? long.MaxValue) : free;

    /// <summary>The ordinal used by the engine for component placement when no separate GPU id is supplied.</summary>
    public static int PrimaryOrdinal(string backend, MemoryPolicy? policy) =>
        BackendFactory.ParseOrdinal(MemoryDevices.Primary(backend, policy is null ? null : MemoryPolicy.Resolve(policy, null)));

    /// <summary>Constrain the existing parallelism suggestion to devices this engine may use.</summary>
    public static ParallelPlan SuggestParallel(Modality modality, long modelBytes, MemoryPolicy? policy = null)
    {
        MemoryPolicy memory = MemoryPolicy.Resolve(policy, null);
        bool single = !memory.AllowsMultiGpu || memory.Mode == "gpu" || memory.Devices is { Count: 1 }
            || memory.VramLimit is not null || memory.VramReserve is not null;
        // Multi-device recipes cannot yet enforce per-device caps. Avoid even opening secondary contexts in that case.
        IReadOnlyList<GpuTopologyInfo> gpus = single ? [] : Read(memory).CudaDevices;
        HashSet<int> ordinals = [.. gpus.Select(static gpu => gpu.Ordinal)];
        return ParallelPlanner.Suggest(new ParallelPlanRequest
        {
            Modality = modality,
            ModelBytes = modelBytes,
            Gpus = gpus,
            Links = gpus.Count < 2 ? [] : CudaTopology.ProbeLinks()
                .Where(link => ordinals.Contains(link.From) && ordinals.Contains(link.To)).ToArray(),
        });
    }

    /// <summary>Query only the devices permitted by the host. No weights are loaded.</summary>
    public static MemoryDeviceInventory Read(MemoryPolicy? policy = null)
    {
        IReadOnlyList<string>? allowed = MemoryPolicy.Resolve(policy, null).Devices;
        IReadOnlyList<GpuTopologyInfo> devices;
        if (allowed is null)
        {
            devices = CudaTopology.Probe();
        }
        else
        {
            List<GpuTopologyInfo> selected = [];
            foreach (string device in allowed)
            {
                if (device.StartsWith("cuda:", StringComparison.Ordinal)
                    && CudaTopology.ProbeDevice(BackendFactory.ParseOrdinal(device)) is GpuTopologyInfo info)
                    selected.Add(info);
            }
            devices = selected;
        }
        return new MemoryDeviceInventory(HostMemoryInfo.TotalBytes(), HostMemoryInfo.AvailableBytes(),
            HostMemoryInfo.AvailableCommitBytes(), devices);
    }
}
