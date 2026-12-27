using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Placement;

namespace HartsyInference.Engine.Services;

public sealed partial class TextService
{
    /// <summary>Provisional credit for replacing this idle CPU slot. Caller holds the slot lock.
    /// The allocator can retain pages, so admission still requires fresh readings after release.</summary>
    internal static long ReplaceableCpuWeights(TextDeviceSlot slot, string path)
    {
        // A scheduler can outlive its bounded shutdown wait even with no current leases.
        if (slot.Pipeline is null || slot.Scheduler is not null || slot.SchedulerPool is not null
            || !ReplacesLoadedModel(slot, path)) return 0;
        return OwnedCpuWeights(slot).Sum(static tensor => tensor.OwnedHostBytes);
    }

    /// <summary>Called under the slot lock at final release, once the scheduler has stopped and the
    /// pipeline and retained sequences are detached, immediately before disposing the GGUF handle.</summary>
    internal static void ReleaseCpuWeights(TextDeviceSlot slot)
    {
        if (slot.Pipeline is not null || slot.Scheduler is not null || slot.SchedulerPool is not null
            || slot.PrefixCache is not null) return;
        foreach (Tensor tensor in OwnedCpuWeights(slot)) tensor.Dispose();
    }

    /// <summary>Only the profiled single CPU GGUF load constructs these private F32 copies.
    /// Enumerating both projections and their fusions includes a tied embedding once. Untied host-only
    /// embeddings, mapped tensors and borrowed views of expert stacks get no credit. The loaded
    /// profile establishes the format even if the file has a different name or is no longer on disk.</summary>
    private static IEnumerable<Tensor> OwnedCpuWeights(TextDeviceSlot slot)
    {
        if (slot.Lock.CurrentCount != 0 || slot.HasLeases || slot.Backend is not CpuBackend
            || string.IsNullOrEmpty(slot.LoadedPath)
            || slot.Placement is not null || slot.ExtraStageBackends is not null || slot.ExpertOffloads.Count != 0
            || slot.SpliceVision is not null || slot.MllamaVision is not null || slot.VisionPath is not null
            || slot.Model is not { } model || slot.PlannedPlacement is not
            { Mode: TextPlacementMode.Cpu, Feasible: true, Devices: ["cpu"], CpuTransformer: { } profile }
            || profile.Architecture != model.Architecture || !CpuTransformerProfile.Handles(model.Architecture))
            yield break;

        HashSet<Tensor> seen = new(ReferenceEqualityComparer.Instance);
        foreach (Tensor tensor in model.Transformer.EnumerateWeights(includeRedundantSplits: true))
        {
            if (tensor.Device.IsCpu && tensor.DType == DType.F32 && tensor.OwnedHostBytes > 0
                && tensor.KeepAliveOwner is null && tensor.LowRankAdjunct is null && seen.Add(tensor))
                yield return tensor;
        }
    }
}
