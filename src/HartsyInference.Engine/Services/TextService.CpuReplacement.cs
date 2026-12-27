using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Requests;
using HartsyInference.LLM.Ssm;
using HartsyInference.LLM.Transformer;

namespace HartsyInference.Engine.Services;

public sealed partial class TextService
{
    /// <summary>Provisional credit for replacing this idle CPU slot. Caller holds the slot lock.
    /// The allocator can retain pages, so admission still requires fresh readings after release.</summary>
    internal static long ReplaceableCpuWeights(TextDeviceSlot slot, string path)
    {
        if (!OwnsCpuSlot(slot) || !ReplacesLoadedModel(slot, path)) return 0;
        if (slot.SsmModel is not null ? slot.SsmPipeline is null : slot.Pipeline is null) return 0;
        return OwnedCpuWeights(slot).Sum(static tensor => tensor.OwnedHostBytes);
    }

    /// <summary>A tighter request can fit after reloading the same CPU model without fused copies.
    /// Called with the slot locked, before any tokens are emitted. Preview only prices the alternative.</summary>
    private TextPlacement ConsiderCpuReload(TextDeviceSlot slot, TextRequest request, TextPlacement warm)
    {
        if (warm.Feasible || warm.TelemetryMissing || warm.CpuTransformer is not { ProjectionCopyBytes: > 0, Architecture: not null } profile
            || !HasTransformerWork(request) || !OwnsCpuSlot(slot) || slot.Pipeline is null || slot.RetainedKvBytes != 0
            || slot.LoadedPath is not string path || !File.Exists(path)
            || !CpuTransformerAdmission.Supports(profile.Architecture, path, request))
            return warm;
        lock (_deploymentsGate)
        {
            if (_deployedList.Any(record => record.DeviceKey == "cpu"
                && record.State is DeploymentState.Ready or DeploymentState.Degraded or DeploymentState.Loading))
                return warm;
        }

        long owned = OwnedCpuWeights(slot).Sum(static tensor => tensor.OwnedHostBytes);
        if (owned == 0) return warm;
        TextPlacement reload = PlanPlacement("cpu", path, request, replaceable: owned);
        if (!reload.SkipProjectionFusion || reload.CpuTransformer?.Architecture != profile.Architecture) return warm;
        if (!reload.Feasible)
            return warm with { Reason = $"{warm.Reason} Reloading with separate projections also fails. {reload.Reason}" };
        if (request.AlwaysFreeMemory == false || request.Memory is { Retention: "keep" } or { AllowFallback: false }
            || warm.AdmissionPolicy?.Retention == "keep")
            return warm with { Reason = $"{warm.Reason} After an explicit unload the request fits with separate F32 projections." };
        return reload with { Reason = $"Reloading the idle CPU model. {reload.Reason}" };
    }

    // A scheduler can outlive its bounded shutdown wait even with no current leases.
    private static bool OwnsCpuSlot(TextDeviceSlot slot) =>
        slot.Lock.CurrentCount == 0 && !slot.HasLeases && slot.Backend is CpuBackend
        && !string.IsNullOrEmpty(slot.LoadedPath) && slot.Scheduler is null && slot.SchedulerPool is null
        && slot.Placement is null && slot.ExtraStageBackends is null && slot.ExpertOffloads.Count == 0
        && slot.PlannedPlacement is { Mode: TextPlacementMode.Cpu, Feasible: true, Devices: ["cpu"] };

    /// <summary>Called under the slot lock at final release, once the scheduler has stopped and the
    /// pipeline and retained sequences are detached, immediately before disposing the GGUF handle.</summary>
    internal static void ReleaseCpuWeights(TextDeviceSlot slot)
    {
        // The hybrid model already disposes its conversions. Only a transformer needs this walk.
        if (!OwnsCpuSlot(slot) || slot.SsmModel is not null || slot.Pipeline is not null || slot.PrefixCache is not null)
            return;
        foreach (Tensor tensor in OwnedCpuWeights(slot, includeViews: true)) tensor.Dispose();
    }

    /// <summary>Only directly owned F32 copies are replaceable. Use the loaded profile even
    /// when a GGUF has a different extension or the file is no longer on disk.</summary>
    private static IEnumerable<Tensor> OwnedCpuWeights(TextDeviceSlot slot, bool includeViews = false)
    {
        HashSet<Tensor> seen = new(ReferenceEqualityComparer.Instance);
        bool PrivateCopy(Tensor tensor) => tensor.Device.IsCpu && tensor.DType == DType.F32 && tensor.OwnedHostBytes > 0
            && tensor.KeepAliveOwner is null && tensor.LowRankAdjunct is null && seen.Add(tensor);
        if (slot.SsmModel is not null)
        {
            // The projector has a separate lifetime. Count only the trunk's actual conversions.
            if (slot.Model is null && slot.PlannedPlacement?.Hybrid is not null
                && slot.SsmModel is { Architecture: "qwen35" or "qwen35moe" or Qwen35Model.SenseNovaLoopArchitecture, Model: Qwen35Model hybrid })
            {
                foreach (Tensor tensor in hybrid.OwnedGgufWeights)
                    if (PrivateCopy(tensor)) yield return tensor;
            }
            yield break;
        }

        if (slot.SpliceVision is not null || slot.MllamaVision is not null || slot.VisionPath is not null
            || slot.Model is not { HasGgufHandle: true } model || slot.PlannedPlacement?.CpuTransformer is not { } profile
            || profile.Architecture != model.Architecture || !CpuTransformerProfile.Handles(model.Architecture))
            yield break;

        foreach (Tensor tensor in model.Transformer.EnumerateWeights(includeRedundantSplits: true))
            if (PrivateCopy(tensor)) yield return tensor;

        // These are the exact buffers widened by this load. Never infer ownership by walking the
        // keep-alive chain of a borrowed view. Invalidate aliases before freeing their storage.
        foreach (StackedExperts.CpuStack stack in model.CpuExpertStacks)
        {
            if (!PrivateCopy(stack.Source)) continue;
            if (includeViews)
            {
                foreach (Tensor view in stack.Views) yield return view;
                yield return stack.Flat;
            }
            yield return stack.Source;
        }
    }
}
