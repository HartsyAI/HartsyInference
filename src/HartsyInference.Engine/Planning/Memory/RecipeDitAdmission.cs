using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Logging;
using HartsyInference.Cuda;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Placement;

namespace HartsyInference.Engine.Planning.Memory;

/// <summary>Sample each physical stage once. The executor chooses cuts from physically available bytes, whereas
/// the admission check uses the physical ceiling, headroom and other unmaterialized reservations.</summary>
internal static class RecipeDitAdmission
{
    internal static DitStageProfile? TryProfile(ModelSpec spec)
    {
        try
        {
            return CheckpointMemoryProfile.For(HostMemoryPreflight.ShardSetSpec(spec)).DitStages;
        }
        catch (Exception unreadable) when (unreadable is not (OperationCanceledException or OutOfMemoryException))
        {
            Logs.Debug($"[Memory] No DiT header projection for {spec.Requested}: {unreadable.Message}");
            return null;
        }
    }

    internal static DitStageDevice Snapshot(string key, long raw, long total, long? physical)
    {
        if (total <= 0 || raw < 0) return new(key, null, null);
        long live = Math.Min(total, Math.Min(raw, physical ?? long.MaxValue));
        long room = Math.Max(0, live - PlacementPlanner.PerDeviceReserveBytes);
        return new(key, Math.Max(0, live), MemoryReservation.Available(key, room));
    }

    private static DitStageDevice Snapshot(IBackend backend)
    {
        try
        {
            (long free, long total) = backend.GetVramInfo();
            return Snapshot(backend.DeviceKey, free, total, MemoryDeviceInventory.ConstrainFree(backend, free));
        }
        catch (NotSupportedException)
        {
            return new(backend.DeviceKey, null, null);
        }
    }

    internal static DitStagePlan Project(DitStageProfile profile, IReadOnlyList<string> stages, Func<string, DitStageDevice> read)
    {
        Dictionary<string, DitStageDevice> unique = new(StringComparer.OrdinalIgnoreCase);
        List<DitStageDevice> ordered = new(stages.Count);
        foreach (string key in stages)
        {
            if (!unique.TryGetValue(key, out DitStageDevice device))
                unique[key] = device = read(key);
            ordered.Add(device);
        }
        return profile.Plan(ordered);
    }

    /// <summary>Probe secondary devices without allocating a logical backend for a preview.</summary>
    internal static DitStagePlan Preview(DitStageProfile profile, PlacementConfig placement, IBackend primary)
    {
        string first = BackendFactory.CanonicalDeviceKey(primary.Device.ToString());
        string[] stages = [first, .. placement.ShardDevices.Skip(1).Select(BackendFactory.CanonicalDeviceKey)];
        return Project(profile, stages, selector =>
        {
            if (first == selector) return Snapshot(primary);
            if (BackendFactory.Kind(selector) == "cuda"
                && CudaTopology.ProbeDevice(BackendFactory.ParseOrdinal(selector)) is GpuTopologyInfo gpu)
                return Snapshot(selector, gpu.FreeMemoryBytes, gpu.TotalMemoryBytes, gpu.PhysicalFreeBytes);
            return new DitStageDevice(selector, null, null);
        });
    }

    internal static MemoryFit WithStages(MemoryFit fit, DitStagePlan stages)
    {
        if (stages.Failure is string failure)
            return fit with { DitPlan = stages, Verdict = MemoryFitVerdict.Infeasible, Reason = failure };
        if (fit.Verdict != MemoryFitVerdict.Infeasible && stages.Unknown is string unknown)
            return fit with { DitPlan = stages, Verdict = MemoryFitVerdict.Unknown, Reason = unknown };
        return fit with { DitPlan = stages };
    }

    /// <summary>Cold construction fixes the ranges. The device gate and the upload-time reservation
    /// protect the same ranges if free memory changes between construction and generation.</summary>
    internal static DitStagePlan? Prepare(DitStageProfile profile, IBackend primary, IReadOnlyList<IBackend> secondary)
    {
        IBackend[] stages = [primary, .. secondary];
        Dictionary<string, IBackend> unique = stages.DistinctBy(static device => device.DeviceKey)
            .ToDictionary(static device => device.DeviceKey);
        DitStagePlan plan = Project(profile, [.. stages.Select(static device => device.DeviceKey)], key => Snapshot(unique[key]));
        if (plan.Failure is string failure) throw new OutOfVramException(failure) { RetryCannotHelp = true };
        if (plan.Unknown is string unknown) Logs.Warning($"[Memory] {unknown}");
        return plan.Stages.Count == 0 ? null : plan;
    }

    internal static MemoryReservation ReservePreload(DitStagePlan plan, IBackend primary, IReadOnlyList<IBackend> secondary)
    {
        IBackend[] stages = [primary, .. secondary];
        List<MemoryClaim> claims = [];
        foreach (DitStageBudget budget in plan.Devices)
        {
            IBackend backend = stages.First(device => device.DeviceKey == budget.Device);
            long? room = RecipeMemoryAdmission.SecondaryRoom(backend).Room;
            if (budget.WeightBytes > room)
            {
                backend.TrimMemoryPool();
                room = RecipeMemoryAdmission.SecondaryRoom(backend).Room;
            }
            claims.Add(new MemoryClaim(budget.Device, budget.WeightBytes, room));
        }
        return MemoryReservation.Acquire(claims);
    }
}
