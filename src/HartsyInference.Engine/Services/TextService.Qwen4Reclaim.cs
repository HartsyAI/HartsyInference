using HartsyInference.Core.Logging;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Planning.Memory;

namespace HartsyInference.Engine.Services;

public sealed partial class TextService
{
    /// <summary>The slot lock prevents cache refills between measurement and admission. Keep the old ceiling if
    /// another claim wins that race, so the next request can refill the evicted experts.</summary>
    internal static MemoryReservation ReserveQwen4Run(TextDeviceSlot slot, TextPlacement loaded, TextPlacement run,
        IReadOnlyList<MemoryClaim> claims, CancellationToken cancel)
    {
        MemoryReservation lease = MemoryReservation.Acquire(claims, cancel);
        try
        {
            if (run.Qwen4MappedRun.HasValue && run.ExpertBudgetBytes < loaded.ExpertBudgetBytes)
            {
                TextPlacement smaller = RepriceQwen4Cache(loaded, run.ExpertBudgetBytes);
                cancel.ThrowIfCancellationRequested();
                slot.ExpertOffloads[0].CacheBase.SetBudget(Math.Max(HostOnlyExpertCacheBytes, run.ExpertBudgetBytes));
                slot.PlannedPlacement = smaller;
                Logs.Warning($"[TextService] {run.Reason}");
            }
            return lease;
        }
        catch
        {
            lease.Dispose();
            throw;
        }
    }

    /// <summary>Only an idle, automatically sized mapped cache can give its budget to a prefill.
    /// The same bytes cover both device and graphics commit pressure.</summary>
    internal static long? Qwen4TrimBudget(TextPlacement failed, MemoryPolicy? policy, int fixedMb, long budget, long pinned)
    {
        if (failed is not { Feasible: false, TelemetryMissing: false, Mode: TextPlacementMode.Offload, CpuExperts: true,
            Qwen4MappedRun: not null, Devices.Count: 1, DeviceBudgets: [TextDeviceBudget stage] }
            || failed.Qwen4FixedCache || fixedMb >= 0 || pinned != 0 || budget <= HostOnlyExpertCacheBytes
            || failed.ExpertBudgetBytes != budget || Locked(policy) || Locked(failed.AdmissionPolicy)) return null;
        long deficit = Math.Max(stage.RequiredBytes - stage.AvailableBytes,
            failed.CommitAvailableBytes is long commit ? failed.CommitBytes - commit : 0);
        if (deficit <= 0 || deficit > budget) return null;
        long room = budget - deficit;
        long floor = 0;
        if (policy?.Prefetch == "on" || failed.AdmissionPolicy?.Prefetch == "on")
        {
            if (failed.Qwen4PrefetchFloorBytes is not long minimum || minimum > room) return null;
            floor = minimum;
        }
        // Like the cold plan, leave half a cache step for desktop activity between probe and admission.
        long target = Math.Max(0, room - ExpertBudgetStepBytes / 2);
        return Math.Max(floor, target - target % ExpertBudgetStepBytes);

        static bool Locked(MemoryPolicy? limits) => limits is { AllowFallback: false } or { ExpertCacheVram: not null };
    }

    /// <summary>Only the resident part can be returned to physical free memory. The rest is avoided growth.</summary>
    internal static TextPlacement ForecastQwen4Trim(TextPlacement run, Qwen4StageUsage stage, long reserve, long? device,
        long? commit, long resident, long target)
    {
        long released = Math.Max(0, resident - target);
        long? free = MemoryReservation.Available(run.Devices[0], checked(device + released));
        long? room = MemoryReservation.Available("commit", checked(commit + released));
        Qwen4StageUsage smaller = stage with { ExpertGrowth = Math.Max(0, target - resident), Available = free };
        return ForecastQwen4Run(WithQwen4Cache(run, target), [smaller], reserve, room);
    }

    private static TextPlacement WithQwen4Cache(TextPlacement plan, long target) => plan with
    {
        ExpertBudgetBytes = target, CanPrefetchExperts = target >= plan.Qwen4PrefetchFloorBytes,
        Reason = $"Qwen4 prefill on {plan.DeviceKey} reduced the automatic GPU expert cache "
            + $"from {MemoryReservation.Size(plan.ExpertBudgetBytes)} to {MemoryReservation.Size(target)}. "
            + "Misses run on the CPU and may read from storage.",
    };

    /// <summary>Reprice the loaded placement, keeping its full-context costs separate from this turn's incremental claim.</summary>
    internal static TextPlacement RepriceQwen4Cache(TextPlacement loaded, long target)
    {
        long reduction = loaded.ExpertBudgetBytes - target;
        TextDeviceBudget stage = loaded.DeviceBudgets![0];
        return WithQwen4Cache(loaded, target) with
        {
            DeviceBudgets = [stage with { RequiredBytes = stage.RequiredBytes - reduction }],
            RequiredBytes = loaded.RequiredBytes - reduction,
            CommitBytes = loaded.CommitAvailableBytes.HasValue ? loaded.CommitBytes - reduction : loaded.CommitBytes,
        };
    }
}
