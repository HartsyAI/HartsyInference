using System.Diagnostics;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Moe;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Planning.Memory;

namespace HartsyInference.Engine.Services;

public sealed partial class TextService
{
    /// <summary>The caller holds the slot and device gates with all leases drained. Only mapped CPU experts
    /// are idle here. Leave the plan, claims, GPU cache and every admission reading untouched.</summary>
    internal static void TrimIdleQwen4Pages(TextPlacement plan, MemoryPolicy? policy, IEnumerable<Tensor> experts,
        IReadOnlyList<MoeExpertOffload> offloads, Func<long?> readPhysicalRoom, CancellationToken cancel)
    {
        if (cancel.IsCancellationRequested || plan is not { Feasible: true, Mode: TextPlacementMode.Offload,
            CpuExperts: true, StorageBacked: true, ExpertHostBudgetBytes: 0, Qwen4MappedRun: { } mapped, Devices.Count: 1 }
            || !plan.Devices[0].StartsWith("cuda:", StringComparison.Ordinal)) return;
        try
        {
            long target = checked(mapped.Window + (policy?.RamReserveBytes ?? 0));
            long? ReadRoom() => MemoryReservation.Available("host", readPhysicalRoom());
            if (ReadRoom() is not long before || before >= target) return;
            // The slot becomes available before the next request tokenizes and samples memory.
            // Leave a margin for that drift only after an actual shortage, within the same trim cap.
            const long drift = 128L << 20;
            target = checked(target + drift);
            long start = Stopwatch.GetTimestamp();
            long limit = Qwen4ExpertPages.PriorityLimit(mapped.Window, plan.AdmissionPolicy, policy);
            IReadOnlyList<MappedFileRange> ranges = Qwen4ExpertPages.Order(MappedFilePages.Of(experts), offloads,
                limit, out long deferred, cancel);
            long? room = ReadRoom();
            long scanned = 0, exited = 0;
            // One measured working window plus the drift margin can cover an empty host budget.
            // Never try to recover an arbitrary user reserve by paging out the entire checkpoint.
            const long scanLimit = Qwen4ExpertPages.ScanLimit;
            long trimLimit = Math.Min(2L << 30, checked(mapped.Window + drift));
            int page = Environment.SystemPageSize;
            foreach (MappedFileRange range in ranges)
            {
                // Shared boundary pages can contain unrelated weights or a mapping header.
                long offset = checked(range.Offset + page - 1) / page * page;
                long end = checked(range.Offset + range.Length);
                while (end - offset >= page && Continue())
                {
                    long batchLimit = Math.Min(end - offset, Math.Min(scanLimit - scanned, trimLimit - exited));
                    int pages = (int)Math.Min(MmapHandle.IdlePageBatch, batchLimit / page);
                    if (!range.Mapping.TryTrimIdlePages(offset, pages, out long removed))
                    {
                        Logs.Debug("[TextService] Windows could not verify the idle expert page trim. Stopping.");
                        room = ReadRoom();
                        break;
                    }
                    exited += removed;
                    offset += pages * page;
                    scanned += pages * page;
                    room = ReadRoom();
                }
                if (end - offset >= page || !Continue()) break;
            }
            string remaining = room is long after ? MemoryReservation.Size(after) : "unknown";
            Logs.Debug($"[TextService] Idle Qwen4 scanned {MemoryReservation.Size(scanned)} of mapped experts. "
                + $"Placed {MemoryReservation.Size(deferred)} of recently routed CPU expert pages last. "
                + $"{MemoryReservation.Size(exited)} left the working set. Host room after claims {MemoryReservation.Size(before)} "
                + $"to {remaining} in {Stopwatch.GetElapsedTime(start).TotalMilliseconds:F0} ms.");

            bool Continue() => room < target && !cancel.IsCancellationRequested && trimLimit - exited >= page
                && scanned < scanLimit && Stopwatch.GetElapsedTime(start).TotalMilliseconds < 500;
        }
        catch (Exception ex)
        {
            // Idle cleanup must not replace a reply, cancellation or the original failure.
            Logs.Debug($"[TextService] Skipped idle Qwen4 expert page trim: {ex.Message}");
        }
    }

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
