using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Cuda;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Planning.Memory;

namespace HartsyInference.Engine.Services;

public sealed partial class TextService
{
    /// <summary>Admission ceiling for optional pinned copies of missed experts. The loader can cache less.
    /// The original mapped weights are already in the trunk estimate. Only copies consume additional RAM and commit.</summary>
    internal static TextPlacement WithQwen4HostCopies(TextPlacement plan, long expertBytes, MemoryPolicy policy, long hostCopyMb)
    {
        if (!plan.Feasible || (plan.Mode != TextPlacementMode.Offload && !(plan.CpuExperts && plan.Qwen4Stages is not null)))
            return plan;
        long wanted = plan.Qwen4Stages is { } stages
            ? Qwen4StageCopyCeilings(stages, hostCopyMb).Sum()
            : CopyCeiling(expertBytes, StableExpertBudget(plan.ExpertBudgetBytes), hostCopyMb);
        long capacity = Math.Min(plan.HostAvailableBytes ?? 0, policy.RamLimitBytes ?? long.MaxValue);
        long room = Math.Max(0, capacity - (plan.HostRequiredBytes ?? 0));
        if (plan.CommitAvailableBytes is long commit) room = Math.Min(room, Math.Max(0, commit - plan.CommitBytes));
        long cap = Math.Min(policy.ExpertCacheRamBytes ?? long.MaxValue, policy.PinnedRamLimitBytes ?? long.MaxValue);
        return SetQwen4CopyBudget(plan, 0, Math.Min(wanted, Math.Min(room, cap)));
    }

    private static TextPlacement SetQwen4CopyBudget(TextPlacement plan, long previous, long cap) => plan with
    {
        ExpertHostBudgetBytes = cap,
        HostPeakPhase = cap > 0 ? "expert execution" : plan.HostPeakPhase,
        HostRequiredBytes = checked(plan.HostRequiredBytes - previous + cap),
        CommitBytes = plan.CommitAvailableBytes is null ? plan.CommitBytes : checked(plan.CommitBytes - previous + cap),
    };

    private static long CopyCeiling(long experts, long budget, long hostCopyMb)
    {
        if (budget <= HostOnlyExpertCacheBytes) return 0;
        long misses = Math.Max(0, experts - budget);
        return hostCopyMb < 0 ? misses : Math.Min(misses, hostCopyMb << 20);
    }

    /// <summary>One ceiling per attached cache, in stage order. Resident stages never get a cache.</summary>
    internal static long[] Qwen4StageCopyCeilings(Qwen4StagePlacement stages, long hostCopyMb)
    {
        List<long> ceilings = [];
        for (int i = 0; i < stages.Ranges.Count; i++)
        {
            if (!stages.Offloaded[i]) continue;
            long experts = 0;
            for (int layer = stages.Ranges[i].StartLayer; layer < stages.Ranges[i].EndLayer; layer++)
                experts = checked(experts + stages.Experts[layer]);
            ceilings.Add(CopyCeiling(experts, StableExpertBudget(stages.ExpertBudgets[i]), hostCopyMb));
        }
        return [.. ceilings];
    }

    /// <summary>Divide one global admission across cache owners by their possible misses. Integer remainders
    /// stay in the remaining budget, so every byte is assigned at most once.</summary>
    internal static long[] Qwen4CopyShares(long budget, long[] ceilings)
    {
        long total = ceilings.Sum();
        long remaining = Math.Min(budget, total);
        long[] shares = new long[ceilings.Length];
        for (int i = 0; i < ceilings.Length && total > 0; i++)
        {
            shares[i] = (long)((Int128)remaining * ceilings[i] / total);
            remaining -= shares[i];
            total -= ceilings[i];
        }
        return shares;
    }

    private static void LimitQwen4Copies(TextDeviceSlot slot, long cap, Qwen4StagePlacement? stages = null)
    {
        CudaExpertCache[] caches = [.. slot.ExpertOffloads.Select(static offload => offload.CacheBase).OfType<CudaExpertCache>()];
        long[] ceilings = stages is null ? [.. caches.Select(static cache => cache.HostCopyCapBytes)]
            : Qwen4StageCopyCeilings(stages, Core.Configuration.EngineKnobs.MoeExpertHostCopyMb.Value);
        long[] shares = Qwen4CopyShares(cap, ceilings);
        for (int i = 0; i < caches.Length; i++) caches[i].LimitHostCopies(shares[i]);
    }

    private static bool HasQwen4Copies(TextPlacement plan) =>
        plan is { Transformer: null, Hybrid: null, ExpertHostBudgetBytes: > 0 };

    /// <summary>Live free readings already exclude copies held by a previous request. When room is lost,
    /// sacrifice optional copies before denying a generation. Preview does not touch the cache.</summary>
    internal static TextPlacement ForecastQwen4Copies(TextPlacement loaded, long held, long? host, long? commit, long reserve,
        long deviceCommit = 0)
    {
        long cap = loaded.ExpertHostBudgetBytes ?? 0;
        long room = Math.Max(0, (host ?? 0) - reserve);
        if (commit is long available) room = Math.Min(room, Math.Max(0, available - deviceCommit));
        else if (loaded.CommitAvailableBytes is not null) room = 0;
        long growth = Math.Min(room, Math.Max(0, cap - held));
        long limit = Math.Min(cap, checked(held + growth));
        return loaded with
        {
            ExpertHostBudgetBytes = limit, HostRequiredBytes = growth == 0 ? 0 : checked(growth + reserve),
            HostAvailableBytes = host, HostPeakPhase = "expert execution", CommitAvailableBytes = commit,
            CommitBytes = commit.HasValue ? checked(deviceCommit + growth) : 0,
            Reason = limit < cap ? "Qwen4 will keep fewer pinned expert copies under memory pressure." : $"Already loaded. {loaded.Reason}",
        };
    }

    private static TextPlacement Qwen4CopyPlan(TextDeviceSlot slot, TextPlacement plan, MemoryPolicy? policy,
        long deviceCommit, out long? host, out long? commit)
    {
        static long Held(IBackend? backend) => backend?.StreamingCache is CudaStreamingWeightCache streaming ? streaming.HostCopyBytesHeld : 0;
        long copies = 0;
        if (plan.Qwen4Stages is { } stages && slot.Placement is { } placement)
        {
            for (int i = 0; i < stages.Offloaded.Length; i++)
                if (stages.Offloaded[i]) copies = checked(copies + Held(placement.Stages[i].Backend));
        }
        else copies = Held(slot.Backend);
        host = HostMemoryInfo.LoadRoomBytes();
        commit = HostMemoryInfo.AvailableCommitBytes();
        return ForecastQwen4Copies(plan, copies, MemoryReservation.Available("host", host),
            MemoryReservation.Available("commit", commit), policy?.RamReserveBytes ?? 0, deviceCommit);
    }

    private static MemoryReservation? ReserveQwen4Copies(TextDeviceSlot slot, TextPlacement loaded, MemoryPolicy? policy,
        List<MemoryClaim> claims, CancellationToken cancel)
    {
        cancel.ThrowIfCancellationRequested();
        long deviceCommit = claims.FirstOrDefault(static c => c.Resource == "commit").RequiredBytes;
        TextPlacement run = Qwen4CopyPlan(slot, loaded, policy, deviceCommit, out long? host, out long? commit);
        long cap = run.ExpertHostBudgetBytes ?? 0;
        MemoryReservation? lease = null;
        if (run.HostRequiredBytes is long growth && growth > 0)
        {
            try
            {
                lease = MemoryReservation.Acquire([
                    .. claims,
                    new MemoryClaim("host", growth, host),
                    new MemoryClaim("commit", run.CommitBytes - deviceCommit, commit),
                ], cancel);
            }
            catch (OutOfHostMemoryException)
            {
                // A concurrent admission took the room between forecast and acquisition. Mapped misses still work.
                cap = 0;
            }
        }
        // Optional copy pressure must never drop the required per-stage and system commit claims.
        if (lease is null && claims.Count > 0) lease = MemoryReservation.Acquire(claims, cancel);
        try
        {
            if (loaded.ExpertHostBudgetBytes is long previous && cap < previous)
            {
                LimitQwen4Copies(slot, cap);
                slot.PlannedPlacement = SetQwen4CopyBudget(loaded, previous, cap);
                Logs.Warning($"[TextService] Reduced Qwen4 pinned expert copies to {MemoryReservation.Size(cap)} under memory pressure.");
            }
            return lease;
        }
        catch
        {
            lease?.Dispose();
            throw;
        }
    }
}
