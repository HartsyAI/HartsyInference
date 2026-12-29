using HartsyInference.Core.Exceptions;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Services;
using HartsyInference.LLM.Qwen4;
using HartsyInference.LLM.Ssm;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.Gguf;

namespace HartsyInference.Engine.Placement;

/// <summary>Qwen4's stage-local expert decisions. Forecast and load keep the same layer and cache boundaries.</summary>
internal sealed record Qwen4StagePlacement(IReadOnlyList<LlmStagePlan> Ranges, bool[] Offloaded, long[] ExpertBudgets,
    long[] Dense, long[] Experts, long Head)
{
    /// <summary>PlaceResidentStages keeps a physical margin for workspace. The ordinary offload
    /// loader does not preload the experts, so this condition applies to resident candidates alone.</summary>
    internal static TextPlacementDemand ForResidentLoader(TextPlacementDemand demand, TextPlacementDevice device)
    {
        long physical = checked(demand.DenseBytes + demand.ExpertBytes + demand.KvBytes
            + LlmPlacement.DeviceHeadroom(device.TotalBytes, allWeights: true));
        return demand with { ResidentAdmission = (physical, device.FreeBytes), SupportsEmptyExpertCache = true };
    }

    /// <summary>Qwen4 budgets the projections as loaded. A CUDA cast cache consults physical free memory and cannot
    /// enforce a smaller model budget. Expert offload also disables retention on its own backend.</summary>
    internal static TextPlacement WithCastPolicy(TextPlacement plan, MemoryPolicy policy, bool? requested)
    {
        if (!plan.Feasible) return plan;
        bool offload = plan.Mode == TextPlacementMode.Offload || plan.CpuExperts;
        if (requested == true && (policy.ConstrainsVram || offload))
        {
            string reason = offload ? "expert offload" : "a VRAM limit or reserve";
            return plan with
            {
                Feasible = false,
                Reason = $"Qwen4 cannot retain CUDA weight casts with {reason}. Set CacheWeightCasts to false or Auto.",
            };
        }
        bool allOffloaded = plan.Mode == TextPlacementMode.Offload || plan.Qwen4Stages?.Offloaded.All(static x => x) == true;
        return plan with { CacheWeightCasts = policy.ConstrainsVram || allOffloaded ? false : requested };
    }

    /// <summary>Promoting a separate token table is optional. Charge the complete allocation before
    /// allowing the loader to try it, while leaving the same workspace and reserve available.</summary>
    internal static TextPlacement WithDeviceEmbedding(TextPlacement plan, long table, long? commit, TextPlacementDevice device)
    {
        if (!plan.Feasible || table <= 0 || plan.Mode is not (TextPlacementMode.Gpu or TextPlacementMode.Split)
            || plan.Qwen4Stages?.Offloaded[0] == true || plan.DeviceBudgets is not { Count: > 0 } stages) return plan;
        TextDeviceBudget first = stages[0];
        long bytes = checked(table + sizeof(int));
        long upload = LlmPlacement.DeviceBudget(device.FreeBytes, device.TotalBytes, allWeights: true);
        long resident = Math.Max(0, first.RequiredBytes - first.ReserveBytes - plan.Qwen4PrefillBytes);
        if (first.AvailableBytes - first.RequiredBytes < bytes || commit < bytes || upload - resident < bytes) return plan;
        TextDeviceBudget[] charged = [.. stages];
        charged[0] = first with { RequiredBytes = checked(first.RequiredBytes + bytes) };
        return plan with
        {
            RequiredBytes = checked(plan.RequiredBytes + bytes), DeviceBudgets = charged, AllowQwen4DeviceEmbedding = true,
        };
    }

    /// <summary>Keep the single cache's ability to admit an expert for subsequent warm requests.</summary>
    internal static TextPlacement WithPrefetchCapacity(TextPlacement plan, long[] experts, int count)
    {
        long? floor = SmallestExpert(experts, count);
        return plan with { CanPrefetchExperts = plan.ExpertBudgetBytes >= floor, Qwen4PrefetchFloorBytes = floor };
    }

    /// <summary>A packed layer has equally sized experts, but the quantization can differ across layers.
    /// Both seeding and later admission need room for one complete gate, up and down projection set.</summary>
    private static long? SmallestExpert(ReadOnlySpan<long> layers, int count)
    {
        if (count <= 0) return null;
        long? floor = null;
        foreach (long bytes in layers)
            if (bytes > 0 && bytes % count == 0)
                floor = Math.Min(floor ?? long.MaxValue, Math.Max(2, bytes / count));
        return floor;
    }

    private static bool FitsExpert(ReadOnlySpan<long> layers, int count, long budget) => budget >= SmallestExpert(layers, count);

    /// <summary>Use existing stage caches first. If explicitly required, a resident stage can instead
    /// cache its own experts within its existing allocation. Keep all layer cuts and other stages intact.</summary>
    internal Qwen4StagePlacement PlanPrefetch(int count, bool required, out bool supported)
    {
        int selected = -1;
        long bestLoss = long.MaxValue, selectedBudget = 0;
        for (int i = 0; i < Ranges.Count; i++)
        {
            LlmStagePlan stage = Ranges[i];
            ReadOnlySpan<long> layers = Experts.AsSpan(stage.StartLayer, stage.EndLayer - stage.StartLayer);
            if (Offloaded[i])
            {
                if (!FitsExpert(layers, count, TextService.StableExpertBudget(ExpertBudgets[i]))) continue;
                supported = true;
                return this;
            }
            if (!required) continue;
            long total = 0;
            foreach (long bytes in layers) total = checked(total + bytes);
            long budget = TextService.StableExpertBudget(total);
            if (total - budget >= bestLoss || !FitsExpert(layers, count, budget)) continue;
            selected = i;
            selectedBudget = budget;
            bestLoss = total - budget;
        }
        supported = selected >= 0;
        if (!supported) return this;
        bool[] offloaded = [.. Offloaded];
        long[] cache = [.. ExpertBudgets];
        offloaded[selected] = true;
        cache[selected] = selectedBudget;
        return this with { Offloaded = offloaded, ExpertBudgets = cache };
    }

    /// <summary>Uses the executor's per-layer KV and recurrent marks in addition to the projection sizes.</summary>
    internal static TextPlacement Select(GgufLoader header, TextPlacementDemand demand, IReadOnlyList<TextPlacementDevice> devices,
        MemoryPolicy policy, TextPlacementMode mode, TextPlacement fallback)
    {
        bool optional = mode == TextPlacementMode.Auto && !demand.RequireAllDevices && demand.Ratios is null;
        if (devices.Count < 2 || mode is TextPlacementMode.Gpu or TextPlacementMode.Offload
            || optional && fallback is { Feasible: true, Mode: TextPlacementMode.Gpu }) return fallback;
        string[] names = [.. devices.Select(static d => d.Device)];
        TextPlacement split;
        try
        {
            if (policy.SplitRatios is not null || policy.ExpertCacheRam is not null || policy.ExpertCacheVram is not null
                || policy.PinnedRamLimit is not null)
                throw new NotSupportedException("Qwen4 stages require automatic layer ratios and expert cache sizes.");
            int layers = Qwen4MtpLayout.TrunkLayers(header.Metadata);
            if (layers < devices.Count) throw new NotSupportedException("There are fewer Qwen4 layers than devices.");
            // Different passes can run concurrently on different stages. Keep workspace on each
            // before the layer cuts and expert cache sizes are chosen.
            long scratch = demand.PrefillBytes;
            long[] budgets = [.. devices.Select(d => Budget(d, policy, scratch))];
            if (budgets.Any(static b => b <= 0))
                throw new NotSupportedException("A Qwen4 stage has no VRAM left after the device reserve.");
            long attention = TextService.Qwen4AttentionReserveBytes(header.Metadata, demand.ContextTokens);
            (IReadOnlyList<LlmStagePlan> ranges, bool[] offloaded, long[] cache, long[] dense, long[] experts, long head) =
                TextService.PlanQwen4SplitFor(header, layers, names, budgets, demand.ContextTokens, attention);
            int count = header.Metadata.GetInteger($"{SsmLanguageModel.Qwen4GgufArchitecture}.expert_count");
            Qwen4StagePlacement stages = new(ranges, offloaded, cache, dense, experts, head);
            stages = stages.PlanPrefetch(count, policy.Prefetch == "on", out bool canPrefetch);
            offloaded = stages.Offloaded;
            cache = stages.ExpertBudgets;
            bool spill = offloaded.Any(static b => b);
            if (spill && (!policy.AllowsCpuOffload || !policy.AllowsCpuCompute || !policy.AllowsStorage || !demand.ExpertsHostRunnable))
                throw new NotSupportedException($"The Qwen4 split requires mapped CPU expert misses. {demand.ExpertsHostReason}");
            string[] lines = TextService.Qwen4StageLines(ranges, offloaded, cache, budgets, dense, experts, head,
                out long caches, out _);
            long[] kv = TextService.Qwen4KvSplit(header.Descriptors.Values, layers,
                attention, TextService.Qwen4StateMarkBytes(header.Metadata));
            List<TextDeviceBudget> costs = [];
            for (int i = 0; i < ranges.Count; i++)
            {
                LlmStagePlan stage = ranges[i];
                // Space outside the policy limit is unavailable, not a reservation of this model.
                long capacity = Math.Min(devices[i].FreeBytes, policy.VramLimitBytes ?? long.MaxValue);
                long reserve = Math.Max(TextService.Qwen4PlanSlackBytes, policy.VramReserveBytes ?? 0);
                long bytes = checked(reserve + scratch + (i == ranges.Count - 1 ? head : 0));
                if (offloaded[i]) bytes += TextService.StableExpertBudget(cache[i]);
                for (int l = stage.StartLayer; l < stage.EndLayer; l++)
                    bytes = checked(bytes + kv[l] + dense[l] + (offloaded[i] ? 0 : experts[l]));
                if (bytes > capacity)
                    throw new NotSupportedException($"Qwen4 stage {stage.Device} needs {bytes - capacity:N0} more bytes.");
                costs.Add(new(stage.Device, bytes, capacity, reserve));
            }
            split = new TextPlacement(TextPlacementMode.Split, true, names, caches, costs.Sum(static c => c.RequiredBytes),
                costs.Sum(static c => c.AvailableBytes), string.Join(". ", lines))
            {
                Stages = ranges, DeviceBudgets = costs, CpuExperts = spill, StorageBacked = spill,
                Qwen4Stages = stages, CanPrefetchExperts = spill ? canPrefetch : null,
            };
        }
        catch (NotSupportedException error)
        {
            if (optional && fallback is { Feasible: true, Mode: TextPlacementMode.Offload })
                return fallback with { Reason = $"{fallback.Reason} Split unavailable. {error.Message}" };
            split = new TextPlacement(TextPlacementMode.Split, false, names, 0, 0, devices.Sum(static d => d.FreeBytes), error.Message);
        }
        return split with
        {
            ContextTokens = demand.ContextTokens, AssumedContext = fallback.AssumedContext,
            PromptTokens = fallback.PromptTokens, MaxNewTokens = fallback.MaxNewTokens,
        };
    }

    /// <summary>After opening the backends, the same stage must still fit the original cuts and the two phase
    /// limits. Recheck accepts raw free bytes and excludes the caller's existing reservation.</summary>
    internal static long RecheckBudget(TextDeviceBudget stage, TextPlacementDevice live, MemoryPolicy policy,
        long scratch, MemoryReservation reservation)
    {
        if (live.FreeBytes < 0 || live.TotalBytes <= 0)
            throw new NotSupportedException($"Cannot verify Qwen4 memory on {stage.Device} after opening the backend.");
        long free = reservation.RecheckRoom(stage.Device, live.FreeBytes);
        long budget = Budget(live with { FreeBytes = free }, policy, scratch);
        long room = Math.Max(0, budget - TextService.Qwen4PlanSlackBytes);
        long resident = stage.RequiredBytes - stage.ReserveBytes - scratch;
        if (resident > room)
            throw new OutOfVramException($"Qwen4 stage {stage.Device} needs {MemoryReservation.Size(resident)} for weights and state. "
                + $"{MemoryReservation.Size(room)} is usable after opening the backend. Free {MemoryReservation.Size(resident - room)}.");
        return budget;
    }

    /// <summary>Resident upload headroom and prefill workspace overlap. Enforce each constraint on
    /// the same weights. PlanQwen4Residency subtracts its fixed slack from the returned amount.</summary>
    internal static long Budget(TextPlacementDevice device, MemoryPolicy policy, long scratch)
    {
        long capacity = Math.Min(device.FreeBytes, policy.VramLimitBytes ?? long.MaxValue);
        long upload = LlmPlacement.DeviceBudget(device.FreeBytes, device.TotalBytes, allWeights: true);
        long reserve = Math.Max(policy.VramReserveBytes ?? 0, TextService.Qwen4PlanSlackBytes);
        if (reserve >= capacity || scratch >= capacity - reserve || upload <= 0) return 0;
        return checked(Math.Min(upload, capacity - reserve - scratch) + TextService.Qwen4PlanSlackBytes);
    }
}
