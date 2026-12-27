using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Services;
using HartsyInference.LLM.Qwen4;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.Gguf;

namespace HartsyInference.Engine.Placement;

/// <summary>Qwen4's stage-local expert decisions. Forecast and load keep the same layer and cache boundaries.</summary>
internal sealed record Qwen4StagePlacement(IReadOnlyList<LlmStagePlan> Ranges, bool[] Offloaded, long[] ExpertBudgets,
    long[] Dense, long[] Experts, long Head)
{
    /// <summary>Uses the executor's per-layer KV and recurrent marks in addition to the projection sizes.</summary>
    internal static TextPlacement Select(GgufLoader header, TextPlacementDemand demand, IReadOnlyList<TextPlacementDevice> devices,
        MemoryPolicy policy, TextPlacementMode mode, TextPlacement fallback)
    {
        if (devices.Count < 2 || mode is TextPlacementMode.Gpu or TextPlacementMode.Offload
            || mode == TextPlacementMode.Auto && fallback is { Feasible: true, Mode: TextPlacementMode.Gpu }) return fallback;
        string[] names = [.. devices.Select(static d => d.Device)];
        try
        {
            if (policy.SplitRatios is not null || policy.ExpertCacheRam is not null || policy.ExpertCacheVram is not null
                || policy.PinnedRamLimit is not null)
                throw new NotSupportedException("Qwen4 stages require automatic layer ratios and expert cache sizes.");
            int layers = Qwen4MtpLayout.TrunkLayers(header.Metadata);
            if (layers < devices.Count) throw new NotSupportedException("There are fewer Qwen4 layers than devices.");
            long[] budgets = [.. devices.Select(d => Budget(d, policy))];
            if (budgets.Any(static b => b <= 0))
                throw new NotSupportedException("A Qwen4 stage has no VRAM left after the device reserve.");
            (IReadOnlyList<LlmStagePlan> ranges, bool[] offloaded, long[] cache, long[] dense, long[] experts, long head) =
                TextService.PlanQwen4SplitFor(header, layers, names, budgets, demand.ContextTokens);
            bool spill = offloaded.Any(static b => b);
            if (spill && (!policy.AllowsCpuOffload || !policy.AllowsCpuCompute || !policy.AllowsStorage || !demand.ExpertsHostRunnable))
                throw new NotSupportedException($"The Qwen4 split requires mapped CPU expert misses. {demand.ExpertsHostReason}");
            string[] lines = TextService.Qwen4StageLines(ranges, offloaded, cache, budgets, dense, experts, head,
                out long caches, out _);
            long[] kv = TextService.Qwen4KvSplit(header.Descriptors.Values, layers,
                TextService.Qwen4AttentionReserveBytes(header.Metadata, demand.ContextTokens), TextService.Qwen4StateMarkBytes(header.Metadata));
            List<TextDeviceBudget> costs = [];
            for (int i = 0; i < ranges.Count; i++)
            {
                LlmStagePlan stage = ranges[i];
                // Space outside the policy limit is unavailable, not a reservation of this model.
                long capacity = Math.Min(devices[i].FreeBytes, policy.VramLimitBytes ?? long.MaxValue);
                long reserve = capacity - budgets[i] + TextService.Qwen4PlanSlackBytes;
                long bytes = reserve + (i == ranges.Count - 1 ? head : 0);
                if (offloaded[i]) bytes += Math.Max(1, TextService.StableExpertBudget(cache[i]));
                for (int l = stage.StartLayer; l < stage.EndLayer; l++)
                    bytes = checked(bytes + kv[l] + dense[l] + (offloaded[i] ? 0 : experts[l]));
                if (bytes > capacity)
                    throw new NotSupportedException($"Qwen4 stage {stage.Device} needs {bytes - capacity:N0} more bytes.");
                costs.Add(new(stage.Device, bytes, capacity, reserve));
            }
            return new TextPlacement(TextPlacementMode.Split, true, names, caches, costs.Sum(static c => c.RequiredBytes),
                costs.Sum(static c => c.AvailableBytes), string.Join(". ", lines))
            {
                Stages = ranges, DeviceBudgets = costs, ContextTokens = demand.ContextTokens, CpuExperts = spill, StorageBacked = spill,
                Qwen4Stages = new(ranges, offloaded, cache, dense, experts, head),
            };
        }
        catch (NotSupportedException error)
        {
            return mode == TextPlacementMode.Auto && fallback is { Feasible: true, Mode: TextPlacementMode.Offload }
                ? fallback with { Reason = $"{fallback.Reason} Split unavailable. {error.Message}" }
                : new TextPlacement(TextPlacementMode.Split, false, names, 0, 0, devices.Sum(static d => d.FreeBytes), error.Message);
        }
    }

    private static long Budget(TextPlacementDevice device, MemoryPolicy policy)
    {
        long free = Math.Min(device.FreeBytes, policy.VramLimitBytes ?? long.MaxValue);
        long usable = LlmPlacement.DeviceBudget(free, device.TotalBytes, allWeights: true);
        long reserve = Math.Max(0, (policy.VramReserveBytes ?? 0) - TextService.Qwen4PlanSlackBytes);
        return Math.Min(usable, Math.Max(0, free - reserve));
    }
}
