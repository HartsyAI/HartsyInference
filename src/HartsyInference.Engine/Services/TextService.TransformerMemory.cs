using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.LLM.Generation;

namespace HartsyInference.Engine.Services;

public sealed partial class TextService
{
    /// <summary>The active fixed-cache pipeline can serve a different context from the request that loaded its weights.</summary>
    private static TextPlacement? TransformerRunPlan(TextDeviceSlot slot, TextRequest request)
    {
        if (slot.PlannedPlacement is not { Transformer: not null } loaded || slot.Model is not { } model || slot.Backend is null)
            return null;
        if (LastImage(request) is not null || slot.Scheduler is not null && ScheduledRouteAllowed(request, false))
            return null;
        if (request.RawTokenIds is null && request.Messages.Count == 0)
            return loaded with { AssumedContext = true, Reason = $"Already loaded. Default context. {loaded.Reason}" };

        request = TextSamplingDefaults.WithDefaultThinking(request, model.Architecture);
        int prompt;
        if (request.RawTokenIds is { } ids) prompt = ids.Count;
        else
        {
            bool raw = NeedsRawCompletion(model.Template, model.Tokenizer);
            GenerationRequest generation = BuildRequest(request, raw, model.Tokenizer,
                ShouldInjectToolPrompt(request, raw, model.Template), model.Architecture);
            prompt = PromptBuilder.BuildPromptIds(generation, model.Tokenizer, model.Template).Length;
        }
        long?[] free = new long?[loaded.Devices.Count];
        for (int i = 0; i < free.Length; i++)
        {
            IBackend backend = slot.Placement?.Stages[i].Backend ?? slot.Backend;
            free[i] = MemoryReservation.Available(loaded.Devices[i], AdmissionRoom(backend, loaded));
        }
        long growth = 0;
        if (slot.ExpertOffloads.FirstOrDefault()?.CacheBase is { } cache)
            growth = Math.Max(0, cache.BudgetBytes - cache.ResidentBytes);
        return ForecastTransformerRun(loaded, request, prompt, EngineKnobs.TextContextTokens.Value, free,
            MemoryReservation.Available("commit", HostMemoryInfo.AvailableCommitBytes()), growth, slot.PrefixCache?.BytesUsed ?? 0,
            MemoryReservation.Available("host", HostMemoryInfo.LoadRoomBytes()));
    }

    /// <summary>Assume a fresh cache without checking out a tenant's retained prefix. Existing caches already affect free readings.</summary>
    internal static TextPlacement ForecastTransformerRun(TextPlacement loaded, TextRequest request, int prompt, int configured,
        IReadOnlyList<long?> free, long? commit, long expertGrowth = 0, long retainedBytes = 0, long? host = null)
    {
        TransformerContext profile = loaded.Transformer ?? throw new ArgumentException("Missing transformer profile.", nameof(loaded));
        MemoryPolicy policy = request.Memory ?? new MemoryPolicy();
        int rows = TransformerContext.Capacity(request, prompt, profile.Limit, configured);
        long reserve = Math.Max(policy.VramReserveBytes ?? 0, TextPlacementPlanner.ReserveBytes);
        long scratch = checked(profile.PrefillPerToken * Math.Max(1, prompt));
        List<TextDeviceBudget> costs = [];
        long committed = 0;
        string? reason = null;
        bool unknown = false;
        checked
        {
            for (int i = 0; i < loaded.Devices.Count; i++)
            {
                string key = loaded.Devices[i];
                long run = profile.StageBytes(loaded, i, rows, scratch);
                long before = profile.StageBytes(loaded, i, profile.PlannedRows, profile.PlannedPrefill);
                long fixedBytes = Math.Max(0, loaded.DeviceBudgets![i].RequiredBytes - before - TextPlacementPlanner.ReserveBytes);
                long incremental = run + reserve + expertGrowth;
                long held = retainedBytes;
                if (loaded.Stages is { } stages)
                    held = (retainedBytes + profile.Layers - 1) / profile.Layers * (stages[i].EndLayer - stages[i].StartLayer);
                long total = fixedBytes + run + reserve + held;
                committed += run + expertGrowth;
                costs.Add(new TextDeviceBudget(key, incremental, free[i] ?? 0, reserve));
                if (policy.VramLimitBytes is long cap && total > cap)
                    reason ??= $"Prefill on {key} needs {Size(total)} including resident weights. Raise the VRAM limit by {Size(total - cap)}.";
                else if (free[i] is not long available)
                {
                    unknown = true;
                    reason ??= $"Missing a live memory reading for {key}.";
                }
                else if (incremental > available)
                    reason ??= $"Prefill on {key} needs {Size(incremental)}. {Size(available)} available. Free {Size(incremental - available)}.";
            }
        }
        if (commit is long room && committed > room)
            reason ??= $"Prefill needs {Size(committed)} of host commit. {Size(room)} available. Free {Size(committed - room)}.";
        long hostReserve = policy.RamReserveBytes ?? 0;
        if (hostReserve > 0 && host is null)
        {
            unknown = true;
            reason ??= "Missing a live host memory reading for the RAM reserve.";
        }
        if (host is long ram && hostReserve > ram)
            reason ??= $"The RAM reserve needs {Size(hostReserve)}. {Size(ram)} available. Free {Size(hostReserve - ram)}.";
        TextDeviceBudget worst = costs.MaxBy(static c => c.RequiredBytes - c.AvailableBytes)!;
        return loaded with
        {
            Feasible = reason is null, TelemetryMissing = unknown, ContextTokens = rows, PromptTokens = prompt,
            MaxNewTokens = request.ForcedTokenIds?.Count ?? request.MaxTokens, AssumedContext = false,
            RequiredBytes = worst.RequiredBytes, AvailableBytes = worst.AvailableBytes, DeviceBudgets = costs,
            HostRequiredBytes = hostReserve, HostAvailableBytes = host, HostPeakPhase = "prefill",
            CommitBytes = commit.HasValue ? committed : 0, CommitAvailableBytes = commit,
            Reason = reason ?? $"Already loaded. Prefill and a {rows:N0}-row KV cache fit on {loaded.DeviceKey}.",
        };

        static string Size(long bytes) => bytes < 1L << 20 ? $"{bytes:N0} B" : $"{bytes / 1048576.0:N2} MiB";
    }
}
