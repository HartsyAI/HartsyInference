using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Cuda;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.LLM.Generation;
using HartsyInference.LLM.Multimodal;

namespace HartsyInference.Engine.Services;

public sealed partial class TextService
{
    /// <summary>A template can render tool schemas into the system turn even with no messages.</summary>
    internal static bool HasPromptInput(TextRequest request) =>
        request.RawTokenIds is not null || request.Messages.Count != 0 || !string.IsNullOrEmpty(request.SystemPrompt)
        || request.Tools is { Count: > 0 };

    /// <summary>A load-only placeholder has neither prompt input nor an explicit sequence budget.</summary>
    internal static bool HasTransformerWork(TextRequest request) =>
        HasPromptInput(request) || request.HasMaxTokens || request.PrefixCacheCapacityHint.HasValue || request.ForcedTokenIds is not null;

    /// <summary>Keep the optional host cache within the RAM and commit left over by generic GGUF load admission.</summary>
    internal static long TransformerCopyBudget(TextPlacement plan, long configured)
    {
        long cap = Math.Min(configured, plan.ExpertHostBudgetBytes ?? long.MaxValue);
        if (plan.HostAvailableBytes is long host && plan.HostRequiredBytes is long used)
            cap = Math.Min(cap, Math.Max(0, host - used));
        if (plan.CommitAvailableBytes is long commit)
            cap = Math.Min(cap, Math.Max(0, commit - plan.CommitBytes));
        return cap;
    }

    /// <summary>The active fixed-cache pipeline can serve a different context from the request that loaded its weights.</summary>
    private static TextPlacement? TransformerRunPlan(TextDeviceSlot slot, TextRequest request, bool preview = false)
    {
        if (slot.PlannedPlacement is not { Transformer: not null } loaded || slot.Model is not { } model || slot.Backend is null)
            return null;
        ImageData? image = LastImage(request);
        if (image is not null && loaded.CpuTransformer?.MappedQ4K != true
            || slot.Scheduler is not null && ScheduledRouteAllowed(request, false))
            return null;
        bool assumed = preview && !HasTransformerWork(request);
        CpuTransformerAdmission.VisionDemand? vision = null;
        if (image is not null)
        {
            if (slot.SpliceVision is not MuseGlimmerVisionEncoder encoder)
                throw new NotSupportedException("The loaded Muse Glimmer model has no usable vision sidecar.");
            vision = CpuTransformerAdmission.MeasureVision(encoder, image, request, model.Tokenizer, model.Template,
                loaded.Transformer.Value.Limit);
        }
        request = TextSamplingDefaults.WithDefaultThinking(request, model.Architecture);
        int prompt;
        if (vision is { } imageDemand) prompt = imageDemand.PromptTokens;
        else if (assumed) prompt = 0;
        else if (request.RawTokenIds is { } ids) prompt = ids.Count;
        else
        {
            bool raw = NeedsRawCompletion(model.Template, model.Tokenizer);
            GenerationRequest generation = BuildRequest(request, raw, model.Tokenizer,
                ShouldInjectToolPrompt(request, raw, model.Template), model.Architecture);
            prompt = PromptBuilder.BuildPromptIds(generation, model.Tokenizer, model.Template).Length;
        }
        if (loaded.CpuTransformer is not null)
            return CpuTransformerAdmission.Forecast(loaded, request, prompt, EngineKnobs.TextContextTokens.Value,
                MemoryReservation.Available("host", HostMemoryInfo.LoadRoomBytes()),
                MemoryReservation.Available("commit", HostMemoryInfo.AvailableCommitBytes()), slot.RetainedKvBytes, assumed,
                EngineKnobs.PrefixCacheHeadroomTokens.Value, EngineKnobs.PrefixCacheMaxBytes.Value, vision);
        long?[] free = new long?[loaded.Devices.Count];
        DeviceMemoryUsage[] usage = new DeviceMemoryUsage[free.Length];
        for (int i = 0; i < free.Length; i++)
        {
            IBackend backend = slot.Placement?.Stages[i].Backend ?? slot.Backend;
            usage[i] = backend.GetDeviceMemoryUsage();
            long physical = MemoryDeviceInventory.ConstrainFree(backend, usage[i].FreeBytes);
            free[i] = MemoryReservation.Available(loaded.Devices[i], UsableDeviceBytes(usage[i] with { FreeBytes = physical }));
        }
        long growth = 0;
        if (slot.ExpertOffloads.FirstOrDefault()?.CacheBase is { } cache)
            growth = Math.Max(0, cache.BudgetBytes - cache.ResidentBytes);
        long copies = loaded.Mode == TextPlacementMode.Offload && slot.Backend.StreamingCache is CudaStreamingWeightCache streaming
            ? streaming.HostCopyBytesHeld : 0;
        return ForecastTransformerRun(loaded, request, prompt, EngineKnobs.TextContextTokens.Value, free,
            MemoryReservation.Available("commit", HostMemoryInfo.AvailableCommitBytes()), growth, slot.RetainedKvBytes,
            MemoryReservation.Available("host", HostMemoryInfo.LoadRoomBytes()), copies, assumed, usage,
            EngineKnobs.PrefixCacheHeadroomTokens.Value, EngineKnobs.PrefixCacheMaxBytes.Value);
    }

    /// <summary>Assume a fresh cache without checking out a tenant's retained prefix. Existing caches already affect free readings.</summary>
    internal static TextPlacement ForecastTransformerRun(TextPlacement loaded, TextRequest request, int prompt, int configured,
        IReadOnlyList<long?> free, long? commit, long expertGrowth = 0, long retainedBytes = 0, long? host = null,
        long copiesHeld = 0, bool assumed = false, IReadOnlyList<DeviceMemoryUsage>? usage = null,
        int prefixHeadroom = 0, long prefixLimit = 0)
    {
        TransformerContext profile = loaded.Transformer ?? throw new ArgumentException("Missing transformer profile.", nameof(loaded));
        MemoryPolicy policy = request.Memory ?? new MemoryPolicy();
        int rows = assumed ? profile.PlannedRows : TransformerContext.Capacity(request, prompt, profile.Limit, configured);
        long reserve = Math.Max(policy.VramReserveBytes ?? 0, TextPlacementPlanner.ReserveBytes);
        long scratch = assumed ? profile.PlannedPrefill : checked(profile.PrefillPerToken * Math.Max(1, prompt)
            + profile.ExpertWindow.GroupedWorkspace(prompt));
        long upload = loaded.Mode == TextPlacementMode.Offload
            ? profile.ExpertWindow.UploadBytes(assumed ? rows : Math.Max(1, prompt), loaded.CpuExperts, loaded.ExpertBudgetBytes) : 0;
        long retention = assumed ? profile.PlannedRetentionCopyBytes
            : profile.RetentionCopyBytes(request, rows, prompt, prefixHeadroom, prefixLimit, retainedBytes);
        List<TextDeviceBudget> costs = [];
        // The load estimate includes its original reserve. Replace it with the current reserve and charge
        // the complete copy cache against a cap, but only its unfilled portion against live readings.
        long copyGrowth = Math.Max(0, (loaded.ExpertHostBudgetBytes ?? 0) - copiesHeld);
        long hostNeed = checked((policy.RamReserveBytes ?? 0) + copyGrowth);
        long committed = copyGrowth;
        string? reason = null;
        bool unknown = false;
        checked
        {
            for (int i = 0; i < loaded.Devices.Count; i++)
            {
                string key = loaded.Devices[i];
                long run = profile.StageBytes(loaded, i, rows, scratch + upload, retention);
                string phase = retention > 0 && run > profile.StageBytes(loaded, i, rows, scratch + upload)
                    ? "Prefix retention" : "Prefill";
                long before = profile.StageBytes(loaded, i, profile.PlannedRows, profile.PlannedPrefill,
                    profile.PlannedRetentionCopyBytes) + loaded.ExpertUploadBytes;
                TextDeviceBudget stage = loaded.DeviceBudgets![i];
                long casts = Math.Max(0, usage?[i].WeightCastBytes ?? 0);
                long pending = loaded.CacheWeightCasts == true ? Math.Max(0, stage.WeightCastBytes - casts) : 0;
                long workspace = stage.ExtraCastWorkspaceBytes;
                long fixedBytes = Math.Max(0, stage.RequiredBytes - before - TextPlacementPlanner.ReserveBytes - workspace);
                // A later prefill can lazily promote more weights than the first. Include actual resident
                // bytes when higher, without charging already cached casts twice against live free memory.
                fixedBytes = Math.Max(fixedBytes, (usage?[i].WeightBytes ?? 0) + pending);
                long incremental = run + reserve + expertGrowth + pending + workspace;
                long held = retainedBytes;
                if (loaded.Stages is { } stages)
                    held = (retainedBytes + profile.Layers - 1) / profile.Layers * (stages[i].EndLayer - stages[i].StartLayer);
                long total = fixedBytes + run + reserve + held + workspace;
                committed += run + expertGrowth + pending + workspace;
                costs.Add(stage with { RequiredBytes = incremental, AvailableBytes = free[i] ?? 0, ReserveBytes = reserve });
                if (policy.VramLimitBytes is long cap && total > cap)
                    reason ??= $"{phase} on {key} needs {Size(total)} including resident weights. Raise the VRAM limit by {Size(total - cap)}.";
                else if (free[i] is not long available)
                {
                    unknown = true;
                    reason ??= $"Missing a live memory reading for {key}.";
                }
                else if (incremental > available)
                    reason ??= $"{phase} on {key} needs {Size(incremental)}. {Size(available)} available. Free {Size(incremental - available)}.";
            }
        }
        committed -= StageRetention.DisjointBytes(loaded, profile.Layers, checked(scratch + upload), retention);
        if (commit is long room && committed > room)
            reason ??= $"Text execution needs {Size(committed)} of host commit. {Size(room)} available. Free {Size(committed - room)}.";
        if (policy.RamLimitBytes is long limit)
        {
            if (loaded.HostRequiredBytes is long cold)
            {
                long resident = Math.Max(0, cold - (loaded.AdmissionPolicy?.RamReserveBytes ?? 0));
                long total = checked(resident + copiesHeld + hostNeed);
                if (total > limit)
                    reason ??= $"Prefill needs {Size(total)} including resident host weights. Raise the RAM limit by {Size(total - limit)}.";
            }
            else
            {
                unknown = true;
                reason ??= "Cannot check the RAM limit without a host weight estimate.";
            }
        }
        if (hostNeed > 0 && host is null)
        {
            unknown = true;
            reason ??= "Missing a live host memory reading for the RAM reserve and expert copies.";
        }
        if (host is long ram && hostNeed > ram)
            reason ??= $"Prefill needs {Size(hostNeed)} of host RAM. {Size(ram)} available. Free {Size(hostNeed - ram)}.";
        if (reason is not null && !unknown && request.CacheWeightCasts is null && loaded.AutoCastWorkspace.HasValue
            && usage is not null && usage.All(static d => d.WeightCastBytes >= 0))
        {
            TextPlacement smaller = StopCastGrowth(loaded, i => usage[i].WeightCastBytes);
            TextPlacement retry = ForecastTransformerRun(smaller, request, prompt, configured, free, commit, expertGrowth,
                retainedBytes, host, copiesHeld, assumed, usage, prefixHeadroom, prefixLimit);
            if (retry.Feasible) return retry with { Reason = $"{retry.Reason} {smaller.Reason}" };
        }
        TextDeviceBudget worst = costs.MaxBy(static c => c.RequiredBytes - c.AvailableBytes)!;
        return loaded with
        {
            Feasible = reason is null, TelemetryMissing = unknown, ContextTokens = rows, PromptTokens = assumed ? null : prompt,
            MaxNewTokens = assumed ? null : request.ForcedTokenIds?.Count ?? request.MaxTokens, AssumedContext = assumed,
            RequiredBytes = worst.RequiredBytes, AvailableBytes = worst.AvailableBytes, DeviceBudgets = costs,
            ExpertUploadBytes = upload,
            HostRequiredBytes = hostNeed, HostAvailableBytes = host, HostPeakPhase = "prefill",
            CommitBytes = commit.HasValue ? committed : 0, CommitAvailableBytes = commit,
            Reason = reason ?? (assumed ? $"Already loaded. Assumed {rows:N0} KV rows on {loaded.DeviceKey}."
                : $"Already loaded. Prefill and a {rows:N0}-row KV cache fit on {loaded.DeviceKey}."),
        };

        static string Size(long bytes) => bytes < 1L << 20 ? $"{bytes:N0} B" : $"{bytes / 1048576.0:N2} MiB";
    }
}
