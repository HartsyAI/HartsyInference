using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Tensors;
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
    private TextPlacement? TransformerRunPlan(TextDeviceSlot slot, TextRequest request, bool preview = false,
        CancellationToken cancel = default)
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
        void ReadDevice(int i)
        {
            IBackend stage = slot.Placement?.Stages[i].Backend ?? slot.Backend;
            DeviceMemoryUsage live = stage.GetDeviceMemoryUsage();
            usage[i] = live with { FreeBytes = MemoryDeviceInventory.ConstrainFree(stage, live.FreeBytes) };
            free[i] = MemoryReservation.Available(loaded.Devices[i], UsableDeviceBytes(usage[i]));
        }
        for (int i = 0; i < free.Length; i++) ReadDevice(i);
        long growth = 0;
        if (slot.ExpertOffloads.FirstOrDefault()?.CacheBase is { } cache)
            growth = Math.Max(0, cache.BudgetBytes - cache.ResidentBytes);
        long copies = loaded.Mode == TextPlacementMode.Offload && slot.Backend.StreamingCache is CudaStreamingWeightCache streaming
            ? streaming.HostCopyBytesHeld : 0;
        TextPlacement Assess(TextPlacement plan) =>
            ForecastTransformerRun(plan, request, prompt, EngineKnobs.TextContextTokens.Value, free,
                MemoryReservation.Available("commit", HostMemoryInfo.AvailableCommitBytes()), growth, slot.RetainedKvBytes,
                MemoryReservation.Available("host", HostMemoryInfo.LoadRoomBytes()), copies, assumed, usage,
                EngineKnobs.PrefixCacheHeadroomTokens.Value, EngineKnobs.PrefixCacheMaxBytes.Value);

        TextPlacement result = Assess(loaded);
        if (!CanTrimProjectionSplits(slot, request, result) || slot.Backend is not CudaBackend backend
            || backend.DeviceKey != loaded.DeviceKey || DeploymentUses(loaded.DeviceKey)) return result;

        (List<Tensor> splits, long bytes) = ResidentProjectionSplits(model.Transformer.EnumerateWeights, backend.WeightDeviceBytes);
        DeviceMemoryUsage before = usage[0];
        if (WithoutProjectionSplits(loaded, before, bytes) is not { } trim) return result;
        TextPlacement smaller = trim.Plan;
        usage[0] = trim.Provisional;
        free[0] = MemoryReservation.Available(loaded.DeviceKey, UsableDeviceBytes(usage[0]));
        TextPlacement candidate = Assess(smaller);
        if (!candidate.Feasible) return result;
        if (preview)
            return candidate with
            {
                ReplaceableDeviceBytes = bytes,
                Reason = $"{candidate.Reason} Requires releasing {MemoryReservation.Size(bytes)} of redundant GPU projections.",
            };

        // The caller holds the device gate and slot lock. Only the fresh probe can authorize the run.
        cancel.ThrowIfCancellationRequested();
        backend.Sync();
        cancel.ThrowIfCancellationRequested();
        backend.FreeWeights(splits);
        slot.AutomaticProjectionSplits = false;
        slot.PreloadRedundantWeightSplitsApplied = false;
        slot.PlannedPlacement = smaller;
        backend.Sync();
        ReadDevice(0);
        long released = Math.Max(0, before.WeightBytes - usage[0].WeightBytes);
        Logs.Info($"[TextService] Reclaimed {MemoryReservation.Size(released)} from redundant GPU projections on {loaded.DeviceKey}.");
        return Assess(smaller);
    }

    /// <summary>Keep explicit preload, placement and retention choices on both the load and the warm request.</summary>
    internal static bool AllowsProjectionTrim(TextRequest request) =>
        request.PreloadRedundantWeightSplits is null && request.AlwaysFreeMemory != false
        && request.Memory is not ({ Retention: "keep" } or { AllowFallback: false } or { SplitMode: not null } or { SplitRatios: not null })
        && TextPlacementModes.Parse(request.Placement ?? request.Memory?.Mode ?? EngineKnobs.TextPlacement.Value) == TextPlacementMode.Auto;

    /// <summary>Only a live shortfall on an idle, unpinned dense CUDA slot can trigger a release.</summary>
    internal static bool CanTrimProjectionSplits(TextDeviceSlot slot, TextRequest request, TextPlacement run) =>
        !run.Feasible && !run.TelemetryMissing && !run.AssumedContext && run.RequiredBytes > run.AvailableBytes
        && run is { Mode: TextPlacementMode.Gpu, Devices.Count: 1, DeviceBudgets.Count: 1, Stages: null }
        && run.Transformer is { ExpertWindow.TotalBytes: 0 }
        && slot.Lock.CurrentCount == 0 && !slot.HasLeases && !slot.KeepUntilUnload && slot.AutomaticProjectionSplits
        && slot.PreloadRedundantWeightSplitsApplied == true && slot.Scheduler is null && slot.SchedulerPool is null
        && slot.Placement is null && slot.ExtraStageBackends is null && slot.ExpertOffloads.Count == 0
        && slot.VisionPath is null && AllowsProjectionTrim(request);

    /// <summary>Use the loader's identity sets. Partial QK and aliases used elsewhere stay in the mandatory set.</summary>
    internal static (List<Tensor> Weights, long Bytes) ResidentProjectionSplits(Func<bool, IEnumerable<Tensor>> enumerate,
        Func<Tensor, long> deviceBytes)
    {
        HashSet<Tensor> seen = new(enumerate(false), ReferenceEqualityComparer.Instance);
        List<Tensor> splits = [];
        long bytes = 0;
        foreach (Tensor weight in enumerate(true))
        {
            if (!seen.Add(weight) || weight.LowRankAdjunct is not null) continue;
            long resident = deviceBytes(weight);
            if (resident <= 0 || resident != Tensor.ComputeByteSize(weight.Shape, weight.DType)) continue;
            splits.Add(weight);
            bytes = checked(bytes + resident);
        }
        return (splits, bytes);
    }

    /// <summary>Project a release without changing the slot or crediting Windows commit before the live recheck.</summary>
    internal static (TextPlacement Plan, DeviceMemoryUsage Provisional)? WithoutProjectionSplits(
        TextPlacement loaded, DeviceMemoryUsage before, long bytes)
    {
        if (bytes <= 0 || before.FreeBytes < 0 || bytes > before.WeightBytes || bytes > loaded.RequiredBytes
            || loaded.DeviceBudgets is not [TextDeviceBudget stage] || loaded.Transformer is not { } profile) return null;
        long work = profile.StageBytes(loaded, 0, profile.PlannedRows, profile.PlannedPrefill, profile.PlannedRetentionCopyBytes);
        if (bytes > stage.RequiredBytes - work - stage.ReserveBytes - stage.WeightCastBytes - stage.ExtraCastWorkspaceBytes)
            return null;
        TextPlacement smaller = loaded with
        {
            RequiredBytes = loaded.RequiredBytes - bytes,
            DeviceBudgets = [stage with { RequiredBytes = stage.RequiredBytes - bytes }],
            CommitBytes = loaded.CommitAvailableBytes.HasValue ? Math.Max(0, loaded.CommitBytes - bytes) : loaded.CommitBytes,
            ReplaceableDeviceBytes = 0,
            Reason = $"Released {MemoryReservation.Size(bytes)} of redundant GPU projections on {loaded.DeviceKey}.",
        };
        return (smaller, before with { FreeBytes = checked(before.FreeBytes + bytes), WeightBytes = before.WeightBytes - bytes });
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
