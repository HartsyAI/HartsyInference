using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.LLM.ChatTemplates;
using HartsyInference.LLM.Generation;
using HartsyInference.LLM.GlmLoop;
using HartsyInference.LLM.Hy4Flash;
using HartsyInference.LLM.Ling33Flash;
using HartsyInference.LLM.Models.Mistral5;
using HartsyInference.LLM.Multimodal;
using HartsyInference.ModelAssets.Tokenizers;
using HartsyInference.LLM.Ssm;
using HartsyInference.LLM.Qwen4;
using HartsyInference.LLM.Transformer;

namespace HartsyInference.Engine.Services;

public sealed partial class TextService
{
    /// <summary>Preview an existing slot without touching its state or waiting behind the active generation.</summary>
    internal TextPlacement PreviewLoaded(LoadedModelPlacement loaded, TextRequest request) =>
        PreviewLoadedCore(loaded, request) with { AutoCandidates = request.AutoCandidates };

    /// <summary>The attached cache decides prefetch support. The current prompt, policy and live room
    /// determine the cost even when the request cannot run. Never substitute a different cold placement.</summary>
    internal TextPlacement? PreviewWarmPrefetchRefusal(LoadedModelPlacement loaded, TextRequest request) =>
        request.Memory?.Prefetch == "on" ? WarmPrefetchRefusal(loaded, request, PreviewLoadedCore) : null;

    internal static TextPlacement? WarmPrefetchRefusal(LoadedModelPlacement loaded, TextRequest request,
        Func<LoadedModelPlacement, TextRequest, bool, TextPlacement> preview)
    {
        TextPlacement rejected = ExpertOffloadSetup.CheckPrefetch(loaded.Placement, request.Memory, autoCandidate: true);
        if (!rejected.PrefetchRejected) return null;
        TextPlacement current = preview(loaded, request, true);
        if (!current.Feasible && (current.TelemetryMissing || ReferenceEquals(current.DeviceBudgets, loaded.Placement.DeviceBudgets)))
        {
            // Busy slots and early context refusals cannot supply a new budget. Drop the load-time readings.
            return rejected with
            {
                RequiredBytes = 0, AvailableBytes = 0, DeviceBudgets = null, TelemetryMissing = true,
                HostRequiredBytes = null, HostAvailableBytes = null, HostPeakPhase = null,
                CommitBytes = 0, CommitAvailableBytes = null, AutoCandidates = request.AutoCandidates,
                ContextTokens = null, PromptTokens = null, MaxNewTokens = request.MaxTokens, AssumedContext = true,
                Reason = $"{rejected.Reason} {current.Reason}",
            };
        }
        return current with
        {
            Feasible = false, PrefetchRejected = true, Reason = rejected.Reason, AutoCandidates = request.AutoCandidates,
            CanPrefetchExperts = rejected.CanPrefetchExperts, ExpertBudgetBytes = rejected.ExpertBudgetBytes,
        };
    }

    private TextPlacement PreviewLoadedCore(LoadedModelPlacement loaded, TextRequest request, bool requireLive = false)
    {
        TextPlacement plan = loaded.Placement;
        if (!requireLive && plan.Hybrid is null && plan.Transformer is null && !HasQwen4Copies(plan) && plan.Qwen4MappedRun is null
            && request.Memory?.ConstrainsVram != true
            && !(request.CacheWeightCasts.HasValue && plan.Qwen4PrefillBytes > 0))
            return plan with { Reason = $"Already loaded. {plan.Reason}" };
        if (!_slots.TryGetValue(loaded.DeviceKey, out TextDeviceSlot? slot) || !slot.Lock.Wait(0))
            return Unavailable();
        try
        {
            if (!ReferenceEquals(slot.PlannedPlacement, plan)) return Unavailable();
            if (plan.Hybrid is null && plan.Transformer is null)
            {
                List<MemoryClaim> claims = [];
                if (slot.SsmModel is { Model: Qwen4SsmModel model } ssm)
                {
                    plan = ReuseQwen4Casts(slot, plan, request, preview: true);
                    if (!plan.Feasible) return plan;
                    if (requireLive && (!HasTransformerWork(request) || LastImage(request) is not null))
                        return NoProfile();
                    plan = Qwen4RunContext(slot, ssm, model, plan, request, preview: true, claims, requireLive);
                }
                else if (requireLive) return NoProfile();
                if (!plan.Feasible) return plan;
                if (HasQwen4Copies(plan))
                    return Qwen4CopyPlan(slot, plan, request.Memory, claims.Count > 0 ? plan.CommitBytes : 0, out _, out _);
                return plan with { Reason = $"Already loaded. {plan.Reason}" };
            }
            if (plan.Transformer is not null)
            {
                if (slot.HasLeases) return Unavailable();
                if (TransformerRunPlan(slot, request, preview: true) is { } warm)
                    return ConsiderCpuReload(slot, request, warm);
                return plan with
                {
                    Feasible = false, TelemetryMissing = true, Reason = "This route does not use the fixed text cache forecast.",
                };
            }
            return HybridRunPlan(slot, request) ?? Unavailable();
        }
        finally
        {
            slot.Lock.Release();
        }

        TextPlacement NoProfile() => plan with
        {
            Feasible = false, TelemetryMissing = true, Reason = "No current text workload forecast is available.",
        };

        TextPlacement Unavailable() => plan with
        {
            Feasible = false, TelemetryMissing = true, Reason = "The loaded model is busy or changed. Retry the forecast when it is idle.",
        };
    }

    /// <summary>The slot lock and device gate are held. The load reservation has ended and weights already affect live free readings.</summary>
    private MemoryReservation? ReserveTextRun(TextDeviceSlot slot, ModelSpec spec, TextRequest request, CancellationToken cancel)
    {
        if (slot.HostReference is Mistral5TextModel mistral)
        {
            MemoryPolicy limits = request.Memory ?? MemoryPolicy.Resolve(_engine.MemoryPolicy, null);
            ImageData? image = Mistral5Image(request);
            long media = image is null ? 0 : mistral.EstimateVisionBytes(image.Width, image.Height);
            return ReserveMistral5Host(checked(mistral.ScratchBytes + media), limits, cancel);
        }
        if (slot.HostReference is GlmLoopTextModel glm)
        {
            long budget = GlmLoopHostPlanner.RequireBudget(_engine.Options.Glm54StreamingBudgetBytes);
            MemoryPolicy limits = request.Memory ?? MemoryPolicy.Resolve(_engine.MemoryPolicy, null);
            return GlmLoopHostPlanner.Memory(glm.FoldedBytes).Assess(budget, limits, _engine.HostMemoryProbe, cancel, cached: true)
                .Acquire(_engine.HostMemoryProbe, cancel);
        }
        if (slot.HostReference is Ling33FlashTextModel)
        {
            long budget = Ling33FlashHostPlanner.RequireBudget(_engine.Options.Ling33FlashStreamingBudgetBytes);
            MemoryPolicy limits = request.Memory ?? MemoryPolicy.Resolve(_engine.MemoryPolicy, null);
            return Ling33FlashHostPlanner.Memory.Assess(budget, limits, _engine.HostMemoryProbe, cancel, cached: true)
                .Acquire(_engine.HostMemoryProbe, cancel);
        }
        if (slot.HostReference is Hy4FlashTextModel { StreamingProfile: { } profile })
        {
            long budget = _engine.Options.Hy4FlashStreamingBudgetBytes
                ?? throw new NotSupportedException("Unload Hy4 Flash before changing its streaming mode.");
            MemoryPolicy limits = request.Memory ?? MemoryPolicy.Resolve(_engine.MemoryPolicy, null);
            return Hy4FlashHostPlanner.Assess(slot.LoadedPath!, budget, limits, profile, _engine.HostMemoryProbe, cancel)
                .Acquire(_engine.HostMemoryProbe, cancel);
        }
        if (slot.PlannedPlacement is { } qwen4 && slot.SsmModel is { Model: Qwen4SsmModel model } ssm)
        {
            cancel.ThrowIfCancellationRequested();
            List<MemoryClaim> claims = [];
            TextPlacement run = Qwen4RunContext(slot, ssm, model, qwen4, request, preview: false, claims, cancel: cancel);
            if (!run.Feasible) throw new HartsyInferenceException(run.Reason);
            model.Trunk.HostExpertMissesOnly = request.Memory?.ConstrainsVram == true || qwen4.Qwen4MappedRun is not null;
            if (HasQwen4Copies(qwen4)) return ReserveQwen4Copies(slot, qwen4, request.Memory, claims, cancel);
            return claims.Count == 0 ? null : ReserveQwen4Run(slot, qwen4, run, claims, cancel);
        }
        TextPlacement? plan = HybridRunPlan(slot, request) ?? TransformerRunPlan(slot, request, cancel: cancel);
        if (plan is null) return null;
        if (!plan.Feasible && plan.CpuTransformer is not null)
        {
            plan = ConsiderCpuReload(slot, request, plan);
            if (plan.Feasible)
            {
                cancel.ThrowIfCancellationRequested();
                // Only the cold plan above can have turned the refusal into a fit. Drop provisional
                // credit and use normal load admission with fresh RAM and commit readings exactly once.
                UnloadSlot(slot, reclaim: true);
                LoadInto(slot, "cpu", spec, request, cancel);
                plan = TransformerRunPlan(slot, request)
                    ?? throw new HartsyInferenceException("Cannot verify CPU memory after reloading the model.");
            }
        }
        if (!plan.Feasible) throw new HartsyInferenceException(TextPlacementProbe.IncludeCpuRejection(plan, request.CpuRejection).Reason);
        // The incremental forecast already includes the full requested GPU headroom.
        cancel.ThrowIfCancellationRequested();
        MemoryReservation lease = plan.Devices.Count == 1
            ? ReserveSingle(plan, new MemoryPolicy(), slot.Backend!, cancel)
            : ReserveSplitRun(slot, plan, cancel);
        try
        {
            // The slot lock excludes scheduler work. Leave existing copies resident and visible to
            // telemetry. A preview must never change this flag and a failed lease changes nothing.
            if (plan.CacheWeightCasts == false && slot.PlannedPlacement is { AutoCastWorkspace: not null } loaded)
            {
                TextPlacement smaller = StopCastGrowth(loaded, i => plan.DeviceBudgets![i].WeightCastBytes);
                foreach (IBackend backend in slot.ExtraStageBackends ?? []) backend.CacheWeightCasts = false;
                slot.Backend!.CacheWeightCasts = false;
                slot.CacheWeightCastsApplied = false;
                slot.PlannedPlacement = smaller;
                Logs.Warning($"[TextService] {smaller.Reason}");
            }
            return lease;
        }
        catch
        {
            lease.Dispose();
            throw;
        }
    }

    private static MemoryReservation ReserveSplitRun(TextDeviceSlot slot, TextPlacement plan, CancellationToken cancel)
    {
        List<MemoryClaim> claims =
        [
            new("host", plan.HostRequiredBytes ?? 0, HostMemoryInfo.LoadRoomBytes()),
            new("commit", OperatingSystem.IsWindows() ? plan.CommitBytes : 0, HostMemoryInfo.AvailableCommitBytes()),
        ];
        for (int i = 0; i < plan.Devices.Count; i++)
        {
            TextDeviceBudget stage = plan.DeviceBudgets![i];
            claims.Add(new MemoryClaim(stage.Device, stage.RequiredBytes, AdmissionRoom(slot.Placement!.Stages[i].Backend, plan)));
        }
        return MemoryReservation.Acquire(claims, cancel);
    }

    /// <summary>Replace unallocated cache allowance with scratch for the same layers. Existing casts still
    /// count toward per-device limits. Clearing the fallback prevents a second attempt or a forced override.</summary>
    internal static TextPlacement StopCastGrowth(TextPlacement loaded, Func<int, long> held)
    {
        long workspace = loaded.AutoCastWorkspace ?? throw new InvalidOperationException("Weight cast retention is fixed.");
        TextDeviceBudget[] stages = [.. loaded.DeviceBudgets!.Select((stage, i) =>
        {
            long resident = held(i);
            return stage with
            {
                RequiredBytes = checked(stage.RequiredBytes - stage.WeightCastBytes - stage.ExtraCastWorkspaceBytes + resident + workspace),
                WeightCastBytes = resident,
                ExtraCastWorkspaceBytes = workspace,
            };
        })];
        TextDeviceBudget worst = stages.MaxBy(static stage => stage.RequiredBytes - stage.AvailableBytes)!;
        long saved = loaded.DeviceBudgets!.Sum(static stage => stage.RequiredBytes) - stages.Sum(static stage => stage.RequiredBytes);
        long conversion = loaded.Hybrid is { } hybrid
            ? checked(hybrid.Conversion + (loaded.AdmissionPolicy?.RamReserveBytes ?? (512L << 20))) : 0;
        return loaded with
        {
            CacheWeightCasts = false, AutoCastWorkspace = null, DeviceBudgets = stages,
            RequiredBytes = worst.RequiredBytes, AvailableBytes = worst.AvailableBytes,
            CommitBytes = loaded.CommitAvailableBytes is null ? loaded.CommitBytes : Math.Max(conversion, checked(loaded.CommitBytes - saved)),
            Reason = "Memory is tight. Keep existing GPU weight copies and convert new projections on demand. Prefill may be slower.",
        };
    }

    private static string VisionTail(IChatTemplate template, ILlmTokenizer tokenizer, TextRequest request) =>
        template is JinjaChatTemplate jinja ? jinja.TurnTailAfterUser(tokenizer, request.EnableThinking) : Qwen35VlGenerator.DefaultTurnTail;

    internal static int VisionPromptLength(IChatTemplate template, ILlmTokenizer tokenizer, TextRequest request,
        ImageData image, Qwen3VlMemory? vision)
    {
        if (vision is not { } tower)
            throw new NotSupportedException("Qwen35 image input needs a compatible Qwen3-VL mmproj sidecar.");
        (int[] before, int[] after) = Qwen35VlGenerator.PromptParts(tokenizer, VisionQuestion(request), VisionTail(template, tokenizer, request));
        return checked(before.Length + tower.Project(image.Width, image.Height).Tokens + after.Length);
    }

    /// <summary>Idle pool pages are immediately reusable on this device. Never count the pages already in use.</summary>
    internal static long? UsableDeviceBytes(DeviceMemoryUsage usage) =>
        usage.AvailableBytes < 0 ? null : Math.Min(usage.AvailableBytes, usage.TotalBytes);

    /// <summary>Count only materialized K/V storage. A lazy cache or a device-only resize owns no host rows.</summary>
    internal static long OwnedKvHostBytes(FixedKvCache cache)
    {
        long bytes = 0;
        for (int i = 0; i < cache.NumLayers; i++)
            bytes = checked(bytes + cache.KeyPrefix(i).OwnedHostBytes + cache.ValuePrefix(i).OwnedHostBytes);
        return bytes;
    }

    internal static bool HybridKvChanged(TextPlacement plan, bool supportsF16KvCache, bool? preference) =>
        (plan.KvCacheType == nameof(DType.F16)) != Qwen35Model.UseF16KvCache(supportsF16KvCache,
            plan.PromptTokens ?? 0, Qwen35Model.MaxAttnSeqLen, preference);

    private static TextPlacement? HybridRunPlan(TextDeviceSlot slot, TextRequest request)
    {
        if (slot.PlannedPlacement is not { Hybrid: not null } loaded || slot.SsmModel is not { Model: Qwen35Model model } ssm
            || slot.Backend is not IBackend backend) return null;
        bool assumed = !HasPromptInput(request);
        int prompt = request.RawTokenIds?.Count ?? 0;
        ImageData? image = LastImage(request);
        HybridMemoryProfile facts = loaded.Hybrid.Value;
        if (image is not null)
            prompt = VisionPromptLength(ssm.Template, ssm.Tokenizer, request, image, facts.Vision);
        else if (!assumed && request.RawTokenIds is null)
        {
            bool raw = NeedsRawCompletion(ssm.Template, ssm.Tokenizer);
            GenerationRequest generation = BuildRequest(request, raw, ssm.Tokenizer,
                ShouldInjectToolPrompt(request, raw, ssm.Template), ssm.Architecture);
            prompt = PromptBuilder.BuildPromptIds(generation, ssm.Tokenizer, ssm.Template).Length;
        }
        loaded = loaded with
        {
            Hybrid = facts with
            {
                TowerDevice = image is null ? 0 : facts.Vision!.Value.Weights,
                TowerWorkspace = image is null ? 0 : facts.Vision!.Value.Project(image.Width, image.Height).Workspace,
            },
        };
        int limit = Math.Max(model.BuiltContext, model.ContextLimit);
        if (ContextSetByUser && (long)prompt + Math.Max(0, request.MaxTokens) + 8 > PlannedContextTokens(request))
            return loaded with { Feasible = false, Reason = $"Prompt and reply exceed the configured {PlannedContextTokens(request):N0} tokens." };
        // An explicit context constrains the request. It does not change the alignment of the actual cache allocation.
        bool f16 = Qwen35Model.UseF16KvCache(backend.SupportsF16KvCache, prompt, model.BuiltContext, EngineKnobs.TextKvF16.Value);
        long? free = null;
        long castsHeld = 0;
        if (!backend.Device.IsCpu)
        {
            DeviceMemoryUsage usage = backend.GetDeviceMemoryUsage();
            castsHeld = Math.Max(0, usage.WeightCastBytes);
            usage = usage with { FreeBytes = MemoryDeviceInventory.ConstrainFree(backend, usage.FreeBytes) };
            free = MemoryReservation.Available(backend.DeviceKey, UsableDeviceBytes(usage));
            Logs.Debug($"[Memory] Hybrid request on {backend.DeviceKey}. {usage.Describe()}. Forecast weights {facts.DeviceWeights:N0} B.");
        }
        HybridExpertUsage? experts = null;
        if (loaded.Mode == TextPlacementMode.Offload && slot.ExpertOffloads.FirstOrDefault()?.CacheBase is CudaExpertCache cache
            && backend.StreamingCache is CudaStreamingWeightCache streaming)
        {
            experts = new HybridExpertUsage(cache.BudgetBytes, cache.ResidentBytes, cache.HostCopyCapBytes, streaming.HostCopyBytesHeld);
        }
        TextPlacement forecast = ForecastHybridRun(loaded, request.Memory ?? new MemoryPolicy(), prompt, request.MaxTokens,
            model.BuiltContext, limit, model.ContextCapacity, model.KvStorageDType == DType.F16, model.CurrentPosition > 0, f16,
            MemoryReservation.Available("host", HostMemoryInfo.LoadRoomBytes()),
            MemoryReservation.Available("commit", HostMemoryInfo.AvailableCommitBytes()), free, experts, castsHeld, request.CacheWeightCasts,
            OwnedKvHostBytes(model.ContextCache), model.RecurrentMirrors().Sum(static tensor => tensor.OwnedHostBytes));
        forecast = TextPlacementProbe.WithVulkanTelemetry(forecast, loaded.DeviceBudgetEstimated);
        return assumed ? forecast with { AssumedContext = true, PromptTokens = null, Reason = $"{forecast.Reason} Prompt length is unknown." } : forecast;
    }

    /// <summary>Expert cache limits and actual occupancy while the slot is idle, just before a request.</summary>
    internal readonly record struct HybridExpertUsage(long DeviceLimit, long DeviceHeld, long CopyLimit, long CopiesHeld);

    /// <summary>Models Qwen35Model.ReserveContext and EnsureRoom. A reset replaces an empty cache after freeing its predecessor.
    /// Decode growth instead copies live rows before releasing the old allocation. Prefill scratch does not survive into that copy.</summary>
    internal static TextPlacement ForecastHybridRun(TextPlacement loaded, MemoryPolicy policy, int prompt, int reply,
        int built, int limit, int current, bool currentF16, bool populated, bool nextF16, long? host, long? commit, long? device,
        HybridExpertUsage? experts = null, long castsHeld = 0, bool? cacheWeightCasts = null, long? ownedKvHostBytes = null,
        long? ownedRecurrentHostBytes = null)
    {
        HybridMemoryProfile facts = loaded.Hybrid ?? throw new ArgumentException("Missing hybrid profile.", nameof(loaded));
        checked
        {
            long needed = (long)prompt + Math.Max(0, reply) + 8;
            if (needed > limit)
            {
                return loaded with
                {
                    Feasible = false,
                    Reason = $"Prompt and reply need {needed:N0} tokens including padding. Limit is {limit:N0}.",
                };
            }
            (long initial, long capacity, long copyPeak) = HybridMemoryProfile.CacheRows(built, limit, prompt, reply);
            long scratch = loaded.HybridPrefillBytesPerToken * Math.Max(1, prompt);
            bool cpu = loaded.Mode == TextPlacementMode.Cpu;
            if (cpu) scratch = facts.CpuWorkspace(loaded.HybridPrefillBytesPerToken, prompt);
            long cpuDecode = cpu ? facts.CpuWorkspace(loaded.HybridPrefillBytesPerToken, 1) : 0;
            // The load lease has ended. Device-only caches start empty, and page-locked copies are allocated on misses.
            // Only occupied bytes are reflected in live free readings. Without a snapshot assume both caches are empty.
            bool offload = loaded.Mode == TextPlacementMode.Offload;
            HybridExpertUsage usage = offload
                ? experts ?? new HybridExpertUsage(loaded.ExpertBudgetBytes, 0, loaded.ExpertHostBudgetBytes ?? 0, 0)
                : default;
            TextDeviceBudget? stage = loaded.DeviceBudgets?.FirstOrDefault();
            long castGrowth = loaded.CacheWeightCasts == true ? Math.Max(0, (stage?.WeightCastBytes ?? 0) - castsHeld) : 0;
            long gpuGrowth = Math.Max(0, usage.DeviceLimit - usage.DeviceHeld) + castGrowth + (stage?.ExtraCastWorkspaceBytes ?? 0);
            long copyGrowth = Math.Max(0, usage.CopyLimit - usage.CopiesHeld);
            // A cold expert layer can be read while copies are full. Mapped pages consume physical RAM only.
            int rows = Math.Max(1, prompt);
            RoutedExpertWindow routed = offload ? facts.ExpertWindow : default;
            long window = policy.AllowsStorage ? routed.RoutedBytes(rows) : 0;
            long decodeWindow = window > 0 ? routed.RoutedBytes(1) : 0;
            long workspace = loaded.DeviceKey.StartsWith("cuda:", StringComparison.Ordinal) ? facts.ExpertWindow.GroupedWorkspace(rows) : 0;
            long upload = routed.UploadBytes(rows, loaded.CpuExperts, usage.DeviceLimit);
            long decodeUpload = routed.UploadBytes(1, loaded.CpuExperts, usage.DeviceLimit);
            long liveHost = ownedKvHostBytes ?? (populated ? (currentF16 ? facts.HostKvPerToken / 2 : facts.HostKvPerToken) * current : 0);
            long stateGrowth = Math.Max(0, facts.Recurrent - (ownedRecurrentHostBytes ?? (populated ? facts.Recurrent : 0)));
            long liveDevice = populated ? (currentF16 ? facts.AttentionKvPerToken / 2 : facts.AttentionKvPerToken) * current : 0;
            (long hostDelta, long hostTotal, string phase) = Peak(facts.HostKvPerToken, liveHost, cpu, copyGrowth, window, decodeWindow + cpuDecode);
            (long gpuDelta, long gpuTotal, string gpuPhase) = Peak(facts.AttentionKvPerToken, liveDevice, !cpu,
                gpuGrowth, workspace + upload, decodeUpload);
            long uploadPeak = upload == 0 ? 0 : gpuTotal - Peak(facts.AttentionKvPerToken, liveDevice, !cpu, gpuGrowth, workspace).Total;
            gpuDelta += facts.TowerDevice;
            gpuTotal += facts.TowerDevice;
            if (!populated) gpuDelta += facts.Recurrent;
            long ramReserve = policy.RamReserveBytes ?? (512L << 20);
            long vramReserve = Math.Max(policy.VramReserveBytes ?? 0, TextPlacementPlanner.ReserveBytes);
            long committedHost = window == 0 ? hostDelta : Peak(facts.HostKvPerToken, liveHost, cpu, copyGrowth).Incremental;
            hostDelta += stateGrowth;
            long commitDelta = stateGrowth + committedHost + (cpu || commit is null ? 0 : gpuDelta);
            string commitPhase = phase;
            if (offload && commit is not null && facts.TowerWorkspace > 0)
            {
                // The vision workspace is gone when the first expert miss allocates a host copy.
                long textGpu = Peak(facts.AttentionKvPerToken, liveDevice, false, gpuGrowth, workspace + upload, decodeUpload).Incremental
                    + facts.TowerDevice + (populated ? 0 : facts.Recurrent);
                commitDelta = stateGrowth + Math.Max(gpuDelta, textGpu + committedHost);
                if (gpuDelta > textGpu + committedHost) commitPhase = gpuPhase;
            }
            // The load lease expired and reclaimable file pages count as available in LoadRoomBytes.
            // Without storage offload, keep room for the mapping instead of just a routed read window.
            // The full mapping already counts towards the policy limit below and never costs commit.
            long mapping = !policy.AllowsStorage ? facts.Mapped : 0;
            long ramNeed = hostDelta + ramReserve + mapping;
            long gpuNeed = cpu ? 0 : gpuDelta + vramReserve;
            long hostWeights = Math.Max(0, facts.Execution - facts.HostKvPerToken * (loaded.ContextTokens ?? built));
            long hostLimitNeed = hostWeights + (cpu || !policy.AllowsStorage ? facts.Mapped : 0)
                + usage.CopiesHeld + hostTotal + ramReserve;
            string resource = "host RAM";
            if (loaded.SharesHostMemory)
            {
                SharedHybridPeak peak = SharedHybridPeak.Project(facts, hostWeights, scratch, initial, copyPeak,
                    liveHost, liveDevice, nextF16, populated, cold: false,
                    casts: castsHeld + castGrowth, castsHeld, workspace: stage?.ExtraCastWorkspaceBytes ?? 0);
                long reserve = Math.Max(ramReserve, vramReserve);
                ramNeed = peak.Additional + stateGrowth + mapping + reserve;
                hostLimitNeed = peak.Total + mapping + reserve;
                commitDelta = peak.Additional + stateGrowth;
                phase = commitPhase = peak.Phase;
                resource = "shared host RAM";
            }
            long residentDevice = facts.DeviceWeights + facts.Recurrent + castsHeld + (offload ? usage.DeviceHeld : facts.Experts);
            bool unknown = host is null || (!cpu && device is null);
            string? reason = unknown ? "Missing live RAM or device memory reading for this loaded model."
                : Shortfall(resource + " limit", phase, hostLimitNeed, policy.RamLimitBytes)
                ?? (cpu ? null : Shortfall("VRAM limit", gpuPhase, residentDevice + gpuTotal + vramReserve, policy.VramLimitBytes))
                ?? Shortfall("host commit", commitPhase, commitDelta, commit)
                ?? Shortfall(resource, phase, ramNeed, host)
                ?? (cpu ? null : Shortfall(loaded.DeviceKey, gpuPhase, gpuNeed, device));
            if (reason is not null && !unknown && cacheWeightCasts is null && loaded.AutoCastWorkspace.HasValue)
            {
                TextPlacement smaller = StopCastGrowth(loaded, _ => castsHeld);
                TextPlacement retry = ForecastHybridRun(smaller, policy, prompt, reply, built, limit, current, currentF16,
                    populated, nextF16, host, commit, device, experts, castsHeld, ownedKvHostBytes: liveHost, ownedRecurrentHostBytes: ownedRecurrentHostBytes);
                if (retry.Feasible) return retry with { Reason = $"{retry.Reason} {smaller.Reason}" };
            }
            return loaded with
            {
                Feasible = reason is null, TelemetryMissing = unknown, HostPeakPhase = phase, ContextTokens = (int)capacity,
                KvCacheType = nextF16 ? nameof(DType.F16) : nameof(DType.F32),
                HostRequiredBytes = ramNeed, HostAvailableBytes = host, CommitBytes = commitDelta, CommitAvailableBytes = commit,
                AssumedContext = false, PromptTokens = prompt, MaxNewTokens = reply,
                RequiredBytes = cpu ? ramNeed : gpuNeed, AvailableBytes = (cpu ? host : device) ?? 0,
                ExpertUploadBytes = uploadPeak,
                DeviceBudgets = cpu ? null : [new TextDeviceBudget(loaded.DeviceKey, gpuNeed, device ?? 0, vramReserve)
                {
                    WeightCastBytes = stage?.WeightCastBytes ?? 0,
                    ExtraCastWorkspaceBytes = stage?.ExtraCastWorkspaceBytes ?? 0,
                }],
                Reason = reason ?? $"Already loaded. Incremental request peak fits at {capacity:N0} context tokens.",
            };

            (long Incremental, long Total, string Phase) Peak(long f32Row, long live, bool runsTower, long expertGrowth,
                long prefillWindow = 0, long decodeWindow = 0)
            {
                long row = nextF16 ? f32Row / 2 : f32Row;
                long vision = runsTower ? facts.TowerWorkspace : 0;
                long prefill = initial * row + scratch + prefillWindow;
                long growth = copyPeak * row;
                long decode = capacity * row + decodeWindow;
                long peak = Math.Max(Math.Max(prefill, growth), decode) + expertGrowth;
                // The tower runs with the old cache, before the text model's reset and reserve.
                if (live + vision > peak && vision > 0) return (vision, live + vision, "vision");
                string phase = decode > Math.Max(prefill, growth) ? "decode" : growth > prefill ? "KV growth" : "prefill";
                return (Math.Max(0, peak - live), peak, phase);
            }
        }

        static string? Shortfall(string resource, string phase, long needed, long? room)
        {
            if (room is not long available || needed <= available) return null;
            string change = resource.EndsWith("limit", StringComparison.Ordinal) ? "Raise the limit by" : "Free";
            return $"{phase} needs {TextPlacementProbe.Size(needed)} of {resource}. {TextPlacementProbe.Size(available)} available. "
                + $"{change} {TextPlacementProbe.Size(needed - available)}.";
        }
    }
}
