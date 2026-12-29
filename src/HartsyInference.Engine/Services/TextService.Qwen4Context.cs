using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Experts;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.LLM.ChatTemplates;
using HartsyInference.LLM.Generation;
using HartsyInference.LLM.Qwen4;
using HartsyInference.LLM.Ssm;
using HartsyInference.ModelAssets.Gguf;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.Engine.Services;

public sealed partial class TextService
{
    /// <summary>Resolve the same prompt and sequence limit as the Qwen4 GGUF loader. A VRAM limit or reserve
    /// cannot rely on the normal load's character estimate or its bounded reply allowance.</summary>
    internal static (int? Prompt, int Context) Qwen4ContextForAdmission(GgufMetadata metadata, TextRequest request, int configured)
    {
        RequireQwen4TextOnly(request);
        if (!HasTransformerWork(request)) return (null, configured);
        long width = (long)metadata.GetInteger($"{Qwen4GgufArchitecture}.embedding_length")
            * metadata.GetInteger($"{Qwen4GgufArchitecture}.hyper_connection.count");
        if (width <= 0) throw new InvalidDataException("Missing Qwen4 state width in the GGUF header.");
        int window = checked((int)Math.Min(Array.MaxLength / width, metadata.GetUInt32($"{Qwen4GgufArchitecture}.context_length", uint.MaxValue)));
        int? prompt = request.RawTokenIds?.Count;
        if (!prompt.HasValue)
            prompt = Qwen4Prompt(request, GgufLanguageModel.BuildTokenizer(metadata),
                new ChatTemplateEncoderAdapter(new Qwen4ConversationEncoder())).Count;
        int rows = Qwen4RequiredRows(prompt ?? 0, request.MaxTokens, window);
        if (ContextSetByUser && rows > configured)
            throw new ArgumentException($"Qwen4 needs {rows:N0} context tokens including attention padding. The configured context is {configured:N0}.");
        return (prompt, ContextSetByUser ? configured : Math.Max(TextPlacementPlanner.MinContextTokens, rows));
    }

    private static void RequireQwen4TextOnly(TextRequest request)
    {
        if (LastImage(request) is not null)
            throw new NotSupportedException("The Qwen4 image tower has no VRAM profile. Cannot verify a VRAM limit or reserve for an image request.");
    }

    private static IReadOnlyList<int> Qwen4Prompt(TextRequest request, ILlmTokenizer tokenizer, IChatTemplate template)
    {
        if (request.RawTokenIds is { } ids) return ids;
        request = TextSamplingDefaults.WithDefaultThinking(request, Qwen4GgufArchitecture);
        bool raw = NeedsRawCompletion(template, tokenizer);
        GenerationRequest generation = BuildRequest(request, raw, tokenizer, ShouldInjectToolPrompt(request, raw, template), Qwen4GgufArchitecture);
        return PromptBuilder.BuildPromptIds(generation, tokenizer, template);
    }

    private static int Qwen4RequiredRows(int prompt, int reply, int window)
    {
        long tokens = (long)prompt + Math.Max(0, reply);
        if (tokens > window)
            throw new ArgumentException($"Qwen4 needs {tokens:N0} tokens for the prompt and reply. Its sequence limit is {window:N0}.");
        return (int)Math.Min(window, Qwen4Model.RequiredContextRows(prompt, reply));
    }

    /// <summary>Only the admitted context is certified for this placement. A larger context requires a
    /// new placement so each stage can give up expert cache or use a different layer cut before allocating.</summary>
    internal static TextPlacement CheckQwen4Context(TextPlacement loaded, int? prompt, int reply, int window, int reserved)
    {
        TextPlacement run = loaded with { PromptTokens = prompt, MaxNewTokens = reply, AssumedContext = prompt is null, ContextTokens = reserved };
        int needed;
        try
        {
            needed = Qwen4RequiredRows(prompt ?? 0, reply, window);
        }
        catch (ArgumentException error)
        {
            return run with { Feasible = false, Reason = error.Message };
        }
        if (needed <= reserved) return run;
        return run with
        {
            Feasible = false,
            Reason = $"Qwen4 needs {needed:N0} context tokens including attention padding. The loaded placement reserves {reserved:N0}. "
                + "Unload the model and resubmit this request to plan the longer context.",
        };
    }

    /// <summary>Check a capped request against the loaded tokenizer, template and context before changing the slot.</summary>
    internal static TextPlacement Qwen4ReuseContextForAdmission(TextPlacement loaded, TextRequest request, ILlmTokenizer tokenizer,
        IChatTemplate template, int window, int reserved, bool preview, out IReadOnlyList<int>? prompt)
    {
        prompt = null;
        if (preview && !HasTransformerWork(request)) return loaded;
        RequireQwen4TextOnly(request);
        prompt = Qwen4Prompt(request, tokenizer, template);
        return CheckQwen4Context(loaded, prompt.Count, request.MaxTokens, window, reserved);
    }

    /// <summary>Unrestricted automatic CUDA slots can have retained weight casts. Under a tighter policy,
    /// count the actual copies on each stage and stop further growth. The copies already reduce live free memory
    /// and commit, so they affect the total model cap but never the incremental run reservation.</summary>
    internal static TextPlacement PriceQwen4Casts(TextPlacement loaded, MemoryPolicy policy, bool? requested, Func<int, long> held)
    {
        if (loaded.Mode == TextPlacementMode.Cpu) return loaded;
        TextPlacement target = Qwen4StagePlacement.WithCastPolicy(loaded, policy, requested);
        if (!target.Feasible) return target;
        if (target.CacheWeightCasts != false || loaded.CacheWeightCasts == false) return loaded;
        if (loaded.CacheWeightCasts == true)
            return loaded with { Feasible = false, Reason = "Qwen4 was loaded with forced CUDA cast retention. Unload it before changing the policy." };
        if (loaded.DeviceBudgets is not { } stages || stages.Count != loaded.Devices.Count)
            return loaded with { Feasible = false, Reason = "Qwen4 has no stage budgets. Unload it before changing the cast policy." };
        long extra = loaded.Qwen4Stages is null ? AdditionalReserve(policy) : 0;
        List<TextDeviceBudget> charged = [];
        for (int i = 0; i < stages.Count; i++)
        {
            TextDeviceBudget stage = stages[i];
            long bytes = held(i);
            if (bytes < 0)
                return loaded with
                {
                    Feasible = false, TelemetryMissing = true,
                    Reason = $"Unknown Qwen4 CUDA cast storage on {stage.Device}. Unload the idle model and retry.",
                };
            long need = checked(stage.RequiredBytes + bytes);
            charged.Add(stage with { RequiredBytes = need, WeightCastBytes = bytes });
            if (policy.VramLimitBytes is long limit && need > limit - extra)
                return loaded with
                {
                    Feasible = false,
                    Reason = $"Qwen4 on {stage.Device} exceeds the VRAM limit by {MemoryReservation.Size(checked(need + extra - limit))} "
                        + $"including {MemoryReservation.Size(bytes)} of retained CUDA casts. Unload the idle model and retry.",
                };
        }
        return target with { DeviceBudgets = charged, RequiredBytes = charged.Sum(static stage => stage.RequiredBytes) };
    }

    /// <summary>The slot lock prevents another forward from adding a cast between measurement and application.</summary>
    private static TextPlacement ReuseQwen4Casts(TextDeviceSlot slot, TextPlacement loaded, TextRequest request, bool preview)
    {
        IBackend Stage(int i) => slot.Placement?.Stages[i].Backend ?? slot.Backend!;
        TextPlacement result = PriceQwen4Casts(loaded, request.Memory ?? new MemoryPolicy(), request.CacheWeightCasts,
            i => Stage(i).GetDeviceMemoryUsage().WeightCastBytes);
        if (!preview && result.Feasible && result.CacheWeightCasts == false && loaded.CacheWeightCasts != false)
        {
            ApplyCacheWeightCastsOverride(slot, request with { CacheWeightCasts = false },
                Enumerable.Range(0, loaded.Devices.Count).Select(Stage), planned: true,
                stageReserve: loaded.Qwen4Stages is null ? null : Qwen4PlanSlackBytes);
            slot.PlannedPlacement = result;
        }
        return result;
    }

    /// <summary>The backend reading already excludes materialized cache rows and hot experts.</summary>
    internal readonly record struct Qwen4StageUsage(long Context, long Held, long ExpertGrowth, long? Available, long PendingParameters = 0);

    /// <summary>Price only the incremental allocations of this run. The loader already checked the
    /// whole model against the limit. A shortage on one stage cannot use another stage's headroom.</summary>
    internal static TextPlacement ForecastQwen4Run(TextPlacement plan, IReadOnlyList<Qwen4StageUsage> stages,
        long reserve, long? commit)
    {
        List<TextDeviceBudget> costs = [];
        string? refusal = null;
        string? missing = null;
        long committed = plan.Qwen4MappedRun?.Commit ?? 0;
        for (int i = 0; i < plan.Devices.Count; i++)
        {
            string key = plan.Devices[i];
            Qwen4StageUsage stage = stages[i];
            long slack = Math.Max(reserve, plan.Devices.Count > 1 ? Qwen4PlanSlackBytes : TextPlacementPlanner.ReserveBytes);
            long growth = checked(Math.Max(0, stage.Context - stage.Held) + stage.ExpertGrowth + stage.PendingParameters + plan.Qwen4PrefillBytes);
            long need = checked(growth + slack);
            committed = checked(committed + growth);
            costs.Add(new(key, need, stage.Available ?? 0, slack));
            if (stage.Available is not long free)
            {
                missing ??= key;
                continue;
            }
            if (need > free)
                refusal ??= $"Qwen4 prefill on {key} needs {MemoryReservation.Size(need)}. {MemoryReservation.Size(free)} is available. "
                    + $"Free {MemoryReservation.Size(need - free)} or wait for other work to finish.";
        }
        if (commit is long room && committed > room)
            refusal ??= $"Qwen4 prefill needs {MemoryReservation.Size(committed)} of host commit. {MemoryReservation.Size(room)} is available. "
                + $"Free {MemoryReservation.Size(committed - room)} or wait for other work to finish.";
        bool unknown = missing is not null && refusal is null;
        if (unknown)
            refusal = $"Cannot verify Qwen4 prefill without a live VRAM reading for {missing}.";
        return plan with
        {
            Feasible = refusal is null, TelemetryMissing = unknown, Reason = refusal ?? plan.Reason,
            DeviceBudgets = costs, RequiredBytes = costs.Sum(static s => s.RequiredBytes), AvailableBytes = costs.Sum(static s => s.AvailableBytes),
            CommitBytes = commit.HasValue ? committed : 0, CommitAvailableBytes = commit,
            HostPeakPhase = "prefill", HostRequiredBytes = 0, HostAvailableBytes = null,
        };
    }

    /// <summary>A prefix miss replaces the device context and its graphics commit. Add the potential
    /// release to raw readings before subtracting competing claims. Execution always remeasures both.</summary>
    internal static TextPlacement ForecastQwen4Reset(TextPlacement plan, Qwen4StageUsage stage, long reserve,
        long? device, long? commit, long discardable)
    {
        long? free = MemoryReservation.Available(plan.Devices[0], checked(device + discardable));
        long? room = MemoryReservation.Available("commit", checked(commit + discardable));
        return ForecastQwen4Run(plan, [stage with { Held = 0, Available = free }], reserve, room);
    }

    internal static TextPlacement CheckQwen4Window(TextPlacement run, long? host, long reserve, bool windows)
    {
        if (run.Qwen4MappedRun is not { } mapped) return run;
        long need = checked(mapped.Window + reserve);
        run = run with { HostRequiredBytes = need, HostAvailableBytes = host };
        // Report the mapped window even when device memory or commit already blocked this turn.
        if (!run.Feasible) return run;
        if (!host.HasValue || (windows && !run.CommitAvailableBytes.HasValue))
            return run with { Feasible = false, TelemetryMissing = true, Reason = "Cannot verify host RAM or commit for mapped Qwen4." };
        if (host.Value >= need) return run;
        return run with
        {
            Feasible = false,
            Reason = $"Qwen4 prefill needs {MemoryReservation.Size(need)} host RAM. {MemoryReservation.Size(host.Value)} available. "
                + $"Free {MemoryReservation.Size(need - host.Value)} or wait for other work to finish.",
        };
    }

    private static TextPlacement Qwen4RunContext(TextDeviceSlot slot, SsmLanguageModel ssm, Qwen4SsmModel model,
        TextPlacement loaded, TextRequest request, bool preview, List<MemoryClaim> claims, bool requireLive = false,
        CancellationToken cancel = default)
    {
        if (loaded.Mode == TextPlacementMode.Cpu) return loaded;
        if (loaded.Qwen4MappedRun.HasValue && (!EngineKnobs.Qwen4DeviceNgramRows.Value || request.SpeculativeDecode == true))
            return loaded with { Feasible = false, Reason = "The mapped Qwen4 plan requires device n-gram rows and no draft model." };
        // An unsupported prefetch request still needs a new snapshot, even without a hard VRAM cap.
        if (loaded.Qwen4MappedRun is null && request.Memory?.ConstrainsVram != true && !(preview && requireLive)) return loaded;
        TextPlacement run = Qwen4ReuseContextForAdmission(loaded, request, ssm.Tokenizer, ssm.Template,
            model.ContextWindow, model.Trunk.ReservedContextTokens, preview, out IReadOnlyList<int>? prompt);
        if (!run.Feasible || prompt is null) return run;
        if (run.Qwen4MappedRun.HasValue && !model.Trunk.HostSelection)
        {
            Qwen4Config cfg = model.Trunk.Config;
            int pending = Qwen4Config.PendingRowsBound(cfg.IndexerBudget, cfg.IndexerCompressRatio);
            long scratch = Qwen4MappedProfile.RunScratch(run, cfg.NumHeads, pending, (long)cfg.HiddenSize * cfg.HcCount,
                cfg.PleEmbedDim, (long)(cfg.PleConvKernel - 1) * cfg.NgramSize);
            run = run with { Qwen4PrefillBytes = scratch };
        }
        if (!preview)
        {
            model.ReleaseExpandedContext();
            slot.Qwen4Tower?.ReleaseForCappedText();
            // Host room can fall after the previous turn's idle cleanup. The slot is still drained
            // here. Take every admission reading below after any page release, before claiming it.
            if (OperatingSystem.IsWindows() && run.Qwen4MappedRun.HasValue)
            {
                TrimIdleQwen4Pages(run, request.Memory, model.Trunk.EnumerateExpertWeights(), slot.ExpertOffloads,
                    HostMemoryInfo.LoadRoomBytes, cancel);
                cancel.ThrowIfCancellationRequested();
            }
        }
        PrefixCacheScope.TrySsmKey(slot, request, out string? key);
        static long? LiveDeviceRoom(IBackend backend)
        {
            DeviceMemoryUsage usage = backend.GetDeviceMemoryUsage();
            return UsableDeviceBytes(usage with { FreeBytes = MemoryDeviceInventory.ConstrainFree(backend, usage.FreeBytes) });
        }

        List<Qwen4StageUsage> stages = [];
        long?[] room = new long?[run.Devices.Count];
        int offload = 0;
        for (int i = 0; i < room.Length; i++)
        {
            IBackend backend = slot.Placement?.Stages[i].Backend ?? slot.Backend!;
            room[i] = LiveDeviceRoom(backend);
            int first = run.Qwen4Stages?.Ranges[i].StartLayer ?? 0;
            int end = run.Qwen4Stages?.Ranges[i].EndLayer ?? model.Trunk.Config.NumLayers;
            (long required, long held) = model.ContextStorageBytes(first, end, prompt, key);
            long growth = 0;
            if (run.Qwen4Stages?.Offloaded[i] ?? (run.Mode == TextPlacementMode.Offload))
            {
                ExpertCacheBase cache = slot.ExpertOffloads[offload++].CacheBase;
                if (cache.BudgetBytes > HostOnlyExpertCacheBytes) growth = Math.Max(0, cache.BudgetBytes - cache.ResidentBytes);
            }
            stages.Add(new(required, held, growth, MemoryReservation.Available(run.Devices[i], room[i]),
                run.Qwen4MappedRun.HasValue ? model.Trunk.PendingDenseBytes(first, end) : model.Trunk.PendingParameterBytes(first, end)));
        }
        long reserve = request.Memory?.VramReserveBytes ?? 0;
        long? commit = HostMemoryInfo.AvailableCommitBytes();
        long? host = run.Qwen4MappedRun.HasValue ? HostMemoryInfo.LoadRoomBytes() : null;
        TextPlacement CheckWindow(TextPlacement forecast) => CheckQwen4Window(forecast,
            MemoryReservation.Available("host", host), request.Memory?.RamReserveBytes ?? 0, OperatingSystem.IsWindows());
        TextPlacement Assess() => CheckWindow(ForecastQwen4Run(run, stages, reserve, MemoryReservation.Available("commit", commit)));

        TextPlacement result = Assess();
        bool shortCommit = result.CommitAvailableBytes is long remaining && result.CommitBytes > remaining;
        if (!result.Feasible && run.Qwen4MappedRun.HasValue && stages.Count == 1 && stages[0].Available is long available
            && (shortCommit || result.DeviceBudgets![0].RequiredBytes > available))
        {
            // Price a discarded prefix first. Only evict idle experts if the reset alone cannot cover prefill.
            long discardable = model.DiscardableContextBytes(prompt, key);
            TextPlacement candidate = discardable > 0
                ? CheckWindow(ForecastQwen4Reset(run, stages[0], reserve, room[0], commit, discardable)) : result;
            IBackend backend = slot.Placement?.Stages[0].Backend ?? slot.Backend!;
            ExpertCacheBase? trim = null;
            if (!candidate.Feasible && loaded.DeviceBudgets is { Count: 1 } && slot.ExpertOffloads.Count == 1
                && backend.StreamingCache is not null)
            {
                ExpertCacheBase cache = slot.ExpertOffloads[0].CacheBase;
                ExpertCacheStats stats = cache.Stats;
                if (Qwen4TrimBudget(candidate, request.Memory, EngineKnobs.Qwen4ExpertCacheMb.Value,
                    stats.BudgetBytes, stats.PinnedBytes) is long target)
                {
                    Qwen4StageUsage stage = discardable > 0 ? stages[0] with { Held = 0 } : stages[0];
                    candidate = CheckWindow(ForecastQwen4Trim(run, stage, reserve, checked(room[0] + discardable),
                        checked(commit + discardable), stats.ResidentBytes, target));
                    trim = cache;
                }
            }
            if (preview || !candidate.Feasible) return candidate;
            cancel.ThrowIfCancellationRequested();
            if (discardable > 0)
            {
                model.ResetState();
                stages[0] = stages[0] with { Held = 0 };
            }
            long released = 0;
            if (trim is not null)
            {
                released = trim.Trim(candidate.ExpertBudgetBytes);
                backend.StreamingCache!.DrainAndReleasePool();
                if (trim.ResidentBytes > candidate.ExpertBudgetBytes) return result;
                stages[0] = stages[0] with { ExpertGrowth = candidate.ExpertBudgetBytes - trim.ResidentBytes };
                run = WithQwen4Cache(run, candidate.ExpertBudgetBytes);
            }
            else if (shortCommit) backend.TrimMemoryPool();
            else backend.Sync();
            // Re-measure the real release, including pool and whole-expert rounding, before the atomic claim.
            room[0] = LiveDeviceRoom(backend);
            stages[0] = stages[0] with { Available = MemoryReservation.Available(run.Devices[0], room[0]) };
            commit = HostMemoryInfo.AvailableCommitBytes();
            host = HostMemoryInfo.LoadRoomBytes();
            result = Assess();
            if (result.Feasible && trim is not null)
                result = result with { Reason = $"{result.Reason} Evicted {MemoryReservation.Size(released)} of resident experts." };
        }
        if (result.Feasible)
        {
            if (result.Qwen4MappedRun.HasValue) claims.Add(new("host", result.HostRequiredBytes!.Value, host));
            for (int i = 0; i < room.Length; i++)
                claims.Add(new(result.Devices[i], result.DeviceBudgets![i].RequiredBytes, room[i]));
            claims.Add(new("commit", result.CommitBytes, commit));
        }
        return result;
    }
}
