using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.LLM.ChatTemplates;
using HartsyInference.LLM.Generation;
using HartsyInference.LLM.Hy4Flash;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.Engine.Planning.Memory;

/// <summary>Plans a streamed Hy4 text load against both the engine's opt-in limit and current free host memory.</summary>
internal static class Hy4FlashHostPlanner
{
    private const long Reserve = 4L << 30;

    /// <summary>Only the opt-in text route can enforce the streamed host plan.</summary>
    internal static void Validate(MemoryPolicy limits, TextRequest request)
    {
        if (!limits.AllowsStorage) throw new NotSupportedException("Hy4 Flash layer streaming requires local storage reads.");
        if (limits.ExpertCacheRamBytes.HasValue) throw new NotSupportedException("Hy4 Flash streams one expert at a time without a configurable cache.");
        TextService.RequireNoVideo(request);
        if (request.Messages.Any(static message => message.Images is { Count: > 0 }))
            throw new NotSupportedException("Hy4 Flash layer streaming supports text input only.");
        if (request.PrefixCacheCapacityHint > HfTextDirectoryLoader.MaxSequenceTokens)
            throw new NotSupportedException($"Hy4 Flash prefix capacity cannot exceed {HfTextDirectoryLoader.MaxSequenceTokens} tokens.");
        if (ContextRefusal(request.RawTokenIds?.Count ?? 1, request.ForcedTokenIds?.Count ?? request.MaxTokens) is string reason)
            throw new NotSupportedException(reason);
    }

    /// <summary>Match the eager pipeline including its extra cache position. Check again in the pipeline before allocating output lists.</summary>
    internal static string? ContextRefusal(int prompt, int output)
    {
        long required = (long)prompt + output + 1;
        return required <= HfTextDirectoryLoader.MaxSequenceTokens ? null
            : $"Streamed Hy4 Flash needs {required} positions for {prompt} prompt tokens, {output} output tokens and one cache slot. "
                + $"This loader supports {HfTextDirectoryLoader.MaxSequenceTokens}. Shorten the request by {required - HfTextDirectoryLoader.MaxSequenceTokens} tokens.";
    }

    internal static void CheckPrompt(string directory, TextRequest request, Hy4FlashTextModel? loaded)
    {
        if (request.RawTokenIds is not null || request.Messages.Count == 0) return;
        (ILlmTokenizer tokenizer, IChatTemplate template) = loaded is null
            ? Hy4FlashTextModel.ReadPromptAssets(directory) : (loaded.Tokenizer, loaded.Template);
        bool raw = TextService.NeedsRawCompletion(template, tokenizer);
        GenerationRequest generation = TextService.BuildRequest(request, raw, tokenizer,
            TextService.ShouldInjectToolPrompt(request, raw, template), Hy4FlashConfig.ModelType);
        int tokens = PromptBuilder.BuildPromptIds(generation, tokenizer, template).Length;
        if (ContextRefusal(tokens, generation.ForcedTokenIds?.Count ?? generation.MaxTokens) is string reason)
            throw new NotSupportedException(reason);
    }

    internal static MemoryEstimate Estimate(Hy4FlashStreamingProfile profile)
    {
        long live = checked(profile.DenseWorkingBytes + profile.ExpertWorkingBytes);
        return new MemoryEstimate
        {
            FamilyId = Hy4FlashConfig.ModelType,
            Accuracy = MemoryEstimateAccuracy.HeaderOnly,
            Phases = [new MemoryPhase(MemoryComponent.LanguageModel, live, profile.WorkingSetBytes - live, live, true)],
            WeightBytesByClass = new Dictionary<string, long>
            {
                ["Dense"] = profile.DenseBytes, ["Expert"] = profile.ExpertBytes, ["Engram"] = profile.EngramBytes,
            },
        };
    }

    internal sealed record Admission(ResidencyPlan Plan, HostLoadBudget Load, HostMemoryReading Machine, Hy4FlashStreamingProfile Profile)
    {
        internal ResidencyPlan RequireFit()
        {
            if (Plan.Verdict == MemoryFitVerdict.Unknown) throw new NotSupportedException(Plan.Reason);
            if (Plan.Verdict == MemoryFitVerdict.Infeasible)
                throw new HartsyInferenceException($"Insufficient host memory for streamed Hy4 Flash. {Plan.Reason}");
            return Plan;
        }

        /// <summary>Keep headroom free on the host, without charging it as anonymous commit.</summary>
        internal MemoryReservation Acquire(Func<HostMemoryReading> probe, CancellationToken cancel)
        {
            RequireFit();
            return MemoryReservation.AcquireHost(() =>
            {
                HostMemoryReading reading = probe();
                long room = reading.LoadRoom(true) ?? throw new NotSupportedException(UnknownRoom);
                return reading with { AnonymousRoomBytes = Math.Max(0, room - Load.ReserveBytes) };
            }, Load.RequiredBytes, cancel);
        }

        internal MemoryFit Preview(VramTier tier)
        {
            return new MemoryFit
            {
                EffectiveTier = tier, Verdict = Plan.Verdict, Reason = Plan.Reason, CapacityBytes = Plan.AvailableBytes,
                Estimate = Estimate(Profile),
                Host = new HostMemoryFit
                {
                    TotalBytes = Machine.TotalBytes, Load = Load, Reason = Plan.Reason,
                    Verdict = Plan.Verdict switch
                    {
                        MemoryFitVerdict.Infeasible => HostMemoryVerdict.Infeasible,
                        MemoryFitVerdict.Unknown => HostMemoryVerdict.Unknown,
                        _ => HostMemoryVerdict.Fits,
                    },
                    Estimate = new HostMemoryEstimate
                    {
                        OwnedBytes = Plan.WorkingSetBytes, MappedBytes = Plan.MappedBytes, Declared = true,
                        Parts = [new HostMemoryPart("Hy4 Flash streamed CPU working set", Plan.WorkingSetBytes, Plan.MappedBytes)],
                    },
                },
            };
        }
    }

    private const string UnknownRoom = "Available RAM is unknown. Cannot verify the Hy4 Flash streaming budget.";

    internal static ResidencyPlan Plan(string directory, long budget, long? availableBytes)
    {
        HostMemoryReading machine = new(null, availableBytes, null);
        return Evaluate(Hy4FlashStreamingProfile.Inspect(directory, HfTextDirectoryLoader.MaxSequenceTokens), budget,
            new MemoryPolicy(), machine, machine, cached: false).RequireFit();
    }

    internal static Admission Assess(string directory, long budget, MemoryPolicy limits, Hy4FlashStreamingProfile? loaded,
        Func<HostMemoryReading> probe, CancellationToken cancel)
    {
        cancel.ThrowIfCancellationRequested();
        Hy4FlashStreamingProfile profile = loaded ?? Hy4FlashStreamingProfile.Inspect(directory, HfTextDirectoryLoader.MaxSequenceTokens);
        (HostMemoryReading raw, HostMemoryReading available) = MemoryReservation.SampleHost(probe, cancel);
        return Evaluate(profile, budget, limits, raw, available, loaded is not null);
    }

    private static Admission Evaluate(Hy4FlashStreamingProfile profile, long budget, MemoryPolicy limits,
        HostMemoryReading raw, HostMemoryReading machine, bool cached)
    {
        if (budget <= 0) throw new ArgumentOutOfRangeException(nameof(budget), "The Hy4 Flash host budget must be positive.");
        long limit = Math.Min(budget, limits.RamLimitBytes ?? long.MaxValue);
        long reserve = Math.Max(Reserve, limits.RamReserveBytes ?? 0);
        long retained = cached ? profile.RetainedBytes : 0;
        long required = profile.WorkingSetBytes - retained;
        if (reserve > long.MaxValue - profile.WorkingSetBytes)
            throw new ArgumentException("The RAM reserve and Hy4 Flash working set exceed the representable memory budget.");
        long peak = profile.WorkingSetBytes + reserve;
        long? free = machine.LoadRoom(true);
        long? room = free is long bytes ? Math.Max(0, bytes - reserve) : null;
        HostLoadBudget load = new(cached, required, room, required, machine.AvailableCommitBytes, reserve)
        {
            PendingBytes = (raw.LoadRoom(true) - free) ?? 0,
            PendingCommitBytes = (raw.AvailableCommitBytes - machine.AvailableCommitBytes) ?? 0,
            BlockedByReservation = peak <= limit && raw.LoadRoom(true) >= required + reserve
                && !(raw.AvailableCommitBytes < required) && (required > room || required > machine.AvailableCommitBytes),
        };
        ResidencyDemand demand = new()
        {
            DenseBytes = profile.DenseBytes,
            ExpertBytes = profile.ExpertBytes,
            EngramBytes = profile.EngramBytes,
            WorkingSet = new Dictionary<ResidencyAccount, long>
            {
                [ResidencyAccount.DenseWeights] = profile.DenseWorkingBytes,
                [ResidencyAccount.RoutedExperts] = profile.ExpertWorkingBytes,
                [ResidencyAccount.ConversionWorkspace] = profile.ConversionBytes,
                [ResidencyAccount.KvCache] = profile.SequenceBytes,
                [ResidencyAccount.Activations] = profile.ActivationBytes,
            },
            HeadroomBytes = reserve,
        };
        // Reconstruct the full capacity for the ledger. Live free RAM already excludes the retained
        // tensors. The engine and request limits still cover the entire model including those copies.
        long capacity = free is long now ? Math.Min(now, long.MaxValue - retained) + retained : limit;
        ResidencyPlan plan = ResidencyPlanner.Plan(demand, Math.Min(capacity, limit));
        if (peak > limit)
            plan = plan with { Reason = MemoryReservation.LimitReason("Hy4 Flash CPU working set and reserve", peak, limit) };
        else if (free is long physical && required + reserve > physical)
            plan = plan with
            {
                Reason = MemoryReservation.Refusal(new MemoryClaim("host", required + reserve, raw.LoadRoom(true)),
                    physical, load.PendingBytes).Message + $" Includes {MemoryReservation.Size(reserve)} RAM headroom.",
            };
        else if (machine.AvailableCommitBytes is long commit && required > commit)
            plan = plan with
            {
                Verdict = MemoryFitVerdict.Infeasible,
                Reason = MemoryReservation.Refusal(new MemoryClaim("commit", required, raw.AvailableCommitBytes), commit, load.PendingCommitBytes).Message,
            };
        else if (!free.HasValue)
            plan = plan with { Verdict = MemoryFitVerdict.Unknown, Reason = UnknownRoom };
        else
            plan = plan with
            {
                Verdict = MemoryFitVerdict.Streamed,
                Reason = $"Hy4 Flash streams decoder layers and selected experts from storage on CPU. "
                    + $"Needs {MemoryReservation.Size(required)} additional RAM plus {MemoryReservation.Size(reserve)} headroom.",
            };
        // The decoder layers and output head use storage reads even when the operating system could cache all pages.
        plan = plan with
        {
            MappedBytes = profile.MappedBytes,
            Components =
            [
                new ComponentResidency(ResidencyComponent.DenseWeights, ResidencyMode.Streamed, ResidencyPlanner.StorageDevice, profile.DenseBytes),
                new ComponentResidency(ResidencyComponent.RoutedExperts, ResidencyMode.CpuExecute, ResidencyPlanner.HostDevice, profile.ExpertBytes),
                new ComponentResidency(ResidencyComponent.Engram, ResidencyMode.Streamed, ResidencyPlanner.StorageDevice, profile.EngramBytes),
            ],
        };
        ResidencyPlanner.RequireAdmitted(plan);
        return new Admission(plan, load, machine, profile);
    }
}
