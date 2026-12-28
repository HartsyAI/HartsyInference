using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Engine.Placement;

namespace HartsyInference.Engine.Planning.Memory;

/// <summary>A CPU decoder that always streams layers and computes selected experts on the host.
/// The working set excludes file mappings. Only confirmed retained copies reduce a warm reservation.</summary>
internal sealed record StreamedTextMemory(string Name, string Family, ResidencyDemand Demand, long MappedBytes, long RetainedBytes = 0)
{
    private long WorkingSetBytes => Demand.WorkingSet.Values.Sum();

    internal MemoryEstimate Estimate()
    {
        long live = checked(Demand.WorkingSet[ResidencyAccount.DenseWeights] + Demand.WorkingSet[ResidencyAccount.RoutedExperts]);
        return new MemoryEstimate
        {
            FamilyId = Family,
            Accuracy = MemoryEstimateAccuracy.HeaderOnly,
            Phases = [new MemoryPhase(MemoryComponent.LanguageModel, live, WorkingSetBytes - live, live, true)],
            WeightBytesByClass = new Dictionary<string, long>
            {
                ["Dense"] = Demand.DenseBytes, ["Expert"] = Demand.ExpertBytes, ["Engram"] = Demand.EngramBytes,
            },
        };
    }

    internal sealed record Admission(ResidencyPlan Plan, HostLoadBudget Load, HostMemoryReading Machine, StreamedTextMemory Profile,
        (long Required, long Available)? Shortfall)
    {
        internal ResidencyPlan RequireFit()
        {
            if (Plan.Verdict == MemoryFitVerdict.Unknown) throw new NotSupportedException(Plan.Reason);
            if (Shortfall is { } need)
                throw new OutOfHostMemoryException($"Insufficient host memory for streamed {Profile.Name}. {Plan.Reason}",
                    need.Required, Machine.TotalBytes ?? 0, need.Available) { BlockedByReservation = Load.BlockedByReservation };
            if (Plan.Verdict == MemoryFitVerdict.Infeasible)
                throw new HartsyInferenceException(Plan.Reason);
            return Plan;
        }

        /// <summary>Keep headroom free on the host, without charging it as anonymous commit.</summary>
        internal MemoryReservation Acquire(Func<HostMemoryReading> probe, CancellationToken cancel)
        {
            RequireFit();
            return MemoryReservation.AcquireHost(() =>
            {
                HostMemoryReading reading = probe();
                long room = reading.LoadRoom(true) ?? throw new NotSupportedException(Profile.UnknownRoom);
                return reading with { AnonymousRoomBytes = Math.Max(0, room - Load.ReserveBytes) };
            }, Load.RequiredBytes, cancel);
        }

        internal MemoryFit Preview(VramTier tier)
        {
            return new MemoryFit
            {
                EffectiveTier = tier, Verdict = Plan.Verdict, Reason = Plan.Reason, CapacityBytes = Plan.AvailableBytes,
                Estimate = Profile.Estimate(),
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
                        Parts = [new HostMemoryPart($"{Profile.Name} streamed CPU working set", Plan.WorkingSetBytes, Plan.MappedBytes)],
                    },
                },
            };
        }
    }

    private string UnknownRoom => $"Available RAM is unknown. Cannot verify the {Name} streaming budget.";

    internal Admission Assess(long budget, MemoryPolicy limits, Func<HostMemoryReading> probe, CancellationToken cancel, bool cached)
    {
        (HostMemoryReading raw, HostMemoryReading available) = MemoryReservation.SampleHost(probe, cancel);
        return Evaluate(budget, limits, raw, available, cached);
    }

    internal Admission Evaluate(long budget, MemoryPolicy limits, HostMemoryReading raw, HostMemoryReading machine, bool cached)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(budget);
        long limit = Math.Min(budget, limits.RamLimitBytes ?? long.MaxValue);
        long reserve = Math.Max(Demand.HeadroomBytes, limits.RamReserveBytes ?? 0);
        long retained = cached ? RetainedBytes : 0;
        long required = WorkingSetBytes - retained;
        if (reserve > long.MaxValue - WorkingSetBytes)
            throw new ArgumentException($"The RAM reserve and {Name} working set exceed the representable memory budget.");
        long peak = WorkingSetBytes + reserve;
        long? free = machine.LoadRoom(true);
        long? room = free is long bytes ? Math.Max(0, bytes - reserve) : null;
        HostLoadBudget load = new(cached, required, room, required, machine.AvailableCommitBytes, reserve)
        {
            PendingBytes = (raw.LoadRoom(true) - free) ?? 0,
            PendingCommitBytes = (raw.AvailableCommitBytes - machine.AvailableCommitBytes) ?? 0,
            BlockedByReservation = peak <= limit && raw.LoadRoom(true) >= required + reserve
                && !(raw.AvailableCommitBytes < required) && (required > room || required > machine.AvailableCommitBytes),
        };
        // Reconstruct the full capacity for the ledger. Live free RAM already excludes the retained
        // tensors. The engine and request limits still cover the entire model including those copies.
        long capacity = free is long now ? Math.Min(now, long.MaxValue - retained) + retained : limit;
        ResidencyPlan plan = ResidencyPlanner.Plan(Demand with { HeadroomBytes = reserve }, Math.Min(capacity, limit));
        // Keep the limiting pair with the forecast so the API can distinguish a temporary
        // reservation conflict from a hard cap without parsing a human-readable message.
        (long Required, long Available)? shortfall = null;
        if (peak > limit)
        {
            shortfall = (peak, limit);
            plan = plan with { Reason = MemoryReservation.LimitReason($"{Name} CPU working set and reserve", peak, limit) };
        }
        else if (free is long physical && required + reserve > physical)
        {
            shortfall = (required + reserve, physical);
            plan = plan with
            {
                Reason = MemoryReservation.Refusal(new MemoryClaim("host", required + reserve, raw.LoadRoom(true)),
                    physical, load.PendingBytes).Message + $" Includes {MemoryReservation.Size(reserve)} RAM headroom.",
            };
        }
        else if (machine.AvailableCommitBytes is long commit && required > commit)
        {
            shortfall = (required, commit);
            plan = plan with
            {
                Verdict = MemoryFitVerdict.Infeasible,
                Reason = MemoryReservation.Refusal(new MemoryClaim("commit", required, raw.AvailableCommitBytes), commit, load.PendingCommitBytes).Message,
            };
        }
        else if (!free.HasValue)
            plan = plan with { Verdict = MemoryFitVerdict.Unknown, Reason = UnknownRoom };
        else
            plan = plan with
            {
                Verdict = MemoryFitVerdict.Streamed,
                Reason = $"{Name} streams decoder layers and selected experts from storage on CPU. "
                    + $"Needs {MemoryReservation.Size(required)} additional RAM plus {MemoryReservation.Size(reserve)} headroom.",
            };
        // The decoder layers and output head use storage reads even when the operating system could cache all pages.
        plan = plan with
        {
            MappedBytes = this.MappedBytes,
            Components =
            [
                new ComponentResidency(ResidencyComponent.DenseWeights, ResidencyMode.Streamed, ResidencyPlanner.StorageDevice, Demand.DenseBytes),
                new ComponentResidency(ResidencyComponent.RoutedExperts, ResidencyMode.CpuExecute, ResidencyPlanner.HostDevice, Demand.ExpertBytes),
                new ComponentResidency(ResidencyComponent.Engram, ResidencyMode.Streamed, ResidencyPlanner.StorageDevice, Demand.EngramBytes),
            ],
        };
        ResidencyPlanner.RequireAdmitted(plan);
        return new Admission(plan, load, machine, this, shortfall);
    }
}
