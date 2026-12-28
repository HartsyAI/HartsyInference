using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Services;
using HartsyInference.LLM.Hy4Flash;

namespace HartsyInference.Engine.Planning.Memory;

/// <summary>Plans a streamed Hy4 text load against both the engine's opt-in limit and current free host memory.</summary>
internal static class Hy4FlashHostPlanner
{
    private const long Reserve = 4L << 30;

    /// <summary>Checks the full inventory and refuses insufficient working memory before a slot is evicted.</summary>
    internal static ResidencyPlan Plan(string directory, long budget, long? availableBytes)
    {
        if (budget <= 0) throw new ArgumentOutOfRangeException(nameof(budget), "The Hy4 Flash host budget must be positive.");
        Hy4FlashStreamingProfile profile = Hy4FlashStreamingProfile.Inspect(directory, HfTextDirectoryLoader.MaxSequenceTokens);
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
            HeadroomBytes = Reserve,
        };
        ResidencyPlan plan = ResidencyPlanner.Plan(demand, Math.Min(budget, availableBytes ?? budget));
        if (plan.Verdict == MemoryFitVerdict.Infeasible)
            throw new HartsyInferenceException($"Insufficient host memory for streamed Hy4 Flash. {plan.Reason}");
        // The decoder layers and output head use storage reads even when the operating system could cache all pages.
        plan = plan with
        {
            Components =
            [
                new ComponentResidency(ResidencyComponent.DenseWeights, ResidencyMode.Streamed, ResidencyPlanner.StorageDevice, profile.DenseBytes),
                new ComponentResidency(ResidencyComponent.RoutedExperts, ResidencyMode.CpuExecute, ResidencyPlanner.HostDevice, profile.ExpertBytes),
                new ComponentResidency(ResidencyComponent.Engram, ResidencyMode.Streamed, ResidencyPlanner.StorageDevice, profile.EngramBytes),
            ],
        };
        ResidencyPlanner.RequireAdmitted(plan);
        return plan;
    }
}
