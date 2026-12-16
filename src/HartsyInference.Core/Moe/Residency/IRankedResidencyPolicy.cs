using HartsyInference.Core.Backends.Experts;

namespace HartsyInference.Core.Moe.Residency;

/// <summary>A residency policy whose victim is the candidate with the least score, where the order of scores is fixed between accesses:
/// a time-invariant rank per expert lets a cache find the weakest candidates in one pass, without scoring or sorting every candidate.</summary>
public interface IRankedResidencyPolicy : IAdaptiveResidencyPolicy
{
    /// <summary>The expert's rank: a lower rank is a lower score at every later step, until the expert's next access. Negative infinity for
    /// an expert never routed.</summary>
    double RankOf(ExpertKey key);

    /// <summary>Ranks closer than this may still order differently by score, through rounding; candidates within it of the least rank are
    /// compared by their exact scores.</summary>
    double RankSlack { get; }

    /// <summary>Ranks at or below this may score exactly zero now (the decay underflows), tying with an expert never routed.</summary>
    double ZeroScoreRank { get; }

    /// <summary>The victim chosen last, which <see cref="IAdaptiveResidencyPolicy.ChooseVictim"/> keeps unless a candidate is clearly weaker; null when there is none.</summary>
    ExpertKey? Incumbent { get; }

    /// <summary>The expert's exact score now, as <see cref="IAdaptiveResidencyPolicy.ChooseVictim"/> compares it.</summary>
    double ScoreOf(ExpertKey key);
}
