namespace HartsyInference.Audio.Notation;

/// <summary>The result of comparing two scores for the exact melody and meter.</summary>
public sealed record ScoreComparison(bool Match, IReadOnlyList<ScoreVoiceName> Voices, bool TempoChangeAllowed,
    IReadOnlyList<ScoreDifference> Differences);
