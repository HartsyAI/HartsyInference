namespace HartsyInference.Audio.Notation;

/// <summary>A start and a length in ticks.</summary>
public readonly record struct ScoreSpan(long Start, long Duration);
