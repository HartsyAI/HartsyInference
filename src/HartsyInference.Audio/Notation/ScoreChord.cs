namespace HartsyInference.Audio.Notation;

/// <summary>A quoted chord symbol and the tick it starts at.</summary>
public readonly record struct ScoreChord(long Time, string Symbol, SourceRange Range);
