namespace HartsyInference.Audio.Notation;

/// <summary>A <c>% label</c> comment and the tick of the first bar of the group it heads. The label is kept as written.</summary>
public readonly record struct ScoreSection(long Start, string Label, SourceRange Range);
