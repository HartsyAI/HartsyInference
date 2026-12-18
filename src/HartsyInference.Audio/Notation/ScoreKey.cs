namespace HartsyInference.Audio.Notation;

/// <summary>A key in force from a tick on: the header key, a <c>K:</c> field or an inline <c>[K:..]</c>.</summary>
public readonly record struct ScoreKey(long Time, string Key, SourceRange Range);
