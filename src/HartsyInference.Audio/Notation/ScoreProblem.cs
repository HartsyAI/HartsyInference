namespace HartsyInference.Audio.Notation;

/// <summary>An error or a warning found in a score, with its place. Lines and columns count from 1.</summary>
public readonly record struct ScoreProblem(int Line, int Column, string Message);
