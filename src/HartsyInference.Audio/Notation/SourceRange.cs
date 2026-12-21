namespace HartsyInference.Audio.Notation;

/// <summary>Where something sits in the score text. Lines and columns count from 1; the end column is the one after the last character.</summary>
public readonly record struct SourceRange(int Line, int Column, int EndLine, int EndColumn);
