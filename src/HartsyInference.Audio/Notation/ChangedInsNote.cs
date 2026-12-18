namespace HartsyInference.Audio.Notation;

/// <summary>An instrumental note that a vocal note cut, and the parts of it that remain. Times are ticks.</summary>
/// <param name="Index">Zero-based index of the note among the instrumental notes of the source.</param>
/// <param name="Note">The note as it was.</param>
/// <param name="Retained">The parts that remain; empty when the vocal covers the note.</param>
public sealed record ChangedInsNote(int Index, ScoreNote Note, IReadOnlyList<ScoreSpan> Retained);
