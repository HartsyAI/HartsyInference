namespace HartsyInference.Audio.Notation;

/// <summary>A score with its vocal melody moved to the instrumental voice, and what that changed.</summary>
/// <param name="Text">The converted score.</param>
/// <param name="VocalNotes">Vocal notes in the source.</param>
/// <param name="InsNotes">Instrumental notes in the source.</param>
/// <param name="UnalteredInsNotes">Instrumental notes no vocal note touched.</param>
/// <param name="OutputInsNotes">Notes in the converted instrumental voice.</param>
/// <param name="ChordsKept">Whether the chord symbols were kept.</param>
/// <param name="Overlap">The overlap policy used.</param>
/// <param name="Changed">The instrumental notes a vocal note cut.</param>
/// <param name="DurationSeconds">Nominal playing time at the written tempo.</param>
public sealed record InstrumentalResult(string Text, int VocalNotes, int InsNotes, int UnalteredInsNotes, int OutputInsNotes, bool ChordsKept,
    OverlapPolicy Overlap, IReadOnlyList<ChangedInsNote> Changed, double DurationSeconds);
