namespace HartsyInference.Audio.Notation;

/// <summary>What kind of difference a comparison found.</summary>
public enum ScoreDifferenceKind
{
    /// <summary>The quarter-note tempo differs.</summary>
    Tempo,

    /// <summary>The bars of a voice differ in place or meter.</summary>
    Grid,

    /// <summary>The sounding notes of a voice differ.</summary>
    Notes,
}

/// <summary>One difference between two scores.</summary>
/// <param name="Kind">What differs.</param>
/// <param name="Voice">The voice, or null for the tempo.</param>
/// <param name="Message">The plain statement of the difference.</param>
/// <param name="NoteIndex">For <see cref="ScoreDifferenceKind.Notes"/>, the 1-based number of the first differing note.</param>
/// <param name="Before">That note in the first score, or null when that score has fewer notes.</param>
/// <param name="After">That note in the second score, or null when that score has fewer notes.</param>
/// <param name="BeforeBar">The 1-based bar of the note in the first score, or 0.</param>
/// <param name="AfterBar">The 1-based bar of the note in the second score, or 0.</param>
public sealed record ScoreDifference(ScoreDifferenceKind Kind, ScoreVoiceName? Voice, string Message, int NoteIndex = 0,
    ScoreNote? Before = null, ScoreNote? After = null, int BeforeBar = 0, int AfterBar = 0);
