namespace HartsyInference.Audio.Notation;

/// <summary>A sounding note after its ties are merged. Times are in <see cref="AbcTime"/> ticks.</summary>
public readonly record struct ScoreNote(long Start, int Pitch, long Duration, SourceRange Range)
{
    /// <summary>Whether two notes sound the same: the same onset, pitch and length, wherever they are written.</summary>
    public bool Sounds(ScoreNote other) => Start == other.Start && Pitch == other.Pitch && Duration == other.Duration;

    /// <summary>Orders notes by onset, then pitch, then length.</summary>
    internal static int Order(ScoreNote a, ScoreNote b)
        => a.Start != b.Start ? a.Start.CompareTo(b.Start) : a.Pitch != b.Pitch ? a.Pitch.CompareTo(b.Pitch) : a.Duration.CompareTo(b.Duration);
}
