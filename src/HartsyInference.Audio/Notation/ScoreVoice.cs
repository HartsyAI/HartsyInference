namespace HartsyInference.Audio.Notation;

/// <summary>What one voice of a valid score says.</summary>
public sealed class ScoreVoice
{
    internal ScoreVoice(IReadOnlyList<ScoreNote> notes, IReadOnlyList<ScoreBar> bars, IReadOnlyList<ScoreChord> chords,
        IReadOnlyList<ScoreKey> keys, long durationTicks)
    {
        Notes = notes;
        Bars = bars;
        Chords = chords;
        Keys = keys;
        DurationTicks = durationTicks;
    }

    /// <summary>The sounding notes with tied notes merged, in time order.</summary>
    public IReadOnlyList<ScoreNote> Notes { get; }

    /// <summary>The bars, with compressed rests expanded.</summary>
    public IReadOnlyList<ScoreBar> Bars { get; }

    /// <summary>The chord symbols in time order.</summary>
    public IReadOnlyList<ScoreChord> Chords { get; }

    /// <summary>The keys in force, starting with the header key.</summary>
    public IReadOnlyList<ScoreKey> Keys { get; }

    /// <summary>The length of the voice in ticks.</summary>
    public long DurationTicks { get; }
}
