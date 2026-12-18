namespace HartsyInference.Audio.Notation;

/// <summary>The facts of a valid two-voice score.</summary>
public sealed class AbcScore
{
    internal AbcScore(string text, long bpm, int unitDenominator, ScoreVoice vocal, ScoreVoice ins,
        IReadOnlyList<(int Line, ScoreVoiceName Voice)> musicLines, IReadOnlyList<ScoreSection> sections)
    {
        Text = text;
        Bpm = bpm;
        UnitDenominator = unitDenominator;
        Vocal = vocal;
        Ins = ins;
        MusicLines = musicLines;
        Sections = sections;
    }

    /// <summary>The text the score was read from.</summary>
    public string Text { get; }

    /// <summary>Quarter notes per minute.</summary>
    public long Bpm { get; }

    /// <summary>The <c>L:</c> denominator: a note length of 1 is 1/UnitDenominator of a whole note.</summary>
    public int UnitDenominator { get; }

    /// <summary>The vocal voice, which carries the chords.</summary>
    public ScoreVoice Vocal { get; }

    /// <summary>The instrumental voice.</summary>
    public ScoreVoice Ins { get; }

    /// <summary>The section comments, each at the first vocal bar of its group.</summary>
    public IReadOnlyList<ScoreSection> Sections { get; }

    /// <summary>Zero-based line index and voice of every music line.</summary>
    internal IReadOnlyList<(int Line, ScoreVoiceName Voice)> MusicLines { get; }

    /// <summary>The length of the score in ticks.</summary>
    public long DurationTicks => Vocal.DurationTicks;

    /// <summary>The length of the score in quarter notes, as a whole number or <c>n/d</c>.</summary>
    public string DurationQuarters => AbcTime.Quarters(DurationTicks);

    /// <summary>The nominal playing time at the written tempo.</summary>
    public double DurationSeconds => AbcTime.Seconds(DurationTicks, Bpm);

    /// <summary>One voice by name.</summary>
    public ScoreVoice Voice(ScoreVoiceName name) => name == ScoreVoiceName.Vocal ? Vocal : Ins;
}
