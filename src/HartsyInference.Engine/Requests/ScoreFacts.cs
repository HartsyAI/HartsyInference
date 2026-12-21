using HartsyInference.Audio.Notation;

namespace HartsyInference.Engine.Requests;

/// <summary>The facts of a valid two-voice score, ready to serialize. Times are ticks of 1/256 quarter note.</summary>
public sealed record ScoreFacts
{
    /// <summary>Quarter notes per minute.</summary>
    public required long Bpm { get; init; }

    /// <summary>The <c>L:</c> denominator.</summary>
    public required int UnitDenominator { get; init; }

    /// <summary>Length in ticks.</summary>
    public required long DurationTicks { get; init; }

    /// <summary>Length in quarter notes, as a whole number or <c>n/d</c>.</summary>
    public required string DurationQuarters { get; init; }

    /// <summary>Nominal playing time at the written tempo.</summary>
    public required double DurationSeconds { get; init; }

    /// <summary>The vocal voice.</summary>
    public required ScoreVoice Vocal { get; init; }

    /// <summary>The instrumental voice.</summary>
    public required ScoreVoice Ins { get; init; }

    /// <summary>The section comments.</summary>
    public required IReadOnlyList<ScoreSection> Sections { get; init; }

    /// <summary>Takes the facts out of a parsed score.</summary>
    public static ScoreFacts From(AbcScore score)
    {
        ArgumentNullException.ThrowIfNull(score);
        return new ScoreFacts
        {
            Bpm = score.Bpm,
            UnitDenominator = score.UnitDenominator,
            DurationTicks = score.DurationTicks,
            DurationQuarters = score.DurationQuarters,
            DurationSeconds = score.DurationSeconds,
            Vocal = score.Vocal,
            Ins = score.Ins,
            Sections = score.Sections,
        };
    }
}
