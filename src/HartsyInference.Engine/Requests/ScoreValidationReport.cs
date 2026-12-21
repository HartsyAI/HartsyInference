using HartsyInference.Audio.Notation;

namespace HartsyInference.Engine.Requests;

/// <summary>What validating a score found.</summary>
public sealed record ScoreValidationReport
{
    /// <summary>Whether the score has no errors.</summary>
    public required bool Valid { get; init; }

    /// <summary>What makes the score invalid, with lines and columns from 1.</summary>
    public required IReadOnlyList<ScoreProblem> Errors { get; init; }

    /// <summary>Things the reader accepts that are outside the usual format.</summary>
    public required IReadOnlyList<ScoreProblem> Warnings { get; init; }

    /// <summary>The score's facts; null when it is invalid.</summary>
    public ScoreFacts? Facts { get; init; }
}
