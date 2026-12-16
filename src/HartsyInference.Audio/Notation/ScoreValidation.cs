namespace HartsyInference.Audio.Notation;

/// <summary>What validating a score found.</summary>
/// <param name="Errors">What makes the score invalid, in reading order; empty for a valid score.</param>
/// <param name="Warnings">Things the reader accepts that are outside the usual format.</param>
/// <param name="Score">The facts of the score, set when there are no errors.</param>
public sealed record ScoreValidation(IReadOnlyList<ScoreProblem> Errors, IReadOnlyList<ScoreProblem> Warnings, AbcScore? Score)
{
    /// <summary>Whether the score has no errors.</summary>
    public bool IsValid => Errors.Count == 0;
}
