using HartsyInference.Audio.Notation;
using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Services;

/// <summary>The score tools behind <see cref="IScoreService"/>. It holds no state and loads nothing.</summary>
public sealed class ScoreService : IScoreService
{
    /// <summary>The longest score text accepted, in characters; a real score is under 30,000.</summary>
    public const int MaxTextChars = 200_000;

    /// <summary>The most problem lines <see cref="Describe"/> returns before it summarises the rest.</summary>
    internal const int MaxDescribedLines = 20;

    /// <inheritdoc/>
    public ScoreValidationReport Validate(string text)
    {
        ScoreValidation result = AbcScoreParser.Validate(Checked(text));
        return new ScoreValidationReport
        {
            Valid = result.IsValid,
            Errors = result.Errors,
            Warnings = result.Warnings,
            Facts = result.Score is { } score ? ScoreFacts.From(score) : null,
        };
    }

    /// <inheritdoc/>
    public string StripChords(string text, ScoreVoiceName? keepVoice = null)
    {
        try
        {
            return AbcChordStripper.Strip(Checked(text), keepVoice);
        }
        catch (InvalidOperationException ex)
        {
            throw new ArgumentException(ex.Message, ex);
        }
    }

    /// <inheritdoc/>
    public InstrumentalResult Instrumental(string text, OverlapPolicy overlap = OverlapPolicy.Vocal, bool keepChords = true)
    {
        try
        {
            return AbcInstrumentalizer.Convert(Checked(text), overlap, keepChords);
        }
        catch (InvalidOperationException ex)
        {
            throw new ArgumentException(ex.Message, ex);
        }
    }

    /// <inheritdoc/>
    public ScoreComparison Compare(string before, string after, IReadOnlyList<ScoreVoiceName>? voices = null, bool allowTempoChange = false)
        => AbcScoreComparer.Compare(AbcScoreParser.Parse(Checked(before)), AbcScoreParser.Parse(Checked(after)), voices, allowTempoChange);

    /// <summary>One line per error and warning of a score, for a caller that reports them without refusing the score.</summary>
    internal static IReadOnlyList<string> Describe(string text)
    {
        if (text.Length > MaxTextChars) return [$"The score is longer than {MaxTextChars} characters and was not checked."];
        return Describe(AbcScoreParser.Validate(text));
    }

    /// <summary>One line per error and warning of a score already read.</summary>
    internal static IReadOnlyList<string> Describe(ScoreValidation result)
    {
        List<string> lines = [];
        int total = 0;
        foreach (ScoreProblem error in result.Errors) Add($"Score error, line {error.Line}, column {error.Column}: {error.Message}");
        foreach (ScoreProblem warning in result.Warnings) Add($"Score warning, line {warning.Line}, column {warning.Column}: {warning.Message}");
        if (total > MaxDescribedLines) lines.Add($"and {total - MaxDescribedLines} more");
        return lines;

        void Add(string line)
        {
            if (total++ < MaxDescribedLines) lines.Add(line);
        }
    }

    private static string Checked(string? text)
    {
        ArgumentNullException.ThrowIfNull(text);
        if (text.Length > MaxTextChars) throw new ArgumentException($"The score is longer than {MaxTextChars} characters.", nameof(text));
        return text;
    }
}
