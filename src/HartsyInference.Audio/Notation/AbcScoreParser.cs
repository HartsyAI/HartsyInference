namespace HartsyInference.Audio.Notation;

/// <summary>Reads and checks the limited two-voice ABC dialect shared by the music models.
///
/// <para>It accepts exactly the scores the reference reader accepts, with two bounds it adds on purpose: a meter numerator
/// above 999999999, a tempo above 18 digits, or a score longer than <see cref="AbcTime.MaxTicks"/> ticks is refused, because
/// the reference's unbounded integers would not fit the exact tick grid.</para></summary>
public static class AbcScoreParser
{
    /// <summary>Reads a score.</summary>
    /// <exception cref="AbcScoreException">The score is invalid; it names the first problem and its place.</exception>
    public static AbcScore Parse(string text)
    {
        ScoreValidation result = AbcScoreReader.Read(text);
        if (result.Score is { } score) return score;
        throw new AbcScoreException(result.Errors[0]);
    }

    /// <summary>Checks a score and reports every problem it finds instead of throwing for the first.</summary>
    public static ScoreValidation Validate(string text) => AbcScoreReader.Read(text);
}
