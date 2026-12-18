using HartsyInference.Audio.Notation;
using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Services;

/// <summary>Short CPU tools for the two-voice ABC scores the music models plan and read: check one, change one, compare two.</summary>
/// <remarks>Each call checks the score first and refuses an invalid one with <see cref="AbcScoreException"/> (its line and column included);
/// any other refusal is an <see cref="ArgumentException"/>. None of them loads a model.</remarks>
public interface IScoreService
{
    /// <summary>Checks a score and reports every problem instead of throwing for the first.</summary>
    /// <exception cref="ArgumentException">The text is missing or longer than <see cref="ScoreService.MaxTextChars"/>.</exception>
    ScoreValidationReport Validate(string text);

    /// <summary>Removes the chord symbols, leaving every other byte as it was; with <paramref name="keepVoice"/> the other voice is silenced.</summary>
    string StripChords(string text, ScoreVoiceName? keepVoice = null);

    /// <summary>Moves the vocal melody to the instrumental voice.</summary>
    InstrumentalResult Instrumental(string text, OverlapPolicy overlap = OverlapPolicy.Vocal, bool keepChords = true);

    /// <summary>Checks that an edit kept the melody and meter of the chosen voices.</summary>
    ScoreComparison Compare(string before, string after, IReadOnlyList<ScoreVoiceName>? voices = null, bool allowTempoChange = false);
}
