using System.Text;

namespace HartsyInference.Audio.Notation;

/// <summary>Removes the chord symbols from a score, and can silence one voice, leaving every other byte as it was.</summary>
public static class AbcChordStripper
{
    /// <summary>Removes the quoted chord symbols from both voices, or from one voice with the other replaced by rests.</summary>
    /// <param name="keepVoice">The only voice that keeps its melody; both when null.</param>
    /// <exception cref="AbcScoreException">The score is invalid.</exception>
    /// <exception cref="InvalidOperationException">The result would not keep the melody; that is a fault in this tool.</exception>
    public static string Strip(string text, ScoreVoiceName? keepVoice = null)
    {
        AbcScore source = AbcScoreParser.Parse(text);
        List<AbcText.LineSpan> spans = AbcText.SplitLines(text);
        Dictionary<int, ScoreVoiceName> music = [];
        foreach ((int line, ScoreVoiceName voice) in source.MusicLines)
        {
            music[line] = voice;
        }
        StringBuilder output = new StringBuilder(text.Length);
        for (int i = 0; i < spans.Count; i++)
        {
            AbcText.LineSpan span = spans[i];
            int end = span.Start + span.Length + span.BreakLength;
            if (music.TryGetValue(i, out ScoreVoiceName name)) Transform(text, span.Start, end, name, keepVoice, output);
            else output.Append(text, span.Start, end - span.Start);
        }
        string result = output.ToString();
        AbcScore stripped = AbcScoreParser.Parse(result);
        IReadOnlyList<ScoreVoiceName> kept = keepVoice is { } only ? [only] : [ScoreVoiceName.Vocal, ScoreVoiceName.Ins];
        ScoreComparison comparison = AbcScoreComparer.Compare(source, stripped, kept);
        if (!comparison.Match)
        {
            throw new InvalidOperationException("Chord removal changed the melody: " + string.Join("; ", comparison.Differences.Select(d => d.Message)));
        }
        if (stripped.Vocal.Chords.Count > 0 || stripped.Ins.Chords.Count > 0)
        {
            throw new InvalidOperationException("Chord removal left a chord symbol.");
        }
        if (keepVoice is { } selected && stripped.Voice(selected == ScoreVoiceName.Vocal ? ScoreVoiceName.Ins : ScoreVoiceName.Vocal).Notes.Count > 0)
        {
            throw new InvalidOperationException("The unselected voice was not silenced.");
        }
        return result;
    }

    private static void Transform(string text, int start, int end, ScoreVoiceName voice, ScoreVoiceName? keepVoice, StringBuilder output)
    {
        int pos = start;
        while (pos < end)
        {
            if (!AbcTokenizer.TryMatch(text, pos, end, out AbcToken token))
            {
                output.Append(text[pos++]);
                continue;
            }
            pos = token.End;
            if (token.Kind == AbcTokenKind.Chord) continue;
            if (token.Kind == AbcTokenKind.Note && keepVoice is { } keep && keep != voice)
            {
                output.Append('z').Append(text, token.DurationStart, token.DurationEnd - token.DurationStart);
                continue;
            }
            output.Append(text, token.Start, token.End - token.Start);
        }
    }
}
