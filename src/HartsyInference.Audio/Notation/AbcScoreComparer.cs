namespace HartsyInference.Audio.Notation;

/// <summary>Checks that an edit kept the exact symbolic melody and meter of a score.</summary>
public static class AbcScoreComparer
{
    /// <summary>Compares two scores note by note. Tied and untied spellings of the same sound are equal; a re-articulation is not.</summary>
    /// <param name="voices">The voices to compare; both when null.</param>
    /// <param name="allowTempoChange">Accepts a different quarter-note tempo.</param>
    public static ScoreComparison Compare(AbcScore before, AbcScore after, IReadOnlyList<ScoreVoiceName>? voices = null,
        bool allowTempoChange = false)
    {
        ArgumentNullException.ThrowIfNull(before);
        ArgumentNullException.ThrowIfNull(after);
        IReadOnlyList<ScoreVoiceName> names = voices ?? [ScoreVoiceName.Vocal, ScoreVoiceName.Ins];
        List<ScoreDifference> differences = [];
        if (before.Bpm != after.Bpm && !allowTempoChange)
        {
            differences.Add(new ScoreDifference(ScoreDifferenceKind.Tempo, null, "quarter-note tempo differs"));
        }
        foreach (ScoreVoiceName name in names)
        {
            ScoreVoice a = before.Voice(name);
            ScoreVoice b = after.Voice(name);
            string id = AbcVoices.IdOf(name);
            if (!SameBars(a.Bars, b.Bars))
            {
                differences.Add(new ScoreDifference(ScoreDifferenceKind.Grid, name, $"{id}: bar meter/time grid differs"));
            }
            int first = FirstDifferentNote(a.Notes, b.Notes);
            if (first >= 0)
            {
                ScoreNote? left = first < a.Notes.Count ? a.Notes[first] : null;
                ScoreNote? right = first < b.Notes.Count ? b.Notes[first] : null;
                differences.Add(new ScoreDifference(ScoreDifferenceKind.Notes, name,
                    $"{id}: sounding notes differ starting at note {first + 1} (pitch, onset or duration)", first + 1, left, right,
                    left is { } l ? BarOf(a.Bars, l.Start) : 0, right is { } r ? BarOf(b.Bars, r.Start) : 0));
            }
        }
        return new ScoreComparison(differences.Count == 0, names, allowTempoChange, differences);
    }

    private static bool SameBars(IReadOnlyList<ScoreBar> a, IReadOnlyList<ScoreBar> b)
    {
        if (a.Count != b.Count) return false;
        for (int i = 0; i < a.Count; i++)
        {
            if (!a[i].SameGrid(b[i])) return false;
        }
        return true;
    }

    /// <summary>Zero-based index of the first note that differs, or -1 when the lists sound the same.</summary>
    private static int FirstDifferentNote(IReadOnlyList<ScoreNote> a, IReadOnlyList<ScoreNote> b)
    {
        int common = Math.Min(a.Count, b.Count);
        for (int i = 0; i < common; i++)
        {
            if (!a[i].Sounds(b[i])) return i;
        }
        return a.Count == b.Count ? -1 : common;
    }

    private static int BarOf(IReadOnlyList<ScoreBar> bars, long time)
    {
        int found = 0;
        for (int i = 0; i < bars.Count && bars[i].Start <= time; i++)
        {
            found = i + 1;
        }
        return found;
    }
}
