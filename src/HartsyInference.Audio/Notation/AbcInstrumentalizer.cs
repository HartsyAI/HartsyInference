namespace HartsyInference.Audio.Notation;

/// <summary>Moves the vocal melody of a score to the instrumental voice so a model plays it without singing.</summary>
public static class AbcInstrumentalizer
{
    /// <summary>Converts a score: the vocal notes join the instrumental voice and the vocal voice keeps only the chords.</summary>
    /// <remarks>A section label outside <see cref="AbcSectionLabels.Known"/> is kept as written; the reference refuses it.</remarks>
    /// <param name="overlap">What to do when an instrumental note sounds under a vocal note.</param>
    /// <param name="keepChords">Keeps the chord symbols; false writes a score without chords.</param>
    /// <exception cref="AbcScoreException">The score is invalid.</exception>
    /// <exception cref="InvalidOperationException">The score cannot be converted without changing it.</exception>
    public static InstrumentalResult Convert(string text, OverlapPolicy overlap = OverlapPolicy.Vocal, bool keepChords = true)
    {
        if (!Enum.IsDefined(overlap)) throw new ArgumentOutOfRangeException(nameof(overlap), overlap, "Overlap must be vocal or error.");
        AbcScore source = AbcScoreParser.Parse(text);
        ScoreVoice vocal = source.Vocal;
        ScoreVoice ins = source.Ins;
        if (vocal.Notes.Count == 0 && ins.Notes.Count == 0) throw new InvalidOperationException("The score contains no sounding notes.");
        List<ScoreNote> merged = [.. vocal.Notes];
        List<ChangedInsNote> changed = [];
        int unchanged = 0;
        for (int index = 0; index < ins.Notes.Count; index++)
        {
            ScoreNote note = ins.Notes[index];
            List<(long Start, long End)> pieces = Subtract(note.Start, note.Duration, vocal.Notes);
            if (pieces.Count == 1 && pieces[0].Start == note.Start && pieces[0].End == note.Start + note.Duration)
            {
                unchanged++;
            }
            else
            {
                if (overlap == OverlapPolicy.Error)
                {
                    throw new InvalidOperationException("Vocal and Ins overlap; choose vocal priority or edit the arrangement explicitly.");
                }
                changed.Add(new ChangedInsNote(index, note, [.. pieces.Select(p => new ScoreSpan(p.Start, p.End - p.Start))]));
            }
            foreach ((long start, long end) in pieces)
            {
                merged.Add(new ScoreNote(start, note.Pitch, end - start, note.Range));
            }
        }
        merged.Sort(static (a, b) => a.Start != b.Start ? a.Start.CompareTo(b.Start) : a.Pitch != b.Pitch ? a.Pitch.CompareTo(b.Pitch) : a.Duration.CompareTo(b.Duration));
        HashSet<long> barStarts = [.. vocal.Bars.Select(b => b.Start)];
        if (vocal.Keys.Any(k => !barStarts.Contains(k.Time)))
        {
            throw new InvalidOperationException("An inline key change occurs inside a bar; normalize its spelling without changing pitches first.");
        }
        List<ScoreBarSpec> bars = [];
        foreach (ScoreBar bar in vocal.Bars)
        {
            string key = vocal.Keys.Last(k => k.Time <= bar.Start).Key;
            string? section = null;
            foreach (ScoreSection candidate in source.Sections)
            {
                if (candidate.Start == bar.Start) section = candidate.Label;
            }
            bars.Add(new ScoreBarSpec(bar.Numerator, bar.Denominator, key, section));
        }
        List<ScoreChord> chords = [];
        if (keepChords)
        {
            foreach (ScoreChord chord in vocal.Chords)
            {
                if (chords.Count > 0 && chords[^1].Time == chord.Time)
                {
                    if (chords[^1].Symbol != chord.Symbol) throw new InvalidOperationException("Conflicting chord labels at the same time.");
                    continue;
                }
                chords.Add(chord);
            }
        }
        string converted = AbcScoreWriter.Write(source.Bpm, bars, merged, chords);
        Verify(source, AbcScoreParser.Parse(converted), merged, keepChords);
        return new InstrumentalResult(converted, vocal.Notes.Count, ins.Notes.Count, unchanged, merged.Count, keepChords, overlap, changed,
            AbcTime.Seconds(ins.DurationTicks, source.Bpm));
    }

    /// <summary>The parts of one note outside every occupied span, in time order.</summary>
    private static List<(long Start, long End)> Subtract(long start, long duration, IReadOnlyList<ScoreNote> occupied)
    {
        List<(long Start, long End)> pieces = [(start, start + duration)];
        foreach (ScoreNote span in occupied)
        {
            long left = span.Start;
            long right = span.Start + span.Duration;
            List<(long Start, long End)> remaining = [];
            foreach ((long a, long b) in pieces)
            {
                if (right <= a || left >= b)
                {
                    remaining.Add((a, b));
                    continue;
                }
                if (a < left) remaining.Add((a, left));
                if (right < b) remaining.Add((right, b));
            }
            pieces = remaining;
        }
        return pieces;
    }

    private static void Verify(AbcScore source, AbcScore target, List<ScoreNote> merged, bool keepChords)
    {
        if (target.Vocal.Notes.Count > 0 || target.Ins.Notes.Count != merged.Count)
        {
            throw new InvalidOperationException("Internal fault: voice transfer changed the intended note events.");
        }
        for (int i = 0; i < merged.Count; i++)
        {
            if (!target.Ins.Notes[i].Sounds(merged[i])) throw new InvalidOperationException("Internal fault: voice transfer changed the intended note events.");
        }
        if (target.Ins.Bars.Count != source.Ins.Bars.Count || target.Bpm != source.Bpm)
        {
            throw new InvalidOperationException("Internal fault: voice transfer changed meter, timing or tempo.");
        }
        for (int i = 0; i < target.Ins.Bars.Count; i++)
        {
            if (!target.Ins.Bars[i].SameGrid(source.Ins.Bars[i])) throw new InvalidOperationException("Internal fault: voice transfer changed meter, timing or tempo.");
        }
        foreach (ScoreNote note in source.Vocal.Notes)
        {
            if (!target.Ins.Notes.Any(n => n.Sounds(note))) throw new InvalidOperationException("Internal fault: a vocal note was not preserved exactly.");
        }
        if (keepChords && !Runs(target.Vocal.Chords).SequenceEqual(Runs(source.Vocal.Chords)))
        {
            throw new InvalidOperationException("Internal fault: voice transfer changed harmony.");
        }
    }

    private static List<(long, string)> Runs(IReadOnlyList<ScoreChord> chords)
    {
        List<(long, string)> result = [];
        foreach (ScoreChord chord in chords)
        {
            if (result.Count == 0 || result[^1].Item2 != chord.Symbol) result.Add((chord.Time, chord.Symbol));
        }
        return result;
    }
}
