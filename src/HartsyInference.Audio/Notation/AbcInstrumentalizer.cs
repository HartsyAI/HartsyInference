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
        List<(long Start, long End)> pieces = [];
        int unchanged = 0;
        int firstVocal = 0;
        // Both note lists are sorted and hold no overlap inside a voice, so a moving index replaces a search per note.
        for (int index = 0; index < ins.Notes.Count; index++)
        {
            ScoreNote note = ins.Notes[index];
            long end = note.Start + note.Duration;
            while (firstVocal < vocal.Notes.Count && vocal.Notes[firstVocal].Start + vocal.Notes[firstVocal].Duration <= note.Start) firstVocal++;
            Subtract(note.Start, end, vocal.Notes, firstVocal, pieces);
            if (pieces.Count == 1 && pieces[0].Start == note.Start && pieces[0].End == end)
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
            foreach ((long start, long stop) in pieces)
            {
                merged.Add(new ScoreNote(start, note.Pitch, stop - start, note.Range));
            }
        }
        merged.Sort(ScoreNote.Order);
        HashSet<long> barStarts = [.. vocal.Bars.Select(b => b.Start)];
        if (vocal.Keys.Any(k => !barStarts.Contains(k.Time)))
        {
            throw new InvalidOperationException("An inline key change occurs inside a bar; normalize its spelling without changing pitches first.");
        }
        Dictionary<long, string> sections = [];
        foreach (ScoreSection candidate in source.Sections) sections[candidate.Start] = candidate.Label;
        List<ScoreBarSpec> bars = [];
        int keyIndex = 0;
        foreach (ScoreBar bar in vocal.Bars)
        {
            while (keyIndex + 1 < vocal.Keys.Count && vocal.Keys[keyIndex + 1].Time <= bar.Start) keyIndex++;
            bars.Add(new ScoreBarSpec(bar.Numerator, bar.Denominator, vocal.Keys[keyIndex].Key, sections.GetValueOrDefault(bar.Start)));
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

    /// <summary>The parts of [<paramref name="start"/>, <paramref name="end"/>) outside every occupied span, in time order.</summary>
    /// <param name="first">The first occupied span that can reach <paramref name="start"/>.</param>
    private static void Subtract(long start, long end, IReadOnlyList<ScoreNote> occupied, int first, List<(long Start, long End)> pieces)
    {
        pieces.Clear();
        long cursor = start;
        for (int i = first; i < occupied.Count && occupied[i].Start < end; i++)
        {
            if (occupied[i].Start > cursor) pieces.Add((cursor, occupied[i].Start));
            cursor = Math.Max(cursor, occupied[i].Start + occupied[i].Duration);
        }
        if (cursor < end) pieces.Add((cursor, end));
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
        HashSet<(long, int, long)> written = [.. target.Ins.Notes.Select(n => (n.Start, n.Pitch, n.Duration))];
        foreach (ScoreNote note in source.Vocal.Notes)
        {
            if (!written.Contains((note.Start, note.Pitch, note.Duration))) throw new InvalidOperationException("Internal fault: a vocal note was not preserved exactly.");
        }
        if (keepChords && !AbcChordRuns.Of(target.Vocal.Chords).SequenceEqual(AbcChordRuns.Of(source.Vocal.Chords)))
        {
            throw new InvalidOperationException("Internal fault: voice transfer changed harmony.");
        }
    }
}
