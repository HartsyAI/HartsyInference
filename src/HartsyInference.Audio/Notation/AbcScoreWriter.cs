using System.Globalization;
using System.Text;

namespace HartsyInference.Audio.Notation;

/// <summary>Writes a melody and a chord timeline as a two-voice score: the melody in <c>Ins</c>, the chords over rests in <c>Vocal</c>.</summary>
public static class AbcScoreWriter
{
    /// <summary>Writes the score and reads it back to check that every note and chord survived.</summary>
    /// <param name="bpm">Quarter notes per minute.</param>
    /// <param name="bars">The bars in order; the first sets the header meter and key.</param>
    /// <param name="notes">The melody; one voice, so no two notes may overlap.</param>
    /// <param name="chords">The chord timeline; no two symbols may start at the same time.</param>
    /// <exception cref="ArgumentException">An input is out of range or not representable.</exception>
    /// <exception cref="InvalidOperationException">The rhythm needs a finer unit than 1/1024, or the written score did not read back the same.</exception>
    public static string Write(long bpm, IReadOnlyList<ScoreBarSpec> bars, IReadOnlyList<ScoreNote> notes, IReadOnlyList<ScoreChord> chords)
    {
        ArgumentNullException.ThrowIfNull(bars);
        ArgumentNullException.ThrowIfNull(notes);
        ArgumentNullException.ThrowIfNull(chords);
        if (bpm <= 0) throw new ArgumentException("bpm must be a positive integer quarter-note tempo.", nameof(bpm));
        if (bars.Count == 0) throw new ArgumentException("bars must not be empty.", nameof(bars));
        List<BarPlan> plan = PlanBars(bars, out long total);
        List<ScoreNote> melody = SortedNotes(notes, total);
        List<ScoreChord> harmony = SortedChords(chords, total);
        int unit = Math.Max(32, plan.Max(bar => 4 * bar.Denominator));
        foreach (ScoreNote note in melody) unit = Math.Max(unit, Math.Max(WholeNoteDenominator(note.Start), WholeNoteDenominator(note.Duration)));
        foreach (ScoreChord chord in harmony) unit = Math.Max(unit, WholeNoteDenominator(chord.Time));
        if (unit > AbcTime.MaxUnitDenominator)
        {
            throw new InvalidOperationException("The rhythm is outside the power-of-two grid up to 1/1024; quantize it first.");
        }
        long ticksPerUnit = AbcTime.TicksPerWholeNote / unit;
        List<string> ins = [];
        List<string> vocal = [];
        foreach (BarPlan bar in plan)
        {
            ins.Add(InsBar(bar, melody, ticksPerUnit));
            vocal.Add(VocalBar(bar, harmony, ticksPerUnit));
        }
        string text = Assemble(bpm, plan, unit, vocal, ins);
        CheckRoundTrip(text, melody, harmony);
        return text;
    }

    private sealed record BarPlan(long Start, long End, int Numerator, int Denominator, string Key, string? Section);

    private static List<BarPlan> PlanBars(IReadOnlyList<ScoreBarSpec> bars, out long total)
    {
        List<BarPlan> plan = [];
        total = 0;
        string? section = null;
        for (int i = 0; i < bars.Count; i++)
        {
            ScoreBarSpec spec = bars[i];
            if (!AbcTime.IsDenominator(spec.Denominator) || spec.Numerator < 1)
            {
                throw new ArgumentException($"Bar {i + 1}: unsupported meter {spec.Numerator}/{spec.Denominator}.", nameof(bars));
            }
            if (!AbcKeySignatures.IsKey(spec.Key)) throw new ArgumentException($"Bar {i + 1}: unsupported key '{spec.Key}'.", nameof(bars));
            // The reference refuses a label outside its list; a score read from text may carry any, and the writer keeps it as written.
            section = spec.Section ?? section;
            long end = checked(total + (long)spec.Numerator * (AbcTime.TicksPerWholeNote / spec.Denominator));
            plan.Add(new BarPlan(total, end, spec.Numerator, spec.Denominator, spec.Key, section));
            total = end;
        }
        return plan;
    }

    private static List<ScoreNote> SortedNotes(IReadOnlyList<ScoreNote> notes, long total)
    {
        List<ScoreNote> sorted = [.. notes];
        for (int i = 0; i < sorted.Count; i++)
        {
            ScoreNote note = sorted[i];
            if (note.Pitch < 0 || note.Pitch > 127) throw new ArgumentException($"Note {i + 1}: pitch must be a MIDI number from 0 to 127.", nameof(notes));
            if (note.Start < 0 || note.Duration <= 0 || note.Start + note.Duration > total)
            {
                throw new ArgumentException($"Note {i + 1}: onset and duration are outside the score.", nameof(notes));
            }
        }
        sorted.Sort(static (a, b) => a.Start != b.Start ? a.Start.CompareTo(b.Start) : a.Pitch != b.Pitch ? a.Pitch.CompareTo(b.Pitch) : a.Duration.CompareTo(b.Duration));
        if (sorted.Count == 0) throw new ArgumentException("The score has no sounding notes.", nameof(notes));
        for (int i = 1; i < sorted.Count; i++)
        {
            if (sorted[i - 1].Start + sorted[i - 1].Duration > sorted[i].Start)
            {
                throw new InvalidOperationException($"Melody notes overlap at quarter {AbcTime.Quarters(sorted[i].Start)}; choose one lead line first.");
            }
        }
        return sorted;
    }

    private static List<ScoreChord> SortedChords(IReadOnlyList<ScoreChord> chords, long total)
    {
        List<ScoreChord> sorted = [.. chords];
        for (int i = 0; i < sorted.Count; i++)
        {
            if (sorted[i].Time < 0 || sorted[i].Time >= total || !AbcChordSymbols.IsChord(sorted[i].Symbol))
            {
                throw new ArgumentException($"Chord {i + 1}: unsupported symbol or onset.", nameof(chords));
            }
        }
        sorted.Sort(static (a, b) => a.Time != b.Time ? a.Time.CompareTo(b.Time) : string.CompareOrdinal(a.Symbol, b.Symbol));
        for (int i = 1; i < sorted.Count; i++)
        {
            if (sorted[i - 1].Time == sorted[i].Time)
            {
                throw new InvalidOperationException("Two chords start at the same time; choose one harmony timeline.");
            }
        }
        return sorted;
    }

    /// <summary>The denominator of a tick count taken as a fraction of a whole note.</summary>
    private static int WholeNoteDenominator(long ticks) => (int)(AbcTime.TicksPerWholeNote / AbcTime.Gcd(AbcTime.TicksPerWholeNote, ticks));

    private static string Rests(long ticks, long ticksPerUnit)
    {
        List<int> parts = [];
        AbcDurations.TrySplit(ticks / ticksPerUnit, parts);
        StringBuilder text = new StringBuilder();
        foreach (int part in parts)
        {
            text.Append('z');
            if (part != 1) text.Append(part.ToString(CultureInfo.InvariantCulture));
        }
        return text.ToString();
    }

    private static string InsBar(BarPlan bar, List<ScoreNote> notes, long ticksPerUnit)
    {
        StringBuilder text = new StringBuilder();
        Dictionary<int, int> active = [];
        long cursor = bar.Start;
        bool any = false;
        foreach (ScoreNote note in notes)
        {
            if (note.Start >= bar.End || note.Start + note.Duration <= bar.Start) continue;
            any = true;
            long from = Math.Max(bar.Start, note.Start);
            long to = Math.Min(bar.End, note.Start + note.Duration);
            if (from > cursor) text.Append(Rests(from - cursor, ticksPerUnit));
            List<int> parts = [];
            AbcDurations.TrySplit((to - from) / ticksPerUnit, parts);
            for (int i = 0; i < parts.Count; i++)
            {
                bool tie = i < parts.Count - 1 || to < note.Start + note.Duration;
                text.Append(AbcNoteSpelling.Spell(note.Pitch, bar.Key, active));
                if (parts[i] != 1) text.Append(parts[i].ToString(CultureInfo.InvariantCulture));
                if (tie) text.Append('-');
            }
            cursor = to;
        }
        if (!any) return "Z";
        if (cursor < bar.End) text.Append(Rests(bar.End - cursor, ticksPerUnit));
        return text.ToString();
    }

    private static string VocalBar(BarPlan bar, List<ScoreChord> chords, long ticksPerUnit)
    {
        string? current = null;
        foreach (ScoreChord chord in chords)
        {
            if (chord.Time <= bar.Start) current = chord.Symbol;
        }
        List<(long When, string? Symbol)> changes = [(bar.Start, current)];
        foreach (ScoreChord chord in chords)
        {
            if (chord.Time > bar.Start && chord.Time < bar.End) changes.Add((chord.Time, chord.Symbol));
        }
        StringBuilder text = new StringBuilder();
        for (int i = 0; i < changes.Count; i++)
        {
            long stop = i + 1 < changes.Count ? changes[i + 1].When : bar.End;
            if (changes[i].Symbol is { } symbol) text.Append('"').Append(symbol).Append('"');
            text.Append(Rests(stop - changes[i].When, ticksPerUnit));
        }
        return changes.Exists(change => change.Symbol is not null) ? text.ToString() : "Z";
    }

    private static string Compress(List<string> bars)
    {
        StringBuilder text = new StringBuilder();
        int index = 0;
        while (index < bars.Count)
        {
            if (bars[index] != "Z")
            {
                text.Append(bars[index++]).Append('|');
                continue;
            }
            int end = index + 1;
            while (end < bars.Count && bars[end] == "Z") end++;
            text.Append('Z');
            if (end - index > 1) text.Append(end - index);
            text.Append('|');
            index = end;
        }
        return text.ToString();
    }

    private static string Assemble(long bpm, List<BarPlan> plan, int unit, List<string> vocal, List<string> ins)
    {
        List<string> lines =
        [
            "X:1", "T:", $"M:{plan[0].Numerator}/{plan[0].Denominator}", $"L:1/{unit}",
            $"Q:1/4={bpm.ToString(CultureInfo.InvariantCulture)}", AbcVoices.Definitions[0], AbcVoices.Definitions[1], "K:" + plan[0].Key,
        ];
        int index = 0;
        while (index < plan.Count)
        {
            BarPlan bar = plan[index];
            BarPlan previous = index > 0 ? plan[index - 1] : bar;
            int end = index + 1;
            while (end < plan.Count && end - index < 4 && SameGroup(plan[end], bar)) end++;
            if (bar.Section is not null && (index == 0 || bar.Section != previous.Section)) lines.Add("% " + bar.Section);
            foreach ((string name, List<string> rendered) in new[] { ("Vocal", vocal), ("Ins", ins) })
            {
                lines.Add("V: " + name);
                if (bar.Numerator != previous.Numerator || bar.Denominator != previous.Denominator) lines.Add($"M:{bar.Numerator}/{bar.Denominator}");
                if (bar.Key != previous.Key) lines.Add("K:" + bar.Key);
                lines.Add(Compress(rendered.GetRange(index, end - index)));
            }
            index = end;
        }
        return string.Join("\n", lines) + "\n";
    }

    private static bool SameGroup(BarPlan a, BarPlan b)
        => a.Numerator == b.Numerator && a.Denominator == b.Denominator && a.Key == b.Key && a.Section == b.Section;

    private static void CheckRoundTrip(string text, List<ScoreNote> notes, List<ScoreChord> chords)
    {
        AbcScore parsed = AbcScoreParser.Parse(text);
        if (parsed.Vocal.Notes.Count > 0 || parsed.Ins.Notes.Count != notes.Count)
        {
            throw new InvalidOperationException("Internal fault: the written notes did not read back.");
        }
        for (int i = 0; i < notes.Count; i++)
        {
            if (!parsed.Ins.Notes[i].Sounds(notes[i])) throw new InvalidOperationException("Internal fault: the written notes did not read back.");
        }
        List<(long, string)> written = Runs(parsed.Vocal.Chords.Select(c => (c.Time, c.Symbol)));
        List<(long, string)> wanted = Runs(chords.Select(c => (c.Time, c.Symbol)));
        if (!written.SequenceEqual(wanted)) throw new InvalidOperationException("Internal fault: the written chords did not read back.");
    }

    /// <summary>Keeps the first event of each run of one symbol: repeating the active chord at a bar start is how the format writes it.</summary>
    private static List<(long, string)> Runs(IEnumerable<(long Time, string Symbol)> events)
    {
        List<(long, string)> result = [];
        foreach ((long time, string symbol) in events)
        {
            if (result.Count == 0 || result[^1].Item2 != symbol) result.Add((time, symbol));
        }
        return result;
    }
}
