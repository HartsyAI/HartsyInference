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
        int firstNote = 0;
        int firstChord = 0;
        for (int i = 0; i < plan.Count; i++)
        {
            BarPlan bar = plan[i];
            // Both lists are sorted, so the first entry that can touch a bar only moves forward.
            while (firstNote < melody.Count && melody[firstNote].Start + melody[firstNote].Duration <= bar.Start) firstNote++;
            while (firstChord + 1 < harmony.Count && harmony[firstChord + 1].Time <= bar.Start) firstChord++;
            BarTokens tokens = new BarTokens(i + 1);
            ins.Add(InsBar(bar, melody, firstNote, ticksPerUnit, tokens));
            vocal.Add(VocalBar(bar, harmony, firstChord, ticksPerUnit, tokens));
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
            // A label is written on its own "% " comment line, so a line break in it would inject score lines: it is refused here.
            if (spec.Section is not null && spec.Section.AsSpan().IndexOfAny('\r', '\n') >= 0)
            {
                throw new ArgumentException($"Bar {i + 1}: a section label cannot contain a line break.", nameof(bars));
            }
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
            // Written as a comparison against the remaining length, so a huge duration cannot overflow the sum and slip past the check.
            if (note.Start < 0 || note.Duration <= 0 || note.Start > total || note.Duration > total - note.Start)
            {
                throw new ArgumentException($"Note {i + 1}: onset and duration are outside the score.", nameof(notes));
            }
        }
        sorted.Sort(ScoreNote.Order);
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

    /// <summary>The most length tokens one bar may need; a bar of a huge meter would otherwise spell millions of them.</summary>
    internal const int MaxLengthTokensPerBar = 4096;

    private sealed class BarTokens(int bar)
    {
        private int _left = MaxLengthTokensPerBar;

        /// <summary>Splits a length into tokens, refusing before it builds them when the bar's budget cannot hold them.</summary>
        internal List<int> Split(long units)
        {
            List<int> parts = [];
            if (!AbcDurations.TrySplit(units, parts, _left) || (_left -= parts.Count) < 0)
            {
                throw new InvalidOperationException($"Bar {bar} needs more than {MaxLengthTokensPerBar} length tokens; use a shorter meter or quantize the rhythm first.");
            }
            return parts;
        }
    }

    private static string Rests(long ticks, long ticksPerUnit, BarTokens tokens)
    {
        StringBuilder text = new StringBuilder();
        foreach (int part in tokens.Split(ticks / ticksPerUnit))
        {
            text.Append('z');
            if (part != 1) text.Append(part.ToString(CultureInfo.InvariantCulture));
        }
        return text.ToString();
    }

    private static string InsBar(BarPlan bar, List<ScoreNote> notes, int first, long ticksPerUnit, BarTokens tokens)
    {
        StringBuilder text = new StringBuilder();
        Dictionary<int, int> active = [];
        long cursor = bar.Start;
        bool any = false;
        for (int n = first; n < notes.Count && notes[n].Start < bar.End; n++)
        {
            ScoreNote note = notes[n];
            if (note.Start + note.Duration <= bar.Start) continue;
            any = true;
            long from = Math.Max(bar.Start, note.Start);
            long to = Math.Min(bar.End, note.Start + note.Duration);
            if (from > cursor) text.Append(Rests(from - cursor, ticksPerUnit, tokens));
            List<int> parts = tokens.Split((to - from) / ticksPerUnit);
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
        if (cursor < bar.End) text.Append(Rests(bar.End - cursor, ticksPerUnit, tokens));
        return text.ToString();
    }

    /// <param name="first">Index of the last chord that starts at or before the bar, or 0.</param>
    private static string VocalBar(BarPlan bar, List<ScoreChord> chords, int first, long ticksPerUnit, BarTokens tokens)
    {
        string? current = chords.Count > 0 && chords[first].Time <= bar.Start ? chords[first].Symbol : null;
        List<(long When, string? Symbol)> changes = [(bar.Start, current)];
        for (int i = first; i < chords.Count && chords[i].Time < bar.End; i++)
        {
            if (chords[i].Time > bar.Start) changes.Add((chords[i].Time, chords[i].Symbol));
        }
        StringBuilder text = new StringBuilder();
        for (int i = 0; i < changes.Count; i++)
        {
            long stop = i + 1 < changes.Count ? changes[i + 1].When : bar.End;
            if (changes[i].Symbol is { } symbol) text.Append('"').Append(symbol).Append('"');
            text.Append(Rests(stop - changes[i].When, ticksPerUnit, tokens));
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
        List<(long, string)> written = AbcChordRuns.Of(parsed.Vocal.Chords);
        List<(long, string)> wanted = AbcChordRuns.Of(chords);
        if (!written.SequenceEqual(wanted)) throw new InvalidOperationException("Internal fault: the written chords did not read back.");
    }
}
