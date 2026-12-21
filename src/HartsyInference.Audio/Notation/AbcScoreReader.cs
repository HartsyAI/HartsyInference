using System.Globalization;

namespace HartsyInference.Audio.Notation;

/// <summary>Reads the two-voice dialect once, for both <see cref="AbcScoreParser.Parse"/> and <see cref="AbcScoreParser.Validate"/>.
///
/// <para>A problem inside a bar is recorded and reading goes on with the next bar; the failed bar still counts for its full length
/// and drops an open tie, so it causes no follow-up error. A header or layout problem ends the reading.</para></summary>
internal sealed class AbcScoreReader
{
    private readonly string _text;
    private readonly List<AbcText.LineSpan> _spans;
    private readonly string[] _lines;
    private readonly List<ScoreProblem> _errors = [];
    private readonly List<ScoreProblem> _warnings = [];
    private readonly List<(int Line, ScoreVoiceName Voice)> _musicLines = [];
    private readonly List<ScoreSection> _sections = [];
    private readonly VoiceState[] _voices = [new VoiceState(), new VoiceState()];
    private long _bpm;
    private int _unitDenominator;
    private bool _barProblem;
    private bool _insChordReported;

    private AbcScoreReader(string text)
    {
        _text = text;
        _spans = AbcText.SplitLines(text);
        _lines = new string[_spans.Count];
        for (int i = 0; i < _lines.Length; i++)
        {
            _lines[i] = text.Substring(_spans[i].Start, _spans[i].Length);
        }
    }

    /// <summary>Reads <paramref name="text"/> and reports every problem the reader can find.</summary>
    internal static ScoreValidation Read(string text)
    {
        ArgumentNullException.ThrowIfNull(text);
        AbcScoreReader reader = new AbcScoreReader(text);
        reader.ReadAll();
        AbcScore? score = reader._errors.Count == 0 ? reader.BuildScore() : null;
        return new ScoreValidation(reader._errors, reader._warnings, score);
    }

    private void ReadAll()
    {
        if (!ReadHeader()) return;
        if (!ReadGroups()) return;
        FinishChecks();
    }

    private bool Fail(int line, int column, string message)
    {
        _errors.Add(new ScoreProblem(line, column, message));
        return false;
    }

    private bool ReadHeader()
    {
        if (_lines.Length < 12) return Fail(1, 1, "Incomplete two-voice ABC: it needs at least 12 lines.");
        if (_lines[0] != "X:1") return Fail(1, 1, "Expected the header line X:1.");
        if (_lines[1] != "T:") return Fail(2, 1, "Expected an empty title line T:.");
        if (!_lines[2].StartsWith("M:", StringComparison.Ordinal)) return Fail(3, 1, "Missing header M:.");
        if (!TryMeter(_lines[2].AsSpan(2), 3, out int numerator, out int denominator)) return false;
        string unit = _lines[3];
        if (!unit.StartsWith("L:1/", StringComparison.Ordinal) || !IsPositiveInteger(unit.AsSpan(4)))
        {
            return Fail(4, 1, "Expected L:1/<power of two>, usually L:1/32.");
        }
        if (!TryInteger(unit.AsSpan(4), 4, out long unitValue) || !AbcTime.IsDenominator(unitValue))
        {
            return Fail(4, 5, "Unsupported L: denominator; use a power of two up to 1024.");
        }
        _unitDenominator = (int)unitValue;
        string tempo = _lines[4];
        if (!tempo.StartsWith("Q:1/4=", StringComparison.Ordinal) || !IsPositiveInteger(tempo.AsSpan(6)))
        {
            return Fail(5, 1, "Expected an integer quarter-note tempo Q:1/4=<BPM>.");
        }
        if (!TryInteger(tempo.AsSpan(6), 5, out _bpm, 18)) return false;
        if (_lines[5] != AbcVoices.Definitions[0] || _lines[6] != AbcVoices.Definitions[1])
        {
            return Fail(_lines[5] != AbcVoices.Definitions[0] ? 6 : 7, 1, "Keep the two voice definitions V: Vocal and V: Ins as written.");
        }
        if (!_lines[7].StartsWith("K:", StringComparison.Ordinal)) return Fail(8, 1, "Missing header K:.");
        string key = _lines[7].Substring(2);
        if (!AbcKeySignatures.TryGetAccidentals(key, out int[] accidentals))
        {
            return Fail(8, 3, $"Unsupported key '{key}'; use a standard major or minor K: field.");
        }
        foreach (VoiceState voice in _voices)
        {
            voice.SetMeter(numerator, denominator, _unitDenominator);
            voice.Key = key;
            voice.KeyAccidentals = accidentals;
            voice.Keys.Add(new ScoreKey(0, key, new SourceRange(8, 3, 8, _lines[7].Length + 1)));
        }
        return true;
    }

    private static bool IsPositiveInteger(ReadOnlySpan<char> text)
    {
        if (text.Length == 0 || text[0] < '1' || text[0] > '9') return false;
        foreach (char c in text)
        {
            if (c < '0' || c > '9') return false;
        }
        return true;
    }

    /// <summary>Reads a positive integer, refusing one longer than <paramref name="maxDigits"/> digits.</summary>
    private bool TryInteger(ReadOnlySpan<char> text, int line, out long value, int maxDigits = 10)
    {
        value = 0;
        if (text.Length > maxDigits)
        {
            return Fail(line, 1, "The number is larger than this reader supports.");
        }
        value = long.Parse(text, NumberStyles.None, CultureInfo.InvariantCulture);
        return true;
    }

    private bool TryMeter(ReadOnlySpan<char> text, int line, out int numerator, out int denominator)
    {
        numerator = 0;
        denominator = 0;
        int slash = text.IndexOf('/');
        if (slash < 0 || !IsPositiveInteger(text[..slash]) || !IsPositiveInteger(text[(slash + 1)..]))
        {
            return Fail(line, 3, $"Unsupported meter '{text.ToString()}'; write an explicit fraction.");
        }
        ReadOnlySpan<char> bottom = text[(slash + 1)..];
        if (bottom.Length > 4 || !AbcTime.IsDenominator(long.Parse(bottom, NumberStyles.None, CultureInfo.InvariantCulture)))
        {
            return Fail(line, 3 + slash + 1, $"Unsupported meter denominator {bottom.ToString()}; use a power of two up to 1024.");
        }
        ReadOnlySpan<char> top = text[..slash];
        if (top.Length > 9)
        {
            return Fail(line, 3, "The meter numerator is larger than this reader supports.");
        }
        numerator = int.Parse(top, NumberStyles.None, CultureInfo.InvariantCulture);
        denominator = int.Parse(bottom, NumberStyles.None, CultureInfo.InvariantCulture);
        return true;
    }

    private bool ReadGroups()
    {
        int cursor = 8;
        int group = 0;
        int count = _lines.Length;
        while (cursor < count)
        {
            string? label = null;
            int labelLine = 0;
            while (cursor < count && _lines[cursor].StartsWith("% ", StringComparison.Ordinal))
            {
                label = _lines[cursor].Substring(2);
                labelLine = cursor + 1;
                if (!AbcSectionLabels.IsKnown(label))
                {
                    _warnings.Add(new ScoreProblem(cursor + 1, 3,
                        $"Section label '{label}' is outside the usual labels: {AbcSectionLabels.Text}."));
                }
                cursor++;
            }
            if (cursor == count) return Fail(count, 1, "A section comment is followed by no music.");
            group++;
            int[] counts = new int[2];
            for (int v = 0; v < 2; v++)
            {
                ScoreVoiceName name = (ScoreVoiceName)v;
                VoiceState voice = _voices[v];
                string header = "V: " + AbcVoices.Ids[v];
                if (cursor >= count || _lines[cursor] != header)
                {
                    return Fail(Math.Min(cursor + 1, count), 1, $"Group {group}: expected the line '{header}'.");
                }
                cursor++;
                bool sawMeter = false;
                bool sawKey = false;
                while (cursor < count && (_lines[cursor].StartsWith("M:", StringComparison.Ordinal)
                    || _lines[cursor].StartsWith("K:", StringComparison.Ordinal)))
                {
                    string line = _lines[cursor];
                    bool isMeter = line[0] == 'M';
                    if (isMeter ? sawMeter : sawKey) return Fail(cursor + 1, 1, $"Group {group}, {AbcVoices.Ids[v]}: duplicate {line[0]}: field.");
                    if (isMeter)
                    {
                        sawMeter = true;
                        if (!TryMeter(line.AsSpan(2), cursor + 1, out int n, out int d)) return false;
                        voice.SetMeter(n, d, _unitDenominator);
                    }
                    else
                    {
                        sawKey = true;
                        string key = line.Substring(2);
                        if (!AbcKeySignatures.TryGetAccidentals(key, out int[] accidentals))
                        {
                            return Fail(cursor + 1, 3, $"Unsupported key '{key}'; use a standard major or minor K: field.");
                        }
                        voice.Key = key;
                        voice.KeyAccidentals = accidentals;
                        voice.Keys.Add(new ScoreKey(voice.Time, key, new SourceRange(cursor + 1, 3, cursor + 1, line.Length + 1)));
                    }
                    cursor++;
                }
                if (cursor >= count) return Fail(count, 1, $"Group {group}, {AbcVoices.Ids[v]}: the music line is missing.");
                string music = _lines[cursor];
                int lineNumber = cursor + 1;
                if (!music.EndsWith('|')) return Fail(lineNumber, music.Length + 1, "A music line must end with a plain barline.");
                _musicLines.Add((cursor, name));
                cursor++;
                if (!ReadMusicLine(voice, name, music, lineNumber, label, labelLine, out counts[v])) return false;
            }
            if (counts[0] != counts[1])
            {
                return Fail(cursor, 1, $"Group {group}: the voices have different measure counts.");
            }
        }
        return true;
    }

    private bool ReadMusicLine(VoiceState voice, ScoreVoiceName name, string line, int lineNumber, string? label, int labelLine, out int barCount)
    {
        List<(int Start, int End, int Repeat)> bars = [];
        int content = line.Length - 1;
        int from = 0;
        while (from <= content)
        {
            int bar = line.IndexOf('|', from, content - from);
            int end = bar < 0 ? content : bar;
            (int start, int stop) = AbcText.Trim(line, from, end);
            if (start == stop)
            {
                barCount = 0;
                return Fail(lineNumber, start + 1, "Empty measure, or a double or repeat barline the dialect does not support.");
            }
            int repeat = 0;
            if (stop - start == 1 && line[start] == 'Z') repeat = 1;
            else if (stop - start == 2 && line[start] == 'Z' && line[start + 1] >= '2' && line[start + 1] <= '4') repeat = line[start + 1] - '0';
            bars.Add((start, stop, repeat));
            from = end + 1;
        }
        barCount = 0;
        foreach ((int _, int _, int repeat) in bars)
        {
            barCount += Math.Max(repeat, 1);
        }
        if (barCount < 1 || barCount > 4) return Fail(lineNumber, 1, "Expected 1 to 4 measures after expanding Z rests.");
        if (label is not null && name == ScoreVoiceName.Vocal)
        {
            _sections.Add(new ScoreSection(voice.Time, label, new SourceRange(labelLine, 1, labelLine, label.Length + 3)));
        }
        foreach ((int start, int stop, int repeat) in bars)
        {
            for (int i = 0; i < Math.Max(repeat, 1); i++)
            {
                (int Column, string Message, bool Fatal)? problem = ReadBar(voice, name, line, lineNumber, start, stop, repeat > 0);
                if (problem is { } found)
                {
                    _barProblem = true;
                    _errors.Add(new ScoreProblem(lineNumber, found.Column, found.Message));
                    if (found.Fatal) return false;
                }
            }
        }
        return true;
    }

    /// <summary>Reads one bar. A problem is returned, never thrown; the bar is counted either way.</summary>
    private (int Column, string Message, bool Fatal)? ReadBar(VoiceState voice, ScoreVoiceName name, string line, int lineNumber, int start, int end, bool rest)
    {
        long length = voice.BarTicks;
        long barStart = voice.Time;
        long offset = 0;
        int[] local = new int[7];
        Array.Fill(local, AbcTokenizer.NoAccidental);
        (int, string, bool)? problem = null;
        SourceRange range = new SourceRange(lineNumber, start + 1, lineNumber, end + 1);
        if (rest)
        {
            if (voice.Pending is not null) problem = (start + 1, "A tie enters a full-measure rest.", false);
            else offset = length;
        }
        else
        {
            int pos = start;
            while (pos < end && problem is null)
            {
                if (AbcText.IsSpace(line[pos]))
                {
                    pos++;
                    continue;
                }
                if (!AbcTokenizer.TryMatch(line, pos, end, out AbcToken token))
                {
                    int shown = Math.Min(24, end - pos);
                    problem = (pos + 1, $"Unsupported token at '{line.Substring(pos, shown)}'.", false);
                    break;
                }
                pos = token.End;
                if (offset >= length)
                {
                    problem = (token.Start + 1, "An event comes after the end of the measure.", false);
                    break;
                }
                problem = ReadToken(voice, name, line, lineNumber, token, barStart, ref offset, length, local);
            }
        }
        if (problem is null && offset != length)
        {
            problem = (start + 1, $"The bar holds {AbcTime.Quarters(offset)} quarter notes but the meter needs {AbcTime.Quarters(length)}.", false);
        }
        if (problem is not null) voice.Pending = null;
        if (voice.Time > AbcTime.MaxTicks - length) return (start + 1, "The score is longer than this reader supports.", true);
        voice.Bars.Add(new ScoreBar(barStart, length, voice.Numerator, voice.Denominator, range));
        voice.Time += length;
        return problem;
    }

    private (int, string, bool)? ReadToken(VoiceState voice, ScoreVoiceName name, string line, int lineNumber, AbcToken token, long barStart,
        ref long offset, long length, int[] local)
    {
        int column = token.Start + 1;
        SourceRange range = new SourceRange(lineNumber, column, lineNumber, token.End + 1);
        if (token.Kind == AbcTokenKind.Chord)
        {
            string symbol = line.Substring(token.TextStart, token.TextEnd - token.TextStart);
            if (!AbcChordSymbols.IsChord(symbol)) return (column, $"Unsupported chord symbol '{symbol}'.", false);
            voice.Chords.Add(new ScoreChord(barStart + offset, symbol, range));
            if (name == ScoreVoiceName.Ins && !_insChordReported)
            {
                _insChordReported = true;
                _errors.Add(new ScoreProblem(lineNumber, column, "Chord symbols belong in the Vocal voice, not in Ins."));
            }
            return null;
        }
        if (token.Kind == AbcTokenKind.Key)
        {
            string key = line.Substring(token.TextStart, token.TextEnd - token.TextStart);
            if (!AbcKeySignatures.TryGetAccidentals(key, out int[] accidentals))
            {
                return (column, $"Unsupported key '{key}'; use a standard major or minor K: field.", false);
            }
            voice.Key = key;
            voice.KeyAccidentals = accidentals;
            voice.Keys.Add(new ScoreKey(barStart + offset, key, range));
            Array.Fill(local, AbcTokenizer.NoAccidental);
            return null;
        }
        long units = 1;
        if (token.DurationEnd > token.DurationStart)
        {
            units = 0;
            for (int i = token.DurationStart; i < token.DurationEnd; i++)
            {
                units = Math.Min(units * 10 + (line[i] - '0'), 100000);
            }
        }
        if (!AbcDurations.IsSupported(units))
        {
            return (token.DurationEnd > token.DurationStart ? token.DurationStart + 1 : column,
                $"Unsupported duration {units}; split it into tied supported lengths.", false);
        }
        long duration = units * voice.TicksPerUnit;
        if (offset + duration > length) return (column, "A note or rest runs past the end of the measure.", false);
        int ups = 0;
        int downs = 0;
        for (int i = token.OctaveStart; i < token.OctaveEnd; i++)
        {
            if (line[i] == '\'') ups++;
            else downs++;
        }
        if (ups > 0 && downs > 0) return (column, "Mixed octave marks.", false);
        if (token.Note == 'z')
        {
            if (token.Accidental != AbcTokenizer.NoAccidental || ups + downs > 0 || token.Tie)
            {
                return (column, "A rest cannot have accidentals, octave marks or ties.", false);
            }
            if (voice.Pending is not null) return (column, "A tie enters a rest.", false);
            offset += duration;
            return null;
        }
        int letter = AbcKeySignatures.Letters.IndexOf(char.ToUpperInvariant(token.Note));
        int written = 60 + AbcKeySignatures.NaturalPitchClasses[letter] + (char.IsLower(token.Note) ? 12 : 0) + 12 * (ups - downs);
        int alteration = local[letter] != AbcTokenizer.NoAccidental ? local[letter] : voice.KeyAccidentals[letter];
        if (token.Accidental != AbcTokenizer.NoAccidental)
        {
            alteration = token.Accidental;
            local[letter] = alteration;
        }
        int pitch = written + alteration;
        if (voice.Pending is { } pending)
        {
            // An unmarked continuation keeps its tied accidental across a barline; later untied notes use the new bar's state.
            if (token.Accidental == AbcTokenizer.NoAccidental && written == pending.Written) pitch = pending.Pitch;
            if (pitch != pending.Pitch) return (column, $"A tie changes the pitch from {pending.Pitch} to {pitch}.", false);
            NoteBuilder last = voice.Notes[^1];
            last.Duration += duration;
            last.EndLine = lineNumber;
            last.EndColumn = token.End + 1;
        }
        else
        {
            if (pitch < 0 || pitch > 127) return (column, $"Pitch {pitch} is outside the MIDI range.", false);
            voice.Notes.Add(new NoteBuilder(barStart + offset, pitch, duration, lineNumber, column, token.End + 1));
        }
        voice.Pending = token.Tie ? (pitch, written) : null;
        offset += duration;
        return null;
    }

    private void FinishChecks()
    {
        for (int v = 0; v < 2; v++)
        {
            VoiceState voice = _voices[v];
            if (voice.Pending is not null)
            {
                NoteBuilder last = voice.Notes[^1];
                Fail(last.EndLine, last.EndColumn - 1, $"Unresolved tie at the end of the {AbcVoices.Ids[v]} voice.");
            }
        }
        List<ScoreBar> vocal = _voices[0].Bars;
        List<ScoreBar> ins = _voices[1].Bars;
        for (int i = 0; i < vocal.Count; i++)
        {
            if (!vocal[i].SameGrid(ins[i]))
            {
                Fail(ins[i].Range.Line, ins[i].Range.Column, "The voices have different meters or time grids.");
                break;
            }
        }
        if (_barProblem) return;
        List<ScoreKey> vocalKeys = _voices[0].Keys;
        List<ScoreKey> insKeys = _voices[1].Keys;
        int common = Math.Min(vocalKeys.Count, insKeys.Count);
        int first = 0;
        while (first < common && vocalKeys[first].Time == insKeys[first].Time && vocalKeys[first].Key == insKeys[first].Key) first++;
        if (first < Math.Max(vocalKeys.Count, insKeys.Count))
        {
            ScoreKey at = first < insKeys.Count ? insKeys[first] : vocalKeys[first];
            Fail(at.Range.Line, at.Range.Column, "The voices have different key changes.");
        }
    }

    private AbcScore BuildScore()
    {
        ScoreVoice[] built = new ScoreVoice[2];
        for (int v = 0; v < 2; v++)
        {
            VoiceState voice = _voices[v];
            List<ScoreNote> notes = new List<ScoreNote>(voice.Notes.Count);
            foreach (NoteBuilder note in voice.Notes)
            {
                notes.Add(new ScoreNote(note.Start, note.Pitch, note.Duration,
                    new SourceRange(note.Line, note.Column, note.EndLine, note.EndColumn)));
            }
            built[v] = new ScoreVoice(notes, voice.Bars, voice.Chords, voice.Keys, voice.Time);
        }
        return new AbcScore(_text, _bpm, _unitDenominator, built[0], built[1], _musicLines, _sections);
    }

    private sealed class NoteBuilder(long start, int pitch, long duration, int line, int column, int endColumn)
    {
        internal long Start { get; } = start;

        internal int Pitch { get; } = pitch;

        internal long Duration { get; set; } = duration;

        internal int Line { get; } = line;

        internal int Column { get; } = column;

        internal int EndLine { get; set; } = line;

        internal int EndColumn { get; set; } = endColumn;
    }

    private sealed class VoiceState
    {
        internal int Numerator;
        internal int Denominator;
        internal long BarTicks;
        internal long TicksPerUnit;
        internal string Key = "C";
        internal int[] KeyAccidentals = new int[7];
        internal long Time;
        internal (int Pitch, int Written)? Pending;
        internal List<NoteBuilder> Notes { get; } = [];
        internal List<ScoreBar> Bars { get; } = [];
        internal List<ScoreChord> Chords { get; } = [];
        internal List<ScoreKey> Keys { get; } = [];

        internal void SetMeter(int numerator, int denominator, int unitDenominator)
        {
            Numerator = numerator;
            Denominator = denominator;
            BarTicks = (long)numerator * (AbcTime.TicksPerWholeNote / denominator);
            TicksPerUnit = AbcTime.TicksPerWholeNote / unitDenominator;
        }
    }
}
