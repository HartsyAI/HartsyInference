using System.Text.Json;
using System.Text.RegularExpressions;
using HartsyInference.Audio.Models.SheetSage2;
using Xunit;

namespace HartsyInference.Audio.Tests.SheetSage2;

/// <summary>The ABC serializer against the released implementation's own output, character for character, plus the inferred bar table, pitch spelling and the refusals the port adds.</summary>
public sealed class SheetSage2AbcParityTests
{
    private static readonly JsonElement Reference = SheetSage2Fixtures.ReadJson("abc.json");

    private static readonly Regex HeaderLine = new("^[A-Za-z]:", RegexOptions.None, TimeSpan.FromSeconds(2));

    private static readonly Regex QuotedText = new("\"[^\"]*\"", RegexOptions.None, TimeSpan.FromSeconds(2));

    public static TheoryData<string> CaseNames()
    {
        TheoryData<string> names = [];
        foreach (JsonProperty entry in Reference.GetProperty("cases").EnumerateObject())
        {
            names.Add(entry.Name);
        }
        return names;
    }

    [Fact]
    public void GridConstants_MatchTheReference()
    {
        int subbeatDivision = AbcSerializer.SubbeatDivision;
        Assert.Equal(Reference.GetProperty("subbeatDivision").GetInt32(), subbeatDivision);
        Assert.Equal([.. Reference.GetProperty("voiceIds").EnumerateArray().Select(e => e.GetString()!)],
            AbcSerializer.VoiceIds);
    }

    /// <summary>The whole pipeline, both modes, compared as text.</summary>
    [Theory]
    [MemberData(nameof(CaseNames))]
    public void RenderedAbc_MatchesTheReference(string name)
    {
        JsonElement want = Reference.GetProperty("cases").GetProperty(name);
        List<TimedScoreEvent> events = ReadEvents(want.GetProperty("events"));
        double duration = want.GetProperty("duration").GetDouble();
        Assert.Equal(want.GetProperty("melodyOnly").GetString(), AbcSerializer.EventsToAbc(events, duration));
        Assert.Equal(want.GetProperty("full").GetString(),
            AbcSerializer.EventsToAbc(events, duration, melodyOnly: false));
    }

    /// <summary>Melody mode is not a chord strip: chords change how notes are tied and how rests fold, so the stripped full rendering is pinned per case.</summary>
    [Theory]
    [MemberData(nameof(CaseNames))]
    public void StrippingChordsOutOfTheFullRendering_MatchesTheReference(string name)
    {
        JsonElement want = Reference.GetProperty("cases").GetProperty(name);
        List<TimedScoreEvent> events = ReadEvents(want.GetProperty("events"));
        double duration = want.GetProperty("duration").GetDouble();
        string melodyOnly = AbcSerializer.EventsToAbc(events, duration);
        string stripped = StripChords(AbcSerializer.EventsToAbc(events, duration, melodyOnly: false));
        Assert.Equal(want.GetProperty("strippedFull").GetString(), stripped);
        Assert.Equal(want.GetProperty("strippedFullEqualsMelodyOnly").GetBoolean(), stripped == melodyOnly);
    }

    /// <summary>A duration that is not a real number is refused rather than serialized.</summary>
    [Theory]
    [InlineData(double.PositiveInfinity)]
    [InlineData(double.NegativeInfinity)]
    [InlineData(double.NaN)]
    [InlineData(0.0)]
    [InlineData(-1.0)]
    public void ADurationThatIsNotARealClipLength_IsRefused(double duration)
    {
        JsonDocument raw = JsonDocument.Parse(SheetSage2Fixtures.ReadText("real_piano30", "ref_events.json"));
        List<TimedScoreEvent> events = ReadRawEvents(raw.RootElement.GetProperty("events"));
        Assert.Throws<ArgumentOutOfRangeException>(() => AbcSerializer.EventsToAbc(events, duration));
        Assert.Throws<ArgumentOutOfRangeException>(() => AbcSerializer.BuildScore(events, duration));
    }

    /// <summary>At least one pinned case has to actually diverge, or the gate above proves nothing.</summary>
    [Fact]
    public void AtLeastOneCase_DivergesUnderAChordStrip()
    {
        int diverging = 0;
        foreach (JsonProperty entry in Reference.GetProperty("cases").EnumerateObject())
        {
            if (!entry.Value.GetProperty("strippedFullEqualsMelodyOnly").GetBoolean()) diverging++;
        }
        Assert.True(diverging > 0, "the fixture no longer covers a case where melody mode is not a chord strip");
    }

    /// <summary>The inferred bar table and its diagnostics, which never reach the ABC text and so cannot be caught by comparing it — a bar wrongly flagged as a pickup renders identically until it does not.</summary>
    [Theory]
    [MemberData(nameof(CaseNames))]
    public void ResolvedScore_MatchesTheReference(string name)
    {
        JsonElement want = Reference.GetProperty("cases").GetProperty(name).GetProperty("score");
        JsonElement caseData = Reference.GetProperty("cases").GetProperty(name);
        RebuiltAbcScore score = AbcSerializer.BuildScore(ReadEvents(caseData.GetProperty("events")),
            caseData.GetProperty("duration").GetDouble(), melodyOnly: false);

        Assert.Equal(want.GetProperty("beatCount").GetInt32(), score.Beats.Count);
        Assert.Equal(want.GetProperty("subbeatCount").GetInt32(), score.SubbeatTimes.Length);
        Assert.Equal(want.GetProperty("unitDenominator").GetInt32(), AbcSerializer.AbcUnitDenominator(score));
        Assert.Equal(want.GetProperty("tempo").GetDouble(), AbcSerializer.EstimateTempo(score), 9);
        Assert.Equal([.. want.GetProperty("diagnostics").EnumerateArray().Select(e => e.GetString()!)],
            score.Diagnostics);

        JsonElement measures = want.GetProperty("measures");
        Assert.Equal(measures.GetArrayLength(), score.Measures.Count);
        int index = 0;
        foreach (JsonElement expected in measures.EnumerateArray())
        {
            Measure got = score.Measures[index++];
            Assert.Equal(expected.GetProperty("index").GetInt32(), got.Index);
            Assert.Equal(expected.GetProperty("startBeat").GetInt32(), got.StartBeat);
            Assert.Equal(expected.GetProperty("endBeat").GetInt32(), got.EndBeat);
            Assert.Equal(expected.GetProperty("numerator").GetInt32(), got.Numerator);
            Assert.Equal(expected.GetProperty("denominator").GetInt32(), got.Denominator);
            Assert.Equal(expected.GetProperty("pickup").GetBoolean(), got.Pickup);
            Assert.Equal(expected.GetProperty("partial").GetBoolean(), got.Partial);
            Assert.Equal(expected.GetProperty("inferred").GetBoolean(), got.Inferred);
            AssertNullableInt(expected.GetProperty("notatedNumerator"), got.NotatedNumerator);
            AssertNullableInt(expected.GetProperty("notatedDenominator"), got.NotatedDenominator);
            Assert.Equal(expected.GetProperty("padBefore").GetBoolean(), got.PadBefore);
            Assert.Equal(expected.GetProperty("abcNumerator").GetInt32(), got.AbcNumerator);
            Assert.Equal(expected.GetProperty("abcDenominator").GetInt32(), got.AbcDenominator);
        }

        AssertDoubles(want.GetProperty("subbeatTimes"), score.SubbeatTimes);
        AssertDoubles(want.GetProperty("subbeatQuarters"), score.SubbeatQuarters);
        Assert.Equal(ExpandInts(want.GetProperty("subbeatDenominators")), score.SubbeatDenominators);
        Assert.Equal(ExpandStrings(want.GetProperty("keyArr")), score.KeyArr);
        Assert.Equal(ExpandStrings(want.GetProperty("chordArr")), score.ChordArr);
        foreach (JsonProperty voice in want.GetProperty("voiceArrs").EnumerateObject())
        {
            Assert.Equal(ExpandInts(voice.Value), score.VoiceArrs[voice.Name]);
        }

        JsonElement structure = want.GetProperty("structureEvents");
        Assert.Equal(structure.GetArrayLength(), score.StructureEvents.Count);
        int eventIndex = 0;
        foreach (JsonElement expected in structure.EnumerateArray())
        {
            (int subbeat, string label) = score.StructureEvents[eventIndex++];
            Assert.Equal(expected[0].GetInt32(), subbeat);
            Assert.Equal(expected[1].GetString(), label);
        }
    }

    /// <summary>Melody mode zeroes the chord track rather than skipping the chord pass, so every subbeat is the no-chord label and no chord symbol can survive into the text.</summary>
    [Fact]
    public void MelodyMode_LeavesNoChordOnEverySubbeat()
    {
        JsonElement caseData = Reference.GetProperty("cases").GetProperty("chord_spellings");
        RebuiltAbcScore score = AbcSerializer.BuildScore(ReadEvents(caseData.GetProperty("events")),
            caseData.GetProperty("duration").GetDouble());
        Assert.All(score.ChordArr, chord => Assert.Equal("N", chord));
    }

    [Fact]
    public void ChordSymbols_MatchTheReference()
    {
        foreach (JsonProperty entry in Reference.GetProperty("chordSymbols").EnumerateObject())
        {
            string? expected = entry.Value.ValueKind == JsonValueKind.Null ? null : entry.Value.GetString();
            Assert.Equal(expected, AbcPitchSpelling.ChordSymbolToAbc(entry.Name));
        }
    }

    /// <summary>A chord the serializer cannot spell is refused, never rewritten as something close.</summary>
    [Fact]
    public void ChordFailures_MatchTheReference()
    {
        foreach (JsonProperty entry in Reference.GetProperty("chordFailures").EnumerateObject())
        {
            Assert.Equal("ChordSymbolError", entry.Value.GetString());
            Assert.Throws<ChordSymbolException>(() => AbcPitchSpelling.ChordSymbolToAbc(entry.Name));
        }
    }

    [Fact]
    public void KeySymbols_MatchTheReference()
    {
        foreach (JsonProperty entry in Reference.GetProperty("keySymbols").EnumerateObject())
        {
            Assert.Equal(entry.Value.GetString(), AbcPitchSpelling.KeySymbolToAbc(entry.Name));
        }
    }

    /// <summary>Each unspellable key is refused with the exception type the reference raises.</summary>
    [Fact]
    public void KeyFailures_MatchTheReference()
    {
        foreach (JsonProperty entry in Reference.GetProperty("keyFailures").EnumerateObject())
        {
            Exception error = Assert.ThrowsAny<AbcRebuildException>(
                () => AbcPitchSpelling.KeySymbolToAbc(entry.Name));
            string expected = entry.Value.GetString() == "ChordSymbolError"
                ? "ChordSymbolException" : "AbcRebuildException";
            Assert.Equal(expected, error.GetType().Name);
        }
    }

    [Fact]
    public void KeyAccidentals_MatchTheReference()
    {
        foreach (JsonProperty entry in Reference.GetProperty("keyAccidentals").EnumerateObject())
        {
            Assert.Equal([.. entry.Value.EnumerateArray().Select(e => e.GetInt32())],
                AbcPitchSpelling.GetKeyAccidentals(entry.Name));
        }
    }

    /// <summary>Every pitch class over three octaves under every pinned key signature.</summary>
    [Fact]
    public void NoteSpellings_MatchTheReference()
    {
        foreach (JsonProperty entry in Reference.GetProperty("noteSpellings").EnumerateObject())
        {
            int[] accidentals = AbcPitchSpelling.GetKeyAccidentals(entry.Name);
            int note = 48;
            foreach (JsonElement expected in entry.Value.EnumerateArray())
            {
                Assert.Equal(expected.GetString(), AbcPitchSpelling.NoteToAbc(note++, accidentals, []));
            }
        }
    }

    /// <summary>The same bar state carried across notes, which is what suppresses a repeated accidental — both parsers hold an accidental to the next barline, in every octave.</summary>
    [Fact]
    public void RunningBarAccidentals_MatchTheReference()
    {
        int[] accidentals = AbcPitchSpelling.GetKeyAccidentals("Eb");
        Dictionary<int, int> measureAccidentals = [];
        int index = 0;
        int[] notes = [63, 75, 62, 74, 63, 60, 61];
        foreach (JsonElement expected in Reference.GetProperty("noteSpellingsRunning").EnumerateArray())
        {
            Assert.Equal(expected.GetString(), AbcPitchSpelling.NoteToAbc(notes[index++], accidentals, measureAccidentals));
        }
        Assert.Equal(notes.Length, index);
    }

    [Fact]
    public void DurationSplits_MatchTheReference()
    {
        foreach (JsonProperty entry in Reference.GetProperty("durationSplits").EnumerateObject())
        {
            Assert.Equal([.. entry.Value.EnumerateArray().Select(e => e.GetInt32())],
                AbcSerializer.SplitDurationUnits(int.Parse(entry.Name)));
        }
        Assert.Throws<AbcRebuildException>(() => AbcSerializer.SplitDurationUnits(0));
        Assert.Throws<AbcRebuildException>(() => AbcSerializer.SplitDurationUnits(-4));
    }

    /// <summary>Which rendered bars fold into ABC's <c>Z</c>.</summary>
    [Fact]
    public void FullRestCompression_MatchesTheReference()
    {
        foreach (JsonProperty entry in Reference.GetProperty("compressibleFullRest").EnumerateObject())
        {
            Assert.Equal(entry.Value.GetBoolean(), AbcSerializer.IsCompressibleFullRest(entry.Name));
        }
    }

    /// <summary>The Q: header is the tempo rounded to the nearest whole number, not truncated.</summary>
    [Theory]
    [InlineData(129.6, 130)]
    [InlineData(129.4, 129)]
    public void ATempoThatIsNotWhole_RendersTheRoundedHeader(double bpm, int expected)
    {
        double period = 60.0 / bpm;
        List<TimedScoreEvent> events = [];
        for (int beat = 0; beat <= 8; beat++)
        {
            events.Add(Beat(beat * period, 4, 4, (beat % 4) * 2, key: beat == 0 ? "C:major" : null));
        }
        string abc = AbcSerializer.EventsToAbc(events, 8 * period);
        Assert.Contains($"Q:1/4={expected}", abc);
    }

    [Fact]
    public void AGridWithFewerThanTwoBeats_IsRefused()
    {
        List<TimedScoreEvent> events =
            [Beat(0.0, 4, 4, 0, key: "C:major"), new TimedScoreEvent { Time = 1.0, Chord = "C:maj" }];
        Assert.Throws<BeatGridException>(() => AbcSerializer.EventsToAbc(events, 2.0));
    }

    [Fact]
    public void BeatsThatDoNotAdvance_AreRefused()
    {
        List<TimedScoreEvent> events = [Beat(0.0, 4, 4, 0, key: "C:major"), Beat(0.0, 4, 4, 2)];
        Assert.Throws<BeatGridException>(() => AbcSerializer.EventsToAbc(events, 2.0));
    }

    /// <summary>A beat position the declared meter has no room for.</summary>
    [Fact]
    public void ABeatPositionOutsideItsOwnMeter_IsRefused()
    {
        List<TimedScoreEvent> events = [Beat(0.0, 3, 4, 0, key: "C:major"), Beat(0.5, 3, 4, 6)];
        Assert.Throws<BeatGridException>(() => AbcSerializer.EventsToAbc(events, 2.0));
        // 8ths that do not divide into whole beats have no place on the grid either.
        List<TimedScoreEvent> offGrid = [Beat(0.0, 4, 4, 0, key: "C:major"), Beat(0.5, 4, 4, 1)];
        Assert.Throws<BeatGridException>(() => AbcSerializer.EventsToAbc(offGrid, 2.0));
    }

    [Fact]
    public void AScoreWithNoKey_IsRefused()
    {
        List<TimedScoreEvent> events = [Beat(0.0, 4, 4, 0), Beat(0.5, 4, 4, 2), Beat(1.0, 4, 4, 4)];
        Assert.Throws<AbcRebuildException>(() => AbcSerializer.EventsToAbc(events, 1.5));
    }

    /// <summary>The reference indexes a two-element tuple for the voice, so a third track raises an IndexError and a negative one silently lands on the instrumental line.</summary>
    [Fact]
    public void AMelodyNoteOnANonexistentTrack_IsRefused()
    {
        foreach (int track in (int[])[2, -1])
        {
            List<TimedScoreEvent> events =
            [
                Beat(0.0, 4, 4, 0, key: "C:major", melody: [new TimedScoreNote(60, track, 0.5)]),
                Beat(0.5, 4, 4, 2), Beat(1.0, 4, 4, 4),
            ];
            Assert.Throws<MelodyVoiceException>(() => AbcSerializer.EventsToAbc(events, 1.5));
        }
    }

    /// <summary>A melody note shorter than one subbeat occupies no grid step, as a chord shorter than one subbeat does: it is dropped, not refused.
    /// A transcription ends a clip with such a note whenever its last onset sits at the boundary.</summary>
    [Fact]
    public void AMelodyNoteShorterThanOneSubbeat_IsDroppedRatherThanRefused()
    {
        List<TimedScoreEvent> events =
        [
            Beat(0.0, 4, 4, 0, key: "C:major", melody: [new TimedScoreNote(60, 0, 0.01)]),
            Beat(0.5, 4, 4, 2), Beat(1.0, 4, 4, 4), Beat(1.5, 4, 4, 6), Beat(2.0, 4, 4, 0),
        ];
        RebuiltAbcScore score = AbcSerializer.BuildScore(events, 2.5);
        Assert.DoesNotContain((60 * 2) + 3, score.VoiceArrs["Vocal"]);
    }

    /// <summary>Notes that collide on one voice are trimmed, never refused.</summary>
    [Fact]
    public void NotesThatCollideOnOneVoice_AreTrimmedRatherThanRefused()
    {
        List<TimedScoreEvent> events =
        [
            Beat(0.0, 4, 4, 0, key: "C:major",
                melody: [new TimedScoreNote(60, 0, 1.0), new TimedScoreNote(64, 0, 1.0)]),
            Beat(0.5, 4, 4, 2), Beat(1.0, 4, 4, 4), Beat(1.5, 4, 4, 6), Beat(2.0, 4, 4, 0),
        ];
        RebuiltAbcScore score = AbcSerializer.BuildScore(events, 2.5);
        // 64 * 2 + 3 is the onset code for the surviving pitch; the lower note left nothing behind.
        Assert.Equal((64 * 2) + 3, score.VoiceArrs["Vocal"][0]);
        Assert.DoesNotContain((60 * 2) + 3, score.VoiceArrs["Vocal"]);
    }

    /// <summary>A beat period below the decoder's own timestamp resolution is refused rather than extended beat by beat.</summary>
    [Fact]
    public void ABeatPeriodBelowTheDecoderResolution_IsRefusedRatherThanExtended()
    {
        List<TimedScoreEvent> events =
            [Beat(0.0, 4, 4, 0, key: "C:major"), Beat(0.001, 4, 4, 2), Beat(0.002, 4, 4, 4)];
        Assert.Throws<BeatGridException>(() => AbcSerializer.EventsToAbc(events, 600.0));
    }

    private static TimedScoreEvent Beat(double time, int numerator, int denominator, int eighth,
        string? key = null, string? chord = null, string? structure = null, TimedScoreNote[]? melody = null)
        => new()
        {
            Time = time,
            Rhythm = new ScoreRhythm((numerator, denominator), eighth),
            Key = key,
            Chord = chord,
            Structure = structure,
            Melody = melody,
        };

    /// <summary>Removes quoted chord symbols, leaving header and comment lines alone.</summary>
    private static string StripChords(string text)
    {
        string[] lines = text.Split('\n');
        for (int i = 0; i < lines.Length; i++)
        {
            if (lines[i].StartsWith('%') || HeaderLine.IsMatch(lines[i])) continue;
            lines[i] = QuotedText.Replace(lines[i], "");
        }
        return string.Join("\n", lines);
    }

    private static List<TimedScoreEvent> ReadEvents(JsonElement events)
    {
        List<TimedScoreEvent> result = [];
        foreach (JsonElement item in events.EnumerateArray())
        {
            JsonElement meter = item.GetProperty("meter");
            JsonElement eighth = item.GetProperty("eighthPosition");
            ScoreRhythm? rhythm = null;
            if (meter.ValueKind != JsonValueKind.Null || eighth.ValueKind != JsonValueKind.Null)
            {
                rhythm = new ScoreRhythm(
                    meter.ValueKind == JsonValueKind.Null ? null : (meter[0].GetInt32(), meter[1].GetInt32()),
                    eighth.ValueKind == JsonValueKind.Null ? null : eighth.GetInt32());
            }
            List<TimedScoreNote> melody = [];
            foreach (JsonElement note in item.GetProperty("melody").EnumerateArray())
            {
                melody.Add(new TimedScoreNote(note.GetProperty("pitch").GetInt32(),
                    note.GetProperty("track").GetInt32(), note.GetProperty("endTime").GetDouble()));
            }
            result.Add(new TimedScoreEvent
            {
                Time = item.GetProperty("time").GetDouble(),
                Rhythm = rhythm,
                Key = Text(item, "key"),
                Structure = Text(item, "structure"),
                Chord = Text(item, "chord"),
                Melody = melody.Count > 0 ? melody : null,
            });
        }
        return result;
    }

    /// <summary>Reads the released implementation's own event shape, with the fields nested under "values".</summary>
    private static List<TimedScoreEvent> ReadRawEvents(JsonElement events)
    {
        List<TimedScoreEvent> result = [];
        foreach (JsonElement item in events.EnumerateArray())
        {
            JsonElement values = item.GetProperty("values");
            ScoreRhythm? rhythm = null;
            if (values.TryGetProperty("rhythm", out JsonElement raw))
            {
                (int, int)? meter = raw.TryGetProperty("meter", out JsonElement pair)
                    ? (pair[0].GetInt32(), pair[1].GetInt32()) : null;
                int? eighth = raw.TryGetProperty("eighth_position", out JsonElement position)
                    ? position.GetInt32() : null;
                rhythm = new ScoreRhythm(meter, eighth);
            }
            List<TimedScoreNote> melody = [];
            if (values.TryGetProperty("melody", out JsonElement notes))
            {
                foreach (JsonElement note in notes.EnumerateArray())
                {
                    melody.Add(new TimedScoreNote(note.GetProperty("pitch").GetInt32(),
                        note.GetProperty("track").GetInt32(), note.GetProperty("end_time").GetDouble()));
                }
            }
            result.Add(new TimedScoreEvent
            {
                Time = item.GetProperty("time").GetDouble(),
                Rhythm = rhythm,
                Key = RawText(values, "key"),
                Structure = RawText(values, "structure"),
                Chord = RawText(values, "chord"),
                Melody = melody.Count > 0 ? melody : null,
            });
        }
        return result;
    }

    private static string? RawText(JsonElement values, string name)
        => values.TryGetProperty(name, out JsonElement value) ? value.GetString() : null;

    private static string? Text(JsonElement item, string name)
    {
        JsonElement value = item.GetProperty(name);
        return value.ValueKind == JsonValueKind.Null ? null : value.GetString();
    }

    private static void AssertNullableInt(JsonElement expected, int? actual)
    {
        if (expected.ValueKind == JsonValueKind.Null) Assert.Null(actual);
        else Assert.Equal(expected.GetInt32(), actual);
    }

    private static void AssertDoubles(JsonElement expected, double[] actual)
    {
        Assert.Equal(expected.GetArrayLength(), actual.Length);
        int index = 0;
        foreach (JsonElement value in expected.EnumerateArray())
        {
            Assert.Equal(value.GetDouble(), actual[index++], 12);
        }
    }

    /// <summary>Expands the fixture's run-length encoding of a per-subbeat array.</summary>
    private static int[] ExpandInts(JsonElement runs)
    {
        List<int> values = [];
        foreach (JsonElement run in runs.EnumerateArray())
        {
            values.AddRange(Enumerable.Repeat(run[1].GetInt32(), run[0].GetInt32()));
        }
        return [.. values];
    }

    private static string[] ExpandStrings(JsonElement runs)
    {
        List<string> values = [];
        foreach (JsonElement run in runs.EnumerateArray())
        {
            values.AddRange(Enumerable.Repeat(run[1].GetString()!, run[0].GetInt32()));
        }
        return [.. values];
    }
}
