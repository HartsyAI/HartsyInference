using System.Text.Json;
using HartsyInference.Audio.Models.SheetSage2;
using Xunit;

namespace HartsyInference.Audio.Tests.SheetSage2;

/// <summary>Window stitching against the released implementation's own output: time maps, replayed prompts, accepted spans and whole clips driven by scripted decodes.</summary>
public sealed class SheetSage2StitchParityTests
{
    private static readonly ScoreTokenizer Tok = new();
    private static readonly ScoreEventCodec Codec = new(Tok);
    private static readonly WindowStitcher Stitcher = new(Tok);
    private static readonly JsonElement Reference = SheetSage2Fixtures.ReadJson("stitch.json");

    /// <summary>Every pinned time map: anchors, tempo, and positions inside, outside and on the anchors.</summary>
    [Fact]
    public void TimeMaps_MatchTheReference()
    {
        foreach (JsonProperty entry in Reference.GetProperty("timeMaps").EnumerateObject())
        {
            JsonElement want = entry.Value;
            SubbeatTimeMap map = new(Decode(want.GetProperty("stream")), want.GetProperty("targetSeconds").GetDouble());
            Assert.Equal(want.GetProperty("anchorCount").GetInt32(), map.AnchorCount);
            JsonElement period = want.GetProperty("period");
            // The released map keeps no tempo when it has no anchors; it spends the same constant inline.
            double expected = period.ValueKind == JsonValueKind.Null
                ? SubbeatTimeMap.DefaultSubbeatSeconds : period.GetDouble();
            Assert.Equal(expected, map.SubbeatSeconds);
            foreach (JsonElement probe in want.GetProperty("probes").EnumerateArray())
            {
                Assert.Equal(probe.GetProperty("seconds").GetDouble(), map.Seconds(probe.GetProperty("step").GetInt32()));
            }
        }
    }

    /// <summary>Every pinned overlap, token for token.</summary>
    [Fact]
    public void Overlaps_MatchTheReference()
    {
        foreach (JsonProperty entry in Reference.GetProperty("prefixes").EnumerateObject())
        {
            JsonElement want = entry.Value;
            SheetSage2Window window = WindowAt(want.GetProperty("start").GetDouble(), want.GetProperty("prefixEnd").GetDouble());
            (List<int>? tokens, int position) = Stitcher.OverlapPrefix(Stitched(want), window);
            Assert.Equal(want.GetProperty("base").GetInt32(), position);
            JsonElement expected = want.GetProperty("tokens");
            if (expected.ValueKind == JsonValueKind.Null) Assert.Null(tokens);
            else Assert.Equal(Ints(expected), tokens);
        }
    }

    /// <summary>Events on an accepted span's edges and a tolerance to either side. The tolerance is asymmetric so the spans tile the clip exactly once.</summary>
    [Fact]
    public void AcceptedSpans_MatchTheReferenceAtTheirEdges()
    {
        foreach (JsonProperty entry in Reference.GetProperty("boundaries").EnumerateObject())
        {
            JsonElement want = entry.Value;
            List<ScoreEvent> decoded = Decode(want.GetProperty("stream"));
            SheetSage2Window window = new(
                Start: want.GetProperty("start").GetDouble(),
                End: want.GetProperty("start").GetDouble() + SlidingWindowPlan.WindowSeconds,
                AcceptStart: want.GetProperty("acceptStart").GetDouble(),
                AcceptEnd: want.GetProperty("acceptEnd").GetDouble(),
                PrefixEnd: want.GetProperty("acceptStart").GetDouble(),
                GenerationStop: null);
            List<StitchedScoreEvent> accepted = Stitcher.WindowEvents(decoded, new SubbeatTimeMap(decoded), window,
                want.GetProperty("duration").GetDouble(), want.GetProperty("base").GetInt32());
            AssertAccepted(entry.Name, want.GetProperty("accepted"), accepted);
        }
    }

    /// <summary>Whole clips, window by window, driven through the ported plan rather than the fixture's copy of it — so the plan, the prompt it asks for and the events it accepts are checked as one pipeline.</summary>
    [Fact]
    public void Clips_MatchTheReference()
    {
        foreach (JsonProperty entry in Reference.GetProperty("clips").EnumerateObject())
        {
            JsonElement clip = entry.Value;
            double duration = clip.GetProperty("duration").GetDouble();
            IReadOnlyList<SheetSage2Window> plan = SlidingWindowPlan.For(duration);
            JsonElement windows = clip.GetProperty("windows");
            Assert.Equal(windows.GetArrayLength(), plan.Count);

            List<StitchedScoreEvent> stitched = [];
            int index = 0;
            foreach (JsonElement want in windows.EnumerateArray())
            {
                SheetSage2Window window = plan[index];
                string where = $"{entry.Name} window {index++}";
                Assert.Equal(want.GetProperty("start").GetDouble(), window.Start);
                Assert.Equal(want.GetProperty("acceptStart").GetDouble(), window.AcceptStart);
                Assert.Equal(want.GetProperty("acceptEnd").GetDouble(), window.AcceptEnd);
                Assert.Equal(want.GetProperty("prefixEnd").GetDouble(), window.PrefixEnd);

                (List<int>? prompt, int position) = Stitcher.OverlapPrefix(stitched, window);
                JsonElement expected = want.GetProperty("prefixTokens");
                if (expected.ValueKind == JsonValueKind.Null) Assert.Null(prompt);
                else Assert.Equal(Ints(expected), prompt);
                Assert.Equal(want.GetProperty("base").GetInt32(), position);

                List<ScoreEvent> decoded = Decode(want.GetProperty("stream"));
                SubbeatTimeMap times = new(decoded);
                Assert.Equal(want.GetProperty("anchorCount").GetInt32(), times.AnchorCount);
                List<StitchedScoreEvent> accepted = Stitcher.WindowEvents(decoded, times, window, duration, position);
                AssertAccepted(where, want.GetProperty("accepted"), accepted);
                stitched.AddRange(accepted);
            }
        }
    }

    /// <summary>The property the seams exist to preserve, asserted on the port's own output rather than on the fixture.</summary>
    [Fact]
    public void AClipsSeams_TakeEveryMomentExactlyOnce()
    {
        foreach (JsonProperty entry in Reference.GetProperty("clips").EnumerateObject())
        {
            JsonElement clip = entry.Value;
            double duration = clip.GetProperty("duration").GetDouble();
            IReadOnlyList<SheetSage2Window> plan = SlidingWindowPlan.For(duration);
            List<StitchedScoreEvent> stitched = [];
            int index = 0;
            foreach (JsonElement want in clip.GetProperty("windows").EnumerateArray())
            {
                SheetSage2Window window = plan[index++];
                (_, int position) = Stitcher.OverlapPrefix(stitched, window);
                List<ScoreEvent> decoded = Decode(want.GetProperty("stream"));
                stitched.AddRange(Stitcher.WindowEvents(decoded, new SubbeatTimeMap(decoded), window, duration, position));
            }
            HashSet<int> positions = [];
            for (int i = 0; i < stitched.Count; i++)
            {
                Assert.True(stitched[i].Seconds >= 0 && stitched[i].Seconds < duration,
                    $"{entry.Name}: an event at {stitched[i].Seconds} is outside a clip of {duration}");
                Assert.True(positions.Add(stitched[i].GlobalSubbeat),
                    $"{entry.Name}: position {stitched[i].GlobalSubbeat} was transcribed twice");
                if (i > 0)
                {
                    Assert.True(stitched[i].Seconds >= stitched[i - 1].Seconds,
                        $"{entry.Name}: the stream walks back at {stitched[i].Seconds}");
                }
            }
        }
    }

    /// <summary>A window that decoded nothing usable gets no prompt, which is the one case where the next window legitimately starts its reading over.</summary>
    [Fact]
    public void AnOverlapWithNothingToReplay_HasNoPrompt()
    {
        SheetSage2Window window = WindowAt(100.0, 200.0);
        Assert.Equal((null, 0), Stitcher.OverlapPrefix([], window));
    }

    /// <summary>A real transcription carried from the decoder's own tokens through stitching and into ABC, character for character.</summary>
    [Theory]
    [InlineData("real_piano30")]
    public void ARealTranscription_SurvivesStitchingIntoAbc(string fixture)
    {
        JsonDocument raw = JsonDocument.Parse(SheetSage2Fixtures.ReadText(fixture, "ref_events.json"));
        JsonElement root = raw.RootElement;
        double duration = root.GetProperty("duration").GetDouble();
        List<int> stream = Codec.EncodeEvents(RawEvents(root.GetProperty("events")));
        stream.Add(ScoreTokenizer.EosToken);
        List<ScoreEvent> decoded = Codec.DecodeSequence(stream);
        Assert.Equal(root.GetProperty("eventCount").GetInt32(), decoded.Count);

        SheetSage2Window window = Assert.Single(SlidingWindowPlan.For(duration));
        (List<int>? prompt, int position) = Stitcher.OverlapPrefix([], window);
        Assert.Null(prompt);
        List<StitchedScoreEvent> stitched =
            Stitcher.WindowEvents(decoded, new SubbeatTimeMap(decoded), window, duration, position);

        // Where the released stitching put every event and every note end, before any of it reaches the score.
        Assert.Equal(root.GetProperty("eventCount").GetInt32(), stitched.Count);
        int i = 0;
        foreach (JsonElement want in root.GetProperty("events").EnumerateArray())
        {
            StitchedScoreEvent got = stitched[i];
            Assert.Equal(want.GetProperty("time").GetDouble(), got.Seconds);
            Assert.Equal(want.GetProperty("global_subbeat").GetInt32(), got.GlobalSubbeat);
            if (want.GetProperty("values").TryGetProperty("melody", out JsonElement notes))
            {
                Assert.Equal(notes.GetArrayLength(), got.Melody!.Count);
                int n = 0;
                foreach (JsonElement note in notes.EnumerateArray())
                {
                    Assert.Equal(note.GetProperty("pitch").GetInt32(), got.Melody[n].Note.Pitch);
                    Assert.Equal(note.GetProperty("track").GetInt32(), got.Melody[n].Note.Track);
                    Assert.Equal(note.GetProperty("end_time").GetDouble(), got.Melody[n++].EndSeconds);
                }
            }
            else Assert.Null(got.Melody);
            i++;
        }

        // And the handover itself, field for field, against the released implementation's own event shape — the
        // rendering below quantizes onto a bar grid, so it would forgive a note end that moved by a hundredth.
        List<TimedScoreEvent> timed = Stitcher.ToTimedEvents(stitched);
        Assert.Equal(stitched.Count, timed.Count);
        i = 0;
        foreach (JsonElement want in root.GetProperty("events").EnumerateArray())
        {
            JsonElement values = want.GetProperty("values");
            TimedScoreEvent got = timed[i++];
            Assert.Equal(want.GetProperty("time").GetDouble(), got.Time);
            Assert.Equal(RawText(values, "key"), got.Key);
            Assert.Equal(RawText(values, "structure"), got.Structure);
            Assert.Equal(RawText(values, "chord"), got.Chord);
            if (values.TryGetProperty("rhythm", out JsonElement rhythm))
            {
                ScoreRhythm actual = got.Rhythm!.Value;
                if (rhythm.TryGetProperty("meter", out JsonElement meter))
                {
                    Assert.Equal((meter[0].GetInt32(), meter[1].GetInt32()), actual.Meter);
                }
                else Assert.Null(actual.Meter);
                if (rhythm.TryGetProperty("eighth_position", out JsonElement eighth))
                {
                    Assert.Equal(eighth.GetInt32(), actual.EighthPosition);
                }
                else Assert.Null(actual.EighthPosition);
            }
            else Assert.Null(got.Rhythm);
            if (values.TryGetProperty("melody", out JsonElement notes))
            {
                Assert.Equal(notes.GetArrayLength(), got.Melody!.Count);
                int n = 0;
                foreach (JsonElement note in notes.EnumerateArray())
                {
                    Assert.Equal(note.GetProperty("pitch").GetInt32(), got.Melody[n].Pitch);
                    Assert.Equal(note.GetProperty("track").GetInt32(), got.Melody[n].Track);
                    Assert.Equal(note.GetProperty("end_time").GetDouble(), got.Melody[n++].EndTime);
                }
            }
            else Assert.Null(got.Melody);
        }

        JsonElement abcCase = SheetSage2Fixtures.ReadJson("abc.json").GetProperty("cases").GetProperty(fixture);
        Assert.Equal(abcCase.GetProperty("melodyOnly").GetString(), AbcSerializer.EventsToAbc(timed, duration));
        Assert.Equal(abcCase.GetProperty("full").GetString(), AbcSerializer.EventsToAbc(timed, duration, melodyOnly: false));
    }

    /// <summary>An opening event whose bar position is present but empty inherits no time signature.</summary>
    [Fact]
    public void AnOpeningEventWithAnEmptyBarPosition_InheritsNoMeter()
    {
        ScoreEvent earlier = new()
        {
            Subbeat = 0,
            TokensByField = new(StringComparer.Ordinal)
            {
                ["rhythm"] = [Tok.MeterStart + 20, Tok.EighthPositionStart + 3],
            },
        };
        ScoreEvent opening = new()
        {
            Subbeat = 20,
            TokensByField = new(StringComparer.Ordinal)
            {
                ["timestamp"] = [Tok.TimeStart + 250],
                ["rhythm"] = [],
            },
        };
        List<StitchedScoreEvent> stitched =
        [
            new() { Source = earlier, Seconds = 50.0, GlobalSubbeat = 400 },
            new() { Source = opening, Seconds = 102.5, GlobalSubbeat = 820 },
        ];
        (List<int>? tokens, int position) = Stitcher.OverlapPrefix(stitched, WindowAt(100.0, 200.0));
        Assert.Equal(820, position);
        Assert.DoesNotContain(tokens!, token => token >= Tok.MeterStart && token < Tok.MeterEnd);
    }

    /// <summary>A window whose events all sit outside the clip keeps none of them, whatever its span says.</summary>
    [Fact]
    public void EventsPastTheEndOfTheClip_AreNotAccepted()
    {
        List<ScoreEvent> decoded = Decode(Reference.GetProperty("boundaries").GetProperty("acceptStartOnEvent")
            .GetProperty("stream"));
        SheetSage2Window window = new(100.0, 400.0, 0.0, 1000.0, 0.0, null);
        Assert.Empty(Stitcher.WindowEvents(decoded, new SubbeatTimeMap(decoded), window, 100.0));
    }

    private static void AssertAccepted(string where, JsonElement want, IReadOnlyList<StitchedScoreEvent> got)
    {
        Assert.Equal(want.GetArrayLength(), got.Count);
        int i = 0;
        foreach (JsonElement expected in want.EnumerateArray())
        {
            StitchedScoreEvent actual = got[i];
            string at = $"{where} event {i++}";
            Assert.Equal(expected.GetProperty("subbeat").GetInt32(), actual.Subbeat);
            Assert.Equal(expected.GetProperty("globalSubbeat").GetInt32(), actual.GlobalSubbeat);
            Assert.True(expected.GetProperty("seconds").GetDouble() == actual.Seconds,
                $"{at}: placed at {actual.Seconds}, not {expected.GetProperty("seconds").GetDouble()}");
            JsonElement timestamp = expected.GetProperty("timestamp");
            if (timestamp.ValueKind == JsonValueKind.Null) Assert.Null(actual.Timestamp);
            else Assert.Equal(timestamp.GetDouble(), actual.Timestamp!.Value);
            JsonElement ends = expected.GetProperty("noteEnds");
            Assert.Equal(ends.GetArrayLength(), actual.Melody?.Count ?? 0);
            int n = 0;
            foreach (JsonElement end in ends.EnumerateArray())
            {
                Assert.Equal(end.GetDouble(), actual.Melody![n++].EndSeconds);
            }
        }
    }

    /// <summary>A window shaped like the plan's, for a fixture that pins only where it starts and where its replayed prompt ends.</summary>
    private static SheetSage2Window WindowAt(double start, double prefixEnd) => new(
        Start: start,
        End: start + SlidingWindowPlan.WindowSeconds,
        AcceptStart: prefixEnd,
        AcceptEnd: start + SlidingWindowPlan.WindowSeconds - SlidingWindowPlan.LookaheadSeconds,
        PrefixEnd: prefixEnd,
        GenerationStop: SlidingWindowPlan.WindowSeconds - SlidingWindowPlan.LookaheadSeconds);

    private static List<ScoreEvent> Decode(JsonElement stream) => Codec.DecodeSequence(Ints(stream));

    /// <summary>The fixture's hand-built accepted events: real decoded tokens, placed where the case wants them.</summary>
    private static List<StitchedScoreEvent> Stitched(JsonElement want)
    {
        JsonElement stream = want.GetProperty("stream");
        if (stream.ValueKind == JsonValueKind.Null) return [];
        List<ScoreEvent> decoded = Decode(stream);
        double[] seconds = [.. want.GetProperty("seconds").EnumerateArray().Select(e => e.GetDouble())];
        int[] positions = [.. want.GetProperty("globalSubbeats").EnumerateArray().Select(e => e.GetInt32())];
        Assert.Equal(decoded.Count, seconds.Length);
        Assert.Equal(decoded.Count, positions.Length);
        List<StitchedScoreEvent> stitched = new(decoded.Count);
        for (int i = 0; i < decoded.Count; i++)
        {
            stitched.Add(new StitchedScoreEvent
            {
                Source = decoded[i],
                Seconds = seconds[i],
                GlobalSubbeat = positions[i],
            });
        }
        return stitched;
    }

    private static int[] Ints(JsonElement array) => [.. array.EnumerateArray().Select(e => e.GetInt32())];

    /// <summary>A real transcription's events, read back out of the raw tokens the model wrote them as.</summary>
    private static List<ScoreEvent> RawEvents(JsonElement events)
    {
        List<ScoreEvent> source = [];
        foreach (JsonElement item in events.EnumerateArray())
        {
            Dictionary<string, List<int>> fields = new(StringComparer.Ordinal);
            foreach (JsonProperty entry in item.GetProperty("tokens_by_field").EnumerateObject())
            {
                fields[entry.Name] = [.. Ints(entry.Value)];
            }
            source.Add(new ScoreEvent { Subbeat = item.GetProperty("subbeat").GetInt32(), TokensByField = fields });
        }
        return source;
    }

    private static string? RawText(JsonElement values, string name)
        => values.TryGetProperty(name, out JsonElement value) ? value.GetString() : null;
}
