using System.Text.Json;
using HartsyInference.Engine.Features.DuoIntent;
using HartsyInference.LLM.Models.Qwen3Vl;
using Xunit;

namespace HartsyInference.Engine.Tests.Duo;

/// <summary>The Intent protocol against upstream's own <c>StreamingIntent</c> (inclusionAI/Duo @068e357), run by
/// <c>tests/python-reference/duo_intent_protocol_oracle.py</c> with a scripted stand-in model and a char-level tokenizer. The engine's
/// <see cref="DuoIntentStream"/> must forward the same ids in the same segments, commit the same tokens, rewind and fall back the same way,
/// gate and end the reply on the same chunks, and select the same rows. No model weights are involved.</summary>
public sealed class DuoIntentProtocolTraceTests
{
    private static readonly JsonElement Trace = Load("duo_intent_protocol_trace.json");

    public static TheoryData<string> Scenarios => [.. Trace.GetProperty("scenarios").EnumerateArray().Select(s => s.GetProperty("name").GetString()!)];

    [Fact]
    public void PromptStrings_AreUpstreams()
    {
        // The engine's constants are the values under test; upstream's strings are the expectation.
        string[] upstream = [Trace.GetProperty("intro").GetString()!, Trace.GetProperty("instruction").GetString()!, Trace.GetProperty("cue").GetString()!];
        string[] engine = [DuoIntentText.Intro, DuoIntentText.ExplicitSpeakInstruction, DuoIntentText.SpeechCue];
        Assert.Equal(upstream, engine);
    }

    [Fact]
    public void Timestamps_FormatAsPython()
    {
        string[] want = [.. Trace.GetProperty("timestamps").EnumerateArray().Select(e => e.GetString()!)];
        string[] got = [.. Enumerable.Range(0, want.Length / 9).SelectMany(k => Enumerable.Range(0, 9).Select(j => DuoIntentText.Timestamp(k * 17, (k + 1) * 17, j)))];
        Assert.Equal(want, got);
        Assert.Contains(want, w => w == "<0.2 seconds>");   // 0.25 s, an exact binary tie, rounds to even
    }

    [Theory]
    [MemberData(nameof(Scenarios))]
    public void Stream_ReproducesUpstreamsTokenFlow(string name)
    {
        JsonElement scenario = Trace.GetProperty("scenarios").EnumerateArray().Single(s => s.GetProperty("name").GetString() == name);
        DuoIntentTokens tokens = new(new DuoIntentTestTokenizer(Map(Trace.GetProperty("specials")), Map(Trace.GetProperty("words"))));
        ScriptedForward model = new();
        DuoIntentStream stream = new(model, tokens, "<chunk_708>", scenario.GetProperty("description").GetString()!,
            new DuoIntentStreamOptions(MaxNewTokens: scenario.GetProperty("max_new_tokens").GetInt32()));

        JsonElement prefix = scenario.GetProperty("prefix");
        Assert.Equal(Ints(prefix.GetProperty("input_ids")), stream.Prefix.InputIds);
        Assert.Equal(prefix.GetProperty("keep").EnumerateArray().Select(e => e.GetBoolean()), stream.Prefix.Keep);
        Assert.Equal(Rows(prefix.GetProperty("shared_rows")), stream.SharedRows);

        foreach (JsonElement request in scenario.GetProperty("requests").EnumerateArray())
        {
            JsonElement transcript = request.GetProperty("transcript");
            DuoAlignedItem[] items = [.. transcript.GetProperty("aligned_items").EnumerateArray()
                .Select(i => new DuoAlignedItem(i.GetProperty("text").GetString()!, i.GetProperty("start_ms").GetDouble(), i.GetProperty("end_ms").GetDouble()))];
            int count = request.GetProperty("input_chunks").GetInt32();
            int startGlobal = request.GetProperty("start_global").GetInt32();
            DuoUserToken[] user = DuoUserSpeech.AlignedTokens(tokens, transcript.GetProperty("text").GetString()!, items, request.GetProperty("crop_start").GetDouble());
            AssertTokens(request.GetProperty("tokens"), user);
            int[][] bodyIds = DuoUserSpeech.TokenChunks(user, count);
            Assert.Equal(request.GetProperty("body_ids").EnumerateArray().Select(Ints), bodyIds);
            string[] texts = DuoUserSpeech.BodyTexts(tokens, bodyIds);
            Assert.Equal(request.GetProperty("body_texts").EnumerateArray().Select(e => e.GetString()), texts);
            int[] grid = Ints(request.GetProperty("grid"));
            DuoIntentVisual visual = new(grid[0], grid[1], grid[2], 2);
            stream.Begin(new DuoIntentRequest(user, bodyIds, texts, [.. Enumerable.Repeat(visual, count)]), startGlobal);
            Assert.Equal(request.GetProperty("gate").GetProperty("release_block").GetInt32(), stream.Gate.ReleaseBlock);

            foreach (JsonElement want in request.GetProperty("chunks").EnumerateArray())
            {
                if (want.GetProperty("type").GetString() == "ntp_done")
                {
                    Assert.Null(stream.Next(out string? reason));
                    Assert.Equal(want.GetProperty("reason").GetString(), reason);
                    continue;
                }
                model.Script = Ints(want.GetProperty("script"));
                model.Step = 0;
                int calls = model.Calls.Count, segments = stream.History.Count;
                DuoIntentChunk chunk = stream.Next(out _) ?? throw new Xunit.Sdk.XunitException("The stream ended early.");
                string at = $"{name} chunk {chunk.GlobalIndex}";
                Assert.Equal(want.GetProperty("index").GetInt32(), chunk.GlobalIndex);
                AssertCalls(at, want.GetProperty("calls"), model.Calls.Skip(calls).ToArray());
                AssertSegments(at, want.GetProperty("segments"), stream.History.Skip(segments).ToArray());
                Assert.Equal(want.GetProperty("cached_tokens").GetInt32(), stream.CachedIds.Count);
                Assert.Equal(Ints(want.GetProperty("token_ids")), chunk.TokenIds);
                Assert.Equal(Ints(want.GetProperty("raw_token_ids")), chunk.RawTokenIds);
                Assert.Equal(want.GetProperty("text").GetString(), chunk.Text);
                Assert.Equal(want.GetProperty("action").GetString(), chunk.Speak ? "speak" : "wait");
                Assert.Equal(want.GetProperty("action_valid").GetBoolean(), chunk.ActionValid);
                Assert.Equal(want.GetProperty("gate_applied").GetBoolean(), chunk.GateApplied);
                Assert.Equal(want.GetProperty("decision_source").GetString(), chunk.DecisionSource);
                Assert.Equal(want.GetProperty("reply_complete").GetBoolean(), chunk.ReplyComplete);
                Assert.Equal(want.GetProperty("reply_wait_chunks").GetInt32(), chunk.ReplyWaitChunks);
                Assert.Equal(Ints(want.GetProperty("input_rows")), chunk.InputRows);
                int[] stateRows = Ints(want.GetProperty("intent_state_rows"));
                Assert.Equal((stateRows[0], stateRows[1]), chunk.IntentStateRows);
                Assert.Equal(want.GetProperty("ntp_ended").GetBoolean(), chunk.Ended);
                Assert.Equal(want.GetProperty("truncated").GetBoolean(), chunk.Truncated);
                Assert.Equal(want.GetProperty("user_text").GetString(), chunk.UserText);
                Assert.Equal(Rows(want.GetProperty("rows")), chunk.Rows);
            }
            stream.FinishRequest();
        }
    }

    private static void AssertTokens(JsonElement want, DuoUserToken[] got)
    {
        Assert.Equal(want.GetArrayLength(), got.Length);
        int i = 0;
        foreach (JsonElement token in want.EnumerateArray())
        {
            Assert.Equal(token.GetProperty("token_id").GetInt32(), got[i].TokenId);
            Assert.Equal(token.GetProperty("start_ms").GetDouble(), got[i].StartMs);
            Assert.Equal(token.GetProperty("end_ms").GetDouble(), got[i].EndMs);
            Assert.Equal(token.GetProperty("commit_ms").GetDouble(), got[i].CommitMs);
            i++;
        }
    }

    private static void AssertCalls(string at, JsonElement want, (int[] Ids, int Start, int Visuals)[] got)
    {
        Assert.True(want.GetArrayLength() == got.Length, $"{at}: {got.Length} forwards, upstream {want.GetArrayLength()}");
        int i = 0;
        foreach (JsonElement call in want.EnumerateArray())
        {
            Assert.Equal(Ints(call.GetProperty("ids")), got[i].Ids);
            Assert.Equal(call.GetProperty("start").GetInt32(), got[i].Start);
            Assert.Equal(call.GetProperty("visuals").GetInt32(), got[i].Visuals);
            i++;
        }
    }

    private static void AssertSegments(string at, JsonElement want, DuoIntentSegment[] got)
    {
        Assert.True(want.GetArrayLength() == got.Length, $"{at}: {got.Length} segments kept, upstream {want.GetArrayLength()}");
        int i = 0;
        foreach (JsonElement segment in want.EnumerateArray())
        {
            DuoIntentSegment s = got[i++];
            Assert.Equal(segment.GetProperty("role").GetString(), s.Role);
            Assert.Equal(Ints(segment.GetProperty("ids")), s.Ids);
            Assert.Equal(segment.GetProperty("start").GetInt32(), s.Start);
            Assert.Equal(segment.GetProperty("stop").GetInt32(), s.Stop);
            Assert.Equal(Ints(segment.GetProperty("selected")), s.Selected);
            JsonElement visual = segment.GetProperty("visual");
            int[]? wantVisual = visual.ValueKind switch
            {
                JsonValueKind.Null => null,
                JsonValueKind.Number => [visual.GetInt32()],
                _ => Ints(visual),
            };
            Assert.Equal(wantVisual, s.Visuals);
        }
    }

    private static Dictionary<string, int> Map(JsonElement element) => element.EnumerateObject().ToDictionary(p => p.Name, p => p.Value.GetInt32());

    private static int[] Ints(JsonElement element) => [.. element.EnumerateArray().Select(e => e.GetInt32())];

    /// <summary>The oracle's rows are (token id, cache position) pairs.</summary>
    private static float[] Rows(JsonElement element) => [.. element.EnumerateArray().SelectMany(r => r.EnumerateArray().Select(v => (float)v.GetInt32()))];

    private static JsonElement Load(string file)
    {
        using FileStream stream = File.OpenRead(Path.Combine(AppContext.BaseDirectory, "Fixtures", "Duo", file));
        return JsonDocument.Parse(stream).RootElement.Clone();
    }

    /// <summary>The oracle's stand-in model: a row is (token id, cache position); the next token is <c>Script[min(Step, end)]</c>, one step per
    /// forward.</summary>
    private sealed class ScriptedForward : IDuoIntentForward
    {
        private int _length;

        public int[] Script { get; set; } = [0];

        public int Step { get; set; }

        public List<(int[] Ids, int Start, int Visuals)> Calls { get; } = [];

        public int HiddenSize => 2;

        public DuoIntentForwardResult Forward(int[] ids, IReadOnlyList<DuoIntentVisual> visuals, IReadOnlyList<int> selected)
        {
            int start = _length;
            float[] rows = [.. selected.SelectMany(s => new[] { (float)ids[s], start + s })];
            _length += ids.Length;
            int token = Script[Math.Min(Step, Script.Length - 1)];
            Step++;
            Calls.Add((ids, start, visuals.Count));
            return new DuoIntentForwardResult(rows, token);
        }

        public Qwen3VlSessionMark Mark() => new(_length, _length);

        public void Rewind(Qwen3VlSessionMark mark) => _length = mark.Length;

        public void Reset() => _length = 0;
    }
}
