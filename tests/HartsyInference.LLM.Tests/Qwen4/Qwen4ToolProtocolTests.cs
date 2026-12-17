using System.Text.Json;
using System.Text.Json.Nodes;
using HartsyInference.LLM.ChatTemplates;
using HartsyInference.LLM.OutputParsing;
using HartsyInference.LLM.Qwen4;
using HartsyInference.ModelAssets.Tokenizers;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>Tools, tool calls, tool results and reply parsing of the Qwen4 chat protocol, against the upstream <c>encoding_qwen4.py</c>. Fixtures:
/// <c>tests/python-reference/qwen4/chat/dump_chat_tools.py</c> (the reference encoder and parser; ids from a rank-file byte-pair encoder that
/// reproduces tiktoken's ids for <c>cases.json</c> and the README dump).</summary>
public sealed class Qwen4ToolProtocolTests
{
    private const int ThinkOpen = 248068, ThinkClose = 248069, ToolOpen = 248058, ToolClose = 248059, ImEnd = 248046;

    private static readonly string Dir = Path.Combine(AppContext.BaseDirectory, "Fixtures", "Qwen4", "chat");

    private static readonly Lazy<GgufTokenizer> Tokenizer = new(() =>
        TiktokenFileTokenizer.Load(Path.Combine(Dir, "tiktoken.model"), Qwen4ChatEncoder.PreTokenPattern, Qwen4ChatEncoder.Specials, bosId: null, eosId: ImEnd));

    private const string WeatherTool =
        """{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "zip": {"type": "string"}, "days": {"type": "integer"}}}}}""";

    private const string WriteFileTool =
        """{"type": "function", "function": {"name": "write_file", "parameters": {"type": "object", "properties": """
        + """{"path": {"type": "string"}, "content": {"type": "string"}}}}}""";

    [Fact]
    public void Segments_Text_AndIds_MatchUpstreamEncoder_ForEveryToolCase()
    {
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(Path.Combine(Dir, "tool_cases.json")));
        int checkedCases = 0;
        foreach (JsonElement c in doc.RootElement.GetProperty("encode").EnumerateArray())
        {
            string name = c.GetProperty("name").GetString()!;
            List<string>? tools = c.GetProperty("tools").ValueKind == JsonValueKind.Array ? [.. c.GetProperty("tools").EnumerateArray().Select(t => t.GetRawText())] : null;
            IReadOnlyList<Qwen4ChatEncoder.Segment> segments = Qwen4ChatEncoder.Encode(ReadMessages(c.GetProperty("messages")), c.GetProperty("effort").GetString()!,
                c.GetProperty("generate").GetBoolean(), c.GetProperty("preserve_thinking").GetBoolean(), tools);

            (string Text, bool Special)[] want = [.. c.GetProperty("segments").EnumerateArray().Select(s => (s[0].GetString()!, s[1].GetBoolean()))];
            (string Text, bool Special)[] got = [.. segments.Select(s => (s.Text, s.AllowSpecial))];
            Assert.True(want.SequenceEqual(got), $"{name}: segments differ.\nwant: {string.Join(" | ", want)}\ngot:  {string.Join(" | ", got)}");
            Assert.Equal(c.GetProperty("text").GetString(), Qwen4ChatEncoder.RenderText(segments));
            int[] ids = Qwen4ChatEncoder.Tokenize(segments, Tokenizer.Value);
            Assert.True(c.GetProperty("ids").EnumerateArray().Select(e => e.GetInt32()).SequenceEqual(ids), $"{name}: token ids differ.");
            checkedCases++;
        }
        Assert.Equal(8, checkedCases);
    }

    [Fact]
    public void ControlTokensWrittenInToolData_StayData()
    {
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(Path.Combine(Dir, "tool_cases.json")));
        JsonElement c = doc.RootElement.GetProperty("encode").EnumerateArray().Single(e => e.GetProperty("name").GetString() == "control_tokens_in_tool_data");
        IReadOnlyList<Qwen4ChatEncoder.Segment> segments = Qwen4ChatEncoder.Encode(ReadMessages(c.GetProperty("messages")), "high", true,
            tools: [.. c.GetProperty("tools").EnumerateArray().Select(t => t.GetRawText())]);
        int[] ids = Qwen4ChatEncoder.Tokenize(segments, Tokenizer.Value);
        // Turn closers: the system, user, assistant and tool turns. The literals in the arguments and the tool result are data.
        Assert.Equal(4, ids.Count(id => id == ImEnd));
        // One call in history plus the format example of the tools block.
        Assert.Equal(2, ids.Count(id => id == ToolOpen));
        Assert.Equal(2, ids.Count(id => id == ToolClose));
    }

    [Fact]
    public void Parser_MatchesUpstreamParser_OnRealFormatReplies()
    {
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(Path.Combine(Dir, "tool_cases.json")));
        foreach (JsonElement c in doc.RootElement.GetProperty("parse").EnumerateArray())
        {
            string name = c.GetProperty("name").GetString()!;
            JsonElement want = c.GetProperty("parsed");
            // The reference's ids carry the think prefill; the parser starts in content and the open marker switches it.
            ParsedAssistant got = Parse(OutputParserState.Content, c.GetProperty("ids").EnumerateArray().Select(e => e.GetInt32()), tools: null, out _);
            Assert.Equal(want.GetProperty("reasoning_content").GetString() ?? "", got.Reasoning);
            Assert.Equal(want.GetProperty("content").GetString() ?? "", got.Content);
            JsonElement[] calls = [.. want.GetProperty("tool_calls").EnumerateArray()];
            Assert.Equal(calls.Length, got.ToolCalls.Count);
            for (int i = 0; i < calls.Length; i++)
            {
                Assert.Equal(calls[i].GetProperty("name").GetString(), got.ToolCalls[i].Name);
                Assert.True(JsonNode.DeepEquals(JsonNode.Parse(calls[i].GetProperty("arguments").GetRawText()), JsonNode.Parse(got.ToolCalls[i].ArgumentsJson)),
                    $"{name}: call {i} arguments differ: want {calls[i].GetProperty("arguments").GetRawText()}, got {got.ToolCalls[i].ArgumentsJson}");
            }
            Assert.False(got.Malformed, name);
        }
    }

    [Fact]
    public void Stream_StartsInReasoning_ReasoningAndContentDeltasStayApart()
    {
        GgufTokenizer tok = Tokenizer.Value;
        int[] ids = [.. tok.EncodeOrdinary("Two and two make four."), ThinkClose, .. tok.EncodeOrdinary("The answer is 4."), ImEnd];
        ParsedAssistant result = Parse(OutputParserState.Reasoning, ids, tools: null, out List<ParsedEvent> events);

        Assert.Equal("Two and two make four.", result.Reasoning);
        Assert.Equal("The answer is 4.", result.Content);
        Assert.Equal(result.Reasoning, string.Concat(events.Where(e => e.Kind == ParsedEventKind.ReasoningDelta).Select(e => e.Text)));
        Assert.Equal(result.Content, string.Concat(events.Where(e => e.Kind == ParsedEventKind.ContentDelta).Select(e => e.Text)));
        // Every reasoning delta comes before the first content delta.
        int lastReasoning = events.FindLastIndex(e => e.Kind == ParsedEventKind.ReasoningDelta);
        int firstContent = events.FindIndex(e => e.Kind == ParsedEventKind.ContentDelta);
        Assert.True(lastReasoning < firstContent);
        Assert.DoesNotContain("think>", result.Content + result.Reasoning, StringComparison.Ordinal);
    }

    [Fact]
    public void Stream_ThatNeverClosesTheThinkBlock_IsAllReasoning_WithNoContent()
    {
        GgufTokenizer tok = Tokenizer.Value;
        ParsedAssistant result = Parse(OutputParserState.Reasoning, tok.EncodeOrdinary("Still thinking about it"), tools: null, out List<ParsedEvent> events);

        Assert.Equal("Still thinking about it", result.Reasoning);
        Assert.Equal("", result.Content);
        Assert.DoesNotContain(events, e => e.Kind == ParsedEventKind.ContentDelta);
        Assert.True(result.Completed);
    }

    [Fact]
    public void Stream_ToolCalls_EndAsBeginArgsEnd_InOrder_WithValidJsonArguments()
    {
        GgufTokenizer tok = Tokenizer.Value;
        int[] ids =
        [
            .. tok.EncodeOrdinary("Need both."), ThinkClose, ToolOpen,
            .. tok.EncodeOrdinary("\n<function=get_weather>\n<parameter=city>\nRome\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n"), ToolClose, ToolOpen,
            .. tok.EncodeOrdinary("\n<function=get_time>\n<parameter=zone>\nEurope/Rome\n</parameter>\n</function>\n"), ToolClose, ImEnd,
        ];
        ParsedAssistant result = Parse(OutputParserState.Reasoning, ids, tools: null, out List<ParsedEvent> events);

        Assert.Equal(["get_weather", "get_time"], result.ToolCalls.Select(c => c.Name));
        Assert.Equal("""{"city":"Rome","days":3}""", result.ToolCalls[0].ArgumentsJson);
        Assert.Equal("""{"zone":"Europe/Rome"}""", result.ToolCalls[1].ArgumentsJson);
        ParsedEventKind[] callEvents = [.. events.Where(e => e.Kind is ParsedEventKind.ToolCallBegin or ParsedEventKind.ToolCallArgsDelta or ParsedEventKind.ToolCallEnd).Select(e => e.Kind)];
        Assert.Equal([ParsedEventKind.ToolCallBegin, ParsedEventKind.ToolCallArgsDelta, ParsedEventKind.ToolCallEnd,
            ParsedEventKind.ToolCallBegin, ParsedEventKind.ToolCallArgsDelta, ParsedEventKind.ToolCallEnd], callEvents);
        Assert.Equal("", result.Content);
        Assert.False(result.Malformed);
    }

    [Fact]
    public void ToolSchema_KeepsAStringParameterAsText_AndTypesTheRest()
    {
        GgufTokenizer tok = Tokenizer.Value;
        int[] ids =
        [
            ToolOpen, .. tok.EncodeOrdinary("\n<function=get_weather>\n<parameter=zip>\n75001\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n"), ToolClose,
        ];
        ParsedAssistant typed = Parse(OutputParserState.Content, ids, [ToolSpec.FromJson(WeatherTool)], out _);
        ParsedAssistant untyped = Parse(OutputParserState.Content, ids, tools: null, out _);

        Assert.Equal("""{"zip":"75001","days":3}""", typed.ToolCalls[0].ArgumentsJson);
        // Without a schema the reference's rule applies: a value that parses as JSON is JSON.
        Assert.Equal("""{"zip":75001,"days":3}""", untyped.ToolCalls[0].ArgumentsJson);
    }

    [Theory]
    [InlineData("{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Rome\"}}")]
    [InlineData("\n<function=get_weather>\n<parameter=city>\nRome\n</parameter>\n")]
    [InlineData("\n<function=>\n</function>\n")]
    public void MalformedToolCallBody_IsReportedAndDropped(string body)
    {
        int[] ids = [ToolOpen, .. Tokenizer.Value.EncodeOrdinary(body), ToolClose, ImEnd];
        ParsedAssistant result = Parse(OutputParserState.Content, ids, tools: null, out List<ParsedEvent> events);

        Assert.True(result.Malformed);
        Assert.Empty(result.ToolCalls);
        Assert.Contains(events, e => e.Kind == ParsedEventKind.Malformed);
        Assert.DoesNotContain(events, e => e.Kind == ParsedEventKind.ToolCallBegin);
    }

    /// <summary>A reply that ends inside a call (the token limit cut a long <c>write_file</c>) returns what the model wrote for that call as content,
    /// from <c>&lt;tool_call&gt;</c> on, and never a partial call. Each case is the reply's ids after the open marker.</summary>
    [Theory]
    [InlineData("cut-mid-argument",
        "\n<function=write_file>\n<parameter=path>\ntests/test_app.py\n</parameter>\n<parameter=content>\nimport pytest\n\ndef test_", "write_file")]
    [InlineData("cut-after-header", "\n<function=write_file>\n", "write_file")]
    [InlineData("cut-inside-header", "\n<function=write_fi", null)]
    [InlineData("cut-before-header", "\n", null)]
    [InlineData("no-body", "", null)]
    public void AReplyCutInsideAToolCall_ReturnsTheCallAsContent(string label, string body, string? name)
    {
        GgufTokenizer tok = Tokenizer.Value;
        int[] ids = [.. tok.EncodeOrdinary("Write the test file right now."), ThinkClose, ToolOpen, .. tok.EncodeOrdinary(body)];
        ParsedAssistant result = Parse(OutputParserState.Reasoning, ids, [ToolSpec.FromJson(WriteFileTool)], out List<ParsedEvent> events);

        Assert.Equal("Write the test file right now.", result.Reasoning);
        Assert.Equal("<tool_call>" + body, result.Content);
        Assert.Empty(result.ToolCalls);
        Assert.True(result.ToolCallTruncated, label);
        Assert.False(result.Malformed, label);
        Assert.Equal(result.Content, string.Concat(events.Where(e => e.Kind == ParsedEventKind.ContentDelta).Select(e => e.Text)));
        Assert.Equal(name, Assert.Single(events, e => e.Kind == ParsedEventKind.ToolCallTruncated).Text);
        Assert.DoesNotContain(events,
            e => e.Kind is ParsedEventKind.ToolCallBegin or ParsedEventKind.ToolCallArgsDelta or ParsedEventKind.ToolCallEnd);
    }

    [Fact]
    public void TwoCompletedCalls_ThenATruncatedThird_KeepTheTwoAsCalls_AndTheThirdAsContent()
    {
        GgufTokenizer tok = Tokenizer.Value;
        const string third = "\n<function=write_file>\n<parameter=path>\nb.py\n</parameter>\n<parameter=content>\nx = ";
        int[] ids =
        [
            ToolOpen, .. tok.EncodeOrdinary("\n<function=get_weather>\n<parameter=city>\nRome\n</parameter>\n</function>\n"), ToolClose,
            ToolOpen, .. tok.EncodeOrdinary("\n<function=get_time>\n<parameter=zone>\nUTC\n</parameter>\n</function>\n"), ToolClose,
            ToolOpen, .. tok.EncodeOrdinary(third),
        ];
        ParsedAssistant result = Parse(OutputParserState.Content, ids, tools: null, out List<ParsedEvent> events);

        Assert.Equal(["get_weather", "get_time"], result.ToolCalls.Select(c => c.Name));
        Assert.Equal("<tool_call>" + third, result.Content);
        Assert.True(result.ToolCallTruncated);
        ParsedEvent truncated = Assert.Single(events, e => e.Kind == ParsedEventKind.ToolCallTruncated);
        Assert.Equal(("write_file", 2), (truncated.Text, truncated.ToolCallIndex));
        Assert.Equal(2, events.Count(e => e.Kind == ParsedEventKind.ToolCallEnd));
    }

    [Fact]
    public void AnEndOfTurnInsideAnOpenCall_AlsoReturnsItAsContent()
    {
        GgufTokenizer tok = Tokenizer.Value;
        int[] ids =
            [ToolOpen, .. tok.EncodeOrdinary("\n<function=write_file>\n<parameter=path>\na.py"), ImEnd, .. tok.EncodeOrdinary("after the stop")];
        ParsedAssistant result = Parse(OutputParserState.Content, ids, tools: null, out _);

        Assert.Equal("<tool_call>\n<function=write_file>\n<parameter=path>\na.py", result.Content);
        Assert.Empty(result.ToolCalls);
        Assert.True(result.ToolCallTruncated);
    }

    /// <summary>A cut reply sent back as the assistant turn's content (what an agent does next) carries the literal <c>&lt;tool_call&gt;</c>
    /// text. It is rendered as data, as marker text in user content or tool data is: tokenized without control tokens, so the history holds no
    /// open call and the prompt has the same control tokens as with plain content.</summary>
    [Fact]
    public void ACutCallSentBackAsAssistantContent_StaysData_NotAnOpenCall()
    {
        const string cut = "<tool_call>\n<function=write_file>\n<parameter=path>\ntests/test_app.py\n</parameter>\n"
            + "<parameter=content>\nimport pytest";
        Qwen4ChatEncoder.Message[] History(string content) =>
        [
            new("user", "Write the tests."), new("assistant", content),
            new("user", "continue; write the rest of the file in smaller pieces using edit_file or write_file for the second half only"),
        ];

        IReadOnlyList<Qwen4ChatEncoder.Segment> segments = Qwen4ChatEncoder.Encode(History(cut), "off", true, tools: [WriteFileTool]);
        int[] ids = Qwen4ChatEncoder.Tokenize(segments, Tokenizer.Value);
        int[] plain =
            Qwen4ChatEncoder.Tokenize(Qwen4ChatEncoder.Encode(History("Writing it."), "off", true, tools: [WriteFileTool]), Tokenizer.Value);

        Qwen4ChatEncoder.Segment carrier = Assert.Single(segments, s => s.Text.Contains("<function=write_file>", StringComparison.Ordinal));
        Assert.False(carrier.AllowSpecial);
        Assert.Contains(cut, Qwen4ChatEncoder.RenderText(segments), StringComparison.Ordinal);
        Assert.Equal(plain.Count(id => id == ToolOpen), ids.Count(id => id == ToolOpen));
        Assert.Equal(plain.Count(id => id == ToolClose), ids.Count(id => id == ToolClose));
        Assert.Equal(plain.Count(id => id == ImEnd), ids.Count(id => id == ImEnd));
    }

    [Fact]
    public void ACompleteReply_IsNotTruncated()
    {
        const string call = "\n<function=get_time>\n<parameter=zone>\nUTC\n</parameter>\n</function>\n";
        int[] ids = [ToolOpen, .. Tokenizer.Value.EncodeOrdinary(call), ToolClose, ImEnd];
        ParsedAssistant result = Parse(OutputParserState.Content, ids, tools: null, out List<ParsedEvent> events);

        Assert.Single(result.ToolCalls);
        Assert.False(result.ToolCallTruncated);
        Assert.DoesNotContain(events, e => e.Kind == ParsedEventKind.ToolCallTruncated);
    }

    [Fact]
    public void ArgumentsTextWithAQuoteOrNewline_ComesOutAsValidJson()
    {
        int[] ids = [ToolOpen, .. Tokenizer.Value.EncodeOrdinary("\n<function=note>\n<parameter=text>\nsay \"hi\"\nline two \\ end\n</parameter>\n</function>\n"), ToolClose];
        ParsedAssistant result = Parse(OutputParserState.Content, ids, tools: null, out _);

        JsonNode arguments = JsonNode.Parse(result.ToolCalls[0].ArgumentsJson)!;
        Assert.Equal("say \"hi\"\nline two \\ end", arguments["text"]!.GetValue<string>());
    }

    [Fact]
    public void Encoder_RefusesArgumentsThatAreNotAJsonObject_ByName()
    {
        Qwen4ChatEncoder.Message[] bad(string args) =>
            [new("user", "x"), new("assistant", "") { ToolCalls = [new Qwen4ChatEncoder.ToolCall("c1", "get_weather", args)] }];

        ArgumentException notJson = Assert.Throws<ArgumentException>(() => Qwen4ChatEncoder.Encode(bad("{city: Rome}")));
        Assert.Contains("get_weather", notJson.Message);
        Assert.Throws<ArgumentException>(() => Qwen4ChatEncoder.Encode(bad("42")));
        Assert.Throws<ArgumentException>(() => Qwen4ChatEncoder.Encode(bad("[1]")));
        // Blank arguments are no arguments, as in the reference.
        Assert.Contains("<function=get_weather>\n</function>\n", Qwen4ChatEncoder.RenderText(Qwen4ChatEncoder.Encode(bad("  "))));
    }

    [Theory]
    [InlineData(null, false, "off")]
    [InlineData(null, true, "high")]
    [InlineData(50, false, "low")]
    [InlineData(75, true, "high")]
    [InlineData(100, true, "xhigh")]
    public void Effort_MapsTheEngineNamesToQwen4Levels(int? effort, bool thinking, string want) =>
        Assert.Equal(want, Qwen4ConversationEncoder.EffortOf(new EncodeOptions { ReasoningEffort = effort, Thinking = thinking }));

    [Fact]
    public void Effort_WithNoQwen4Level_IsRefusedByName()
    {
        NotSupportedException ex = Assert.Throws<NotSupportedException>(() => Qwen4ConversationEncoder.EffortOf(new EncodeOptions { ReasoningEffort = 60, Thinking = true }));
        Assert.Contains("refused by name", ex.Message);
    }

    [Fact]
    public void Adapter_ParserStartsInReasoning_WhenAnEffortOpensThinking()
    {
        ChatTemplateEncoderAdapter adapter = new(new Qwen4ConversationEncoder());
        ChatMessage[] messages = [ChatMessage.User("hi")];
        GgufTokenizer tok = Tokenizer.Value;
        int[] ids = [.. tok.EncodeOrdinary("hmm"), ThinkClose, .. tok.EncodeOrdinary("hello"), ImEnd];

        IOutputParser withEffort = adapter.CreateParser(tok, messages, enableThinking: null, tools: null, reasoningEffort: 50);
        foreach (int id in ids) withEffort.Push(id, _ => { });
        IOutputParser off = adapter.CreateParser(tok, messages, enableThinking: false);
        foreach (int id in ids) off.Push(id, _ => { });

        Assert.Equal(("hmm", "hello"), (withEffort.Result.Reasoning, withEffort.Result.Content));
        // With thinking off the prompt closes the think block, so a stray close marker only switches sections.
        Assert.Equal(("", "hmmhello"), (off.Result.Reasoning, off.Result.Content));
    }

    [Fact]
    public void Adapter_ExplicitThinkingOff_WinsOverAnEffort()
    {
        ChatTemplateEncoderAdapter adapter = new(new Qwen4ConversationEncoder());
        ChatMessage[] messages = [ChatMessage.User("hi")];
        GgufTokenizer tok = Tokenizer.Value;

        int[] off = adapter.Encode(tok, messages, addGenerationPrompt: true, enableThinking: false, tools: null, reasoningEffort: 75);

        Assert.Equal(adapter.Encode(tok, messages, addGenerationPrompt: true, enableThinking: false), off);
        Assert.NotEqual(adapter.Encode(tok, messages, addGenerationPrompt: true, enableThinking: null, tools: null, reasoningEffort: 75), off);
        IOutputParser parser = adapter.CreateParser(tok, messages, enableThinking: false, tools: null, reasoningEffort: 75);
        parser.Push(tok.EncodeOrdinary("hello")[0], _ => { });
        Assert.Equal("", parser.Result.Reasoning);
    }

    [Fact]
    public void ConversationEncoder_RendersHistoryReasoningCallsAndResults_FromEngineMessages()
    {
        Qwen4ConversationEncoder encoder = new();
        ChatMessage[] messages =
        [
            ChatMessage.User("Weather?"),
            new("assistant", "Checking.") { ReasoningContent = "use the tool", ToolCalls = [new ChatToolCall("c1", "get_weather", "{\"city\": \"Rome\"}")] },
            ChatMessage.Tool("c1", "sunny"),
        ];
        EncodeOptions options = new() { AddGenerationPrompt = true, Thinking = true, Tools = [ToolSpec.FromJson(WeatherTool)] };
        IReadOnlyList<Qwen4ChatEncoder.Segment> protocol = Qwen4ChatEncoder.Encode(
            [new("user", "Weather?"), new("assistant", "Checking.", "use the tool") { ToolCalls = [new Qwen4ChatEncoder.ToolCall("c1", "get_weather", "{\"city\": \"Rome\"}")] },
                new("tool", "sunny") { ToolCallId = "c1" }], "high", true, tools: [WeatherTool]);
        string text = Qwen4ChatEncoder.RenderText(protocol);

        int[] ids = encoder.Encode(Tokenizer.Value, messages, options).Ids;

        Assert.Equal(Qwen4ChatEncoder.Tokenize(protocol, Tokenizer.Value), ids);
        Assert.Contains("<think>use the tool</think>Checking.<tool_call>\n<function=get_weather>\n<parameter=city>\nRome\n</parameter>\n</function>\n</tool_call>", text);
        Assert.Contains("<|im_start|>tool\nsunny\n<|im_end|>", text);
    }

    [Fact]
    public void ConversationEncoder_RefusesANamespacedCall_ByName()
    {
        ChatMessage[] messages = [ChatMessage.User("x"), new("assistant", "") { ToolCalls = [new ChatToolCall("c1", "run", "{}") { Namespace = "shell" }] }];
        NotSupportedException ex = Assert.Throws<NotSupportedException>(() => new Qwen4ConversationEncoder().Encode(Tokenizer.Value, messages, new EncodeOptions()));
        Assert.Contains("refused by name", ex.Message);
    }

    private static ParsedAssistant Parse(OutputParserState state, IEnumerable<int> ids, IReadOnlyList<ToolSpec>? tools, out List<ParsedEvent> events)
    {
        IOutputParser parser = new Qwen4ConversationEncoder().CreateParser(Tokenizer.Value, state, tools);
        List<ParsedEvent> seen = [];
        foreach (int id in ids) parser.Push(id, seen.Add);
        parser.Finish(seen.Add);
        events = seen;
        return parser.Result;
    }

    private static Qwen4ChatEncoder.Message[] ReadMessages(JsonElement messages) =>
        [.. messages.EnumerateArray().Select(m => new Qwen4ChatEncoder.Message(
            m.GetProperty("role").GetString()!,
            m.TryGetProperty("content", out JsonElement c) ? c.GetString() : null,
            m.TryGetProperty("reasoning_content", out JsonElement r) ? r.GetString() : null)
        {
            ToolCalls = m.TryGetProperty("tool_calls", out JsonElement calls)
                ? [.. calls.EnumerateArray().Select(call => new Qwen4ChatEncoder.ToolCall(call.GetProperty("id").GetString(),
                    call.GetProperty("function").GetProperty("name").GetString()!, call.GetProperty("function").GetProperty("arguments").GetString()))]
                : null,
            ToolCallId = m.TryGetProperty("tool_call_id", out JsonElement id) ? id.GetString() : null,
        })];
}
