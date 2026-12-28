using System.Text.Json.Nodes;
using HartsyInference.Core.Exceptions;
using HartsyInference.LLM.OutputParsing;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.LLM.Tests.ChatTemplates;

/// <summary>The reply markers read from Ergo's <c>tokenizer_config.json</c> and the parser that follows them, on a tiny tokenizer with the same control tokens.</summary>
public sealed class ControlTokenOutputParserTests
{
    private static string Fixture(string name) => Path.Combine(AppContext.BaseDirectory, "Fixtures", "Ergo", name);

    private static ControlTokenMarkers Markers() => ControlTokenMarkers.FromTokenizerConfig(File.ReadAllText(Fixture("tokenizer_config.json")))!;

    private static SentencePieceBpeTokenizer Tokenizer() =>
        SentencePieceBpeTokenizer.FromFile(Fixture("tokenizer_tiny.json"), new SentencePieceBpeOptions { EosToken = "<ctrl100>", StopTokens = ["<eos>"] });

    private static int Id(SentencePieceBpeTokenizer t, string literal) => t.SpecialId(literal)!.Value;

    private static int[] Text(SentencePieceBpeTokenizer t, string text) => t.EncodeOrdinary(text);

    private static (List<ParsedEvent> Events, ParsedAssistant Result) Run(OutputParserState state, params int[][] chunks)
    {
        SentencePieceBpeTokenizer tokenizer = Tokenizer();
        ControlTokenOutputParser parser = new(tokenizer, Markers(), state);
        List<ParsedEvent> events = [];
        foreach (int id in chunks.SelectMany(static c => c)) parser.Push(id, events.Add);
        parser.Finish(events.Add);
        return (events, parser.Result);
    }

    [Fact]
    public void MarkersAreReadFromTheShippedResponseTemplate()
    {
        ControlTokenMarkers markers = Markers();

        Assert.Equal("<ctrl1>", markers.ReasoningOpen);
        Assert.Equal("<ctrl2>", markers.ReasoningClose);
        Assert.Equal("<ctrl3>", markers.ToolCallOpen);
        Assert.Equal("<ctrl4>", markers.ToolCallClose);
        Assert.Equal(["<ctrl100>", "<eos>"], markers.Stops);
        Assert.True(ControlTokenOutputParser.Handles(markers, Tokenizer()));
    }

    [Fact]
    public void ATokenizerConfigWithoutAResponseTemplate_HasNoMarkers()
    {
        Assert.Null(ControlTokenMarkers.FromTokenizerConfig("""{"bos_token": "<bos>"}"""));
    }

    [Theory]
    [InlineData("reasoning-not-text")]
    [InlineData("calls-not-json")]
    [InlineData("calls-other-transform")]
    [InlineData("no-close")]
    [InlineData("no-reasoning-field")]
    [InlineData("no-tool-open")]
    public void UnimplementedResponseTemplates_AreRefusedByName(string defect)
    {
        JsonObject root = JsonNode.Parse(File.ReadAllText(Fixture("tokenizer_config.json")))!.AsObject();
        JsonObject fields = root["response_template"]!["fields"]!.AsObject();
        switch (defect)
        {
            case "reasoning-not-text": fields["reasoning_content"]!["content"] = "json"; break;
            case "calls-not-json": fields["tool_calls"]!["content"] = "text"; break;
            case "calls-other-transform": fields["tool_calls"]!["transform"]!["function"] = "{content.function}"; break;
            case "no-close": fields["content"]!.AsObject().Remove("close"); break;
            case "no-reasoning-field": fields.Remove("reasoning_content"); break;
            case "no-tool-open": fields["tool_calls"]!.AsObject().Remove("open"); break;
        }

        Assert.Throws<HartsyInferenceException>(() => ControlTokenMarkers.FromTokenizerConfig(root.ToJsonString()));
    }

    [Fact]
    public void ReasoningThenAnswer_StreamAsTheirOwnEvents_AndAStopEndsTheTurn()
    {
        SentencePieceBpeTokenizer t = Tokenizer();

        (List<ParsedEvent> events, ParsedAssistant result) = Run(OutputParserState.Reasoning,
            Text(t, "add them"), [Id(t, "<ctrl2>")], Text(t, "the answer"), [Id(t, "<ctrl100>")], Text(t, "ignored after stop"));

        Assert.Equal("add them", result.Reasoning);
        Assert.Equal("the answer", result.Content);
        Assert.True(result.Completed);
        Assert.False(result.Malformed);
        Assert.Equal(ParsedEventKind.Stop, events[^1].Kind);
        Assert.Equal("add them", string.Concat(events.Where(static e => e.Kind == ParsedEventKind.ReasoningDelta).Select(static e => e.Text)));
        Assert.Equal("the answer", string.Concat(events.Where(static e => e.Kind == ParsedEventKind.ContentDelta).Select(static e => e.Text)));
    }

    [Fact]
    public void ReasoningOnlyMarkersKeepReasoningSeparateWithoutAToolFormat()
    {
        SentencePieceBpeTokenizer tokenizer = Tokenizer();
        ControlTokenMarkers markers = Markers() with { ToolCallOpen = null, ToolCallClose = null };
        Assert.True(ControlTokenOutputParser.Handles(markers, tokenizer));

        ControlTokenOutputParser parser = new(tokenizer, markers, OutputParserState.Content);
        List<ParsedEvent> events = [];
        int[] ids = [Id(tokenizer, "<ctrl1>"), .. Text(tokenizer, "check"),
            Id(tokenizer, "<ctrl2>"), .. Text(tokenizer, "answer"), Id(tokenizer, "<ctrl100>")];
        foreach (int id in ids)
            parser.Push(id, events.Add);

        Assert.Equal("check", parser.Result.Reasoning);
        Assert.Equal("answer", parser.Result.Content);
        Assert.Empty(parser.Result.ToolCalls);
        Assert.Equal(ParsedEventKind.Stop, events[^1].Kind);
    }

    [Fact]
    public void ANonThinkingTurn_StartsInContent_AndEosAlsoStops()
    {
        SentencePieceBpeTokenizer t = Tokenizer();

        (_, ParsedAssistant result) = Run(OutputParserState.Content, Text(t, "plain"), [Id(t, "<eos>")]);

        Assert.Equal("plain", result.Content);
        Assert.Equal("", result.Reasoning);
        Assert.True(result.Completed);
    }

    [Fact]
    public void ToolCalls_AreParsedFromTheirJsonBody_AndTextAroundThemIsKept()
    {
        SentencePieceBpeTokenizer t = Tokenizer();
        string first = """{"name":"get_weather","arguments":{"city":"Paris","unit":"c"}}""";
        string second = """{"name":"clock","arguments":"{\"zone\":\"UTC\"}"}""";

        (List<ParsedEvent> events, ParsedAssistant result) = Run(OutputParserState.Reasoning,
            Text(t, "thinking"), [Id(t, "<ctrl2>")], Text(t, "calling "), [Id(t, "<ctrl3>")], Text(t, first), [Id(t, "<ctrl4>")],
            [Id(t, "<ctrl3>")], Text(t, second), [Id(t, "<ctrl4>")], Text(t, " done"), [Id(t, "<ctrl100>")]);

        Assert.Equal(2, result.ToolCalls.Count);
        Assert.Equal(("call_0", "get_weather", """{"city":"Paris","unit":"c"}"""), (result.ToolCalls[0].Id, result.ToolCalls[0].Name, result.ToolCalls[0].ArgumentsJson));
        Assert.Equal(("call_1", "clock", """{"zone":"UTC"}"""), (result.ToolCalls[1].Id, result.ToolCalls[1].Name, result.ToolCalls[1].ArgumentsJson));
        Assert.Equal("calling  done", result.Content);
        Assert.Equal(
            [ParsedEventKind.ToolCallBegin, ParsedEventKind.ToolCallArgsDelta, ParsedEventKind.ToolCallEnd, ParsedEventKind.ToolCallBegin, ParsedEventKind.ToolCallArgsDelta, ParsedEventKind.ToolCallEnd],
            events.Where(static e => e.Kind is >= ParsedEventKind.ToolCallBegin and <= ParsedEventKind.ToolCallEnd).Select(static e => e.Kind));
        Assert.False(result.Malformed);
    }

    [Theory]
    [InlineData("{not json")]
    [InlineData("[1,2]")]
    [InlineData("""{"arguments":{}}""")]
    [InlineData("""{"name":"","arguments":{}}""")]
    public void AMalformedToolCall_IsReportedAndDropped_AndTheTurnGoesOn(string body)
    {
        SentencePieceBpeTokenizer t = Tokenizer();

        (List<ParsedEvent> events, ParsedAssistant result) = Run(OutputParserState.Content,
            [Id(t, "<ctrl3>")], Text(t, body), [Id(t, "<ctrl4>")], Text(t, "after"), [Id(t, "<ctrl100>")]);

        Assert.Empty(result.ToolCalls);
        Assert.True(result.Malformed);
        Assert.Contains(events, static e => e.Kind == ParsedEventKind.Malformed);
        Assert.Equal("after", result.Content);
        // A call that closed is not a truncated one: its broken body is still dropped.
        Assert.False(result.ToolCallTruncated);
    }

    /// <summary>A call the token limit cut used to be reported malformed and dropped, so a reply that was nothing but a long call came back
    /// empty. It is
    /// now the end of the content, from its open marker on, and never a call.</summary>
    [Fact]
    public void AToolCallThatNeverCloses_IsReturnedAsContent_NotAsACall()
    {
        SentencePieceBpeTokenizer t = Tokenizer();

        (List<ParsedEvent> events, ParsedAssistant result) =
            Run(OutputParserState.Content, Text(t, "ok "), [Id(t, "<ctrl3>")], Text(t, """{"name":"x","argu"""));

        Assert.Empty(result.ToolCalls);
        Assert.Equal("""ok <ctrl3>{"name":"x","argu""", result.Content);
        Assert.True(result.ToolCallTruncated);
        Assert.False(result.Malformed);
        Assert.True(result.Completed);
        Assert.Equal(result.Content, string.Concat(events.Where(static e => e.Kind == ParsedEventKind.ContentDelta).Select(static e => e.Text)));
        ParsedEvent truncated = Assert.Single(events, static e => e.Kind == ParsedEventKind.ToolCallTruncated);
        Assert.Equal(("x", 0), (truncated.Text, truncated.ToolCallIndex));
        Assert.Equal([ParsedEventKind.ContentDelta, ParsedEventKind.ToolCallTruncated, ParsedEventKind.Stop],
            events.TakeLast(3).Select(static e => e.Kind));
        Assert.DoesNotContain(events, static e => e.Kind is ParsedEventKind.ToolCallBegin or ParsedEventKind.Malformed);
    }

    [Theory]
    [InlineData("""{"na""", null)]
    [InlineData("""{"name":"get_wea""", null)]
    [InlineData("{\"name\":\"get_weather\"", "get_weather")]
    [InlineData("""{"name": "get_weather", "arguments": {"city": "Par""", "get_weather")]
    [InlineData("", null)]
    public void ATruncatedJsonCall_NamesItsFunction_OnceTheNameIsWritten(string body, string? name)
    {
        SentencePieceBpeTokenizer t = Tokenizer();

        (List<ParsedEvent> events, ParsedAssistant result) = Run(OutputParserState.Content, [Id(t, "<ctrl3>")], Text(t, body));

        Assert.Equal("<ctrl3>" + body, result.Content);
        Assert.Equal(name, Assert.Single(events, static e => e.Kind == ParsedEventKind.ToolCallTruncated).Text);
    }

    [Fact]
    public void AStopTokenInsideAnOpenCall_AlsoReturnsItAsContent()
    {
        SentencePieceBpeTokenizer t = Tokenizer();

        (_, ParsedAssistant result) =
            Run(OutputParserState.Content, [Id(t, "<ctrl3>")], Text(t, """{"name":"x"""), [Id(t, "<ctrl100>")], Text(t, "ignored"));

        Assert.Empty(result.ToolCalls);
        Assert.Equal("""<ctrl3>{"name":"x""", result.Content);
        Assert.True(result.ToolCallTruncated);
    }

    [Fact]
    public void AMarkerNeverLeaksIntoText_AndMultibyteTextSplitAcrossTokensIsKeptWhole()
    {
        SentencePieceBpeTokenizer t = Tokenizer();
        int[] japanese = Text(t, "\u65e5\u672c");   // outside the tiny vocabulary: three byte pieces per character

        (List<ParsedEvent> events, ParsedAssistant result) = Run(OutputParserState.Reasoning,
            japanese, [Id(t, "<ctrl2>")], japanese, [Id(t, "<ctrl1>")], Text(t, "again"), [Id(t, "<ctrl2>")], Text(t, "end"));

        Assert.Equal("\u65e5\u672c" + "again", result.Reasoning);
        Assert.Equal("\u65e5\u672c" + "end", result.Content);
        Assert.DoesNotContain(events, static e => e.Text is not null && e.Text.Contains("<ctrl", StringComparison.Ordinal));
        Assert.All(events.Where(static e => e.Kind is ParsedEventKind.ContentDelta or ParsedEventKind.ReasoningDelta), static e => Assert.DoesNotContain('\uFFFD', e.Text!));
    }

    [Fact]
    public void ATokenizerWithoutTheControlTokens_IsNotHandled_AndTheParserRefusesIt()
    {
        SentencePieceBpeTokenizer plain = SentencePieceBpeTokenizer.FromTokenizerJson(File.ReadAllBytes(Fixture("tokenizer_tiny.json")));
        ControlTokenMarkers odd = Markers() with { ToolCallOpen = "<nope>" };

        Assert.False(ControlTokenOutputParser.Handles(odd, plain));
        Assert.Throws<InvalidOperationException>(() => new ControlTokenOutputParser(plain, odd, OutputParserState.Content));
        Assert.False(ControlTokenOutputParser.Handles(null, plain));
    }

    [Fact]
    public void ObjectArguments_AreKeptAsCompactJson_WhateverWhitespaceTheModelWrote()
    {
        SentencePieceBpeTokenizer t = Tokenizer();
        string body = "{\"name\":\"f\",\"arguments\": {\"a\": 1, \"b\": \"\u00e9\"}}";

        (_, ParsedAssistant result) = Run(OutputParserState.Content, [Id(t, "<ctrl3>")], Text(t, body), [Id(t, "<ctrl4>")], [Id(t, "<ctrl100>")]);

        Assert.Equal("{\"a\":1,\"b\":\"\u00e9\"}", Assert.Single(result.ToolCalls).ArgumentsJson);
    }
}
