using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.LLM.ChatTemplates;
using HartsyInference.LLM.Generation;
using HartsyInference.LLM.OutputParsing;
using HartsyInference.LLM.Qwen4;
using HartsyInference.ModelAssets.Tokenizers;
using Xunit;

namespace HartsyInference.Engine.Tests.Services;

/// <summary>A Qwen4 reply through the engine's parser wiring: the generation prompt ends with <c>&lt;think&gt;</c>, so the reply starts inside the
/// reasoning and only the close marker is generated. A request without a stream (the API's non-streamed reply) must still be parsed, or the reasoning
/// comes back as the answer.</summary>
public sealed class Qwen4ReplySplitTests
{
    private const int ThinkClose = 248069, ToolOpen = 248058, ToolClose = 248059, ImEnd = 248046;

    private static readonly Lazy<GgufTokenizer> Tokenizer = new(() =>
        TiktokenFileTokenizer.Load(FixturePath(), Qwen4ChatEncoder.PreTokenPattern, Qwen4ChatEncoder.Specials, bosId: null, eosId: ImEnd));

    private static readonly IChatTemplate Template = new ChatTemplateEncoderAdapter(new Qwen4ConversationEncoder());

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ThinkingReply_SplitsReasoningFromTheAnswer_StreamedOrNot(bool streamed)
    {
        GgufTokenizer tok = Tokenizer.Value;
        TextRequest request = new() { Messages = [new TextMessage { Role = TextRole.User, Content = "2+2?" }], EnableThinking = true };
        int[] reply = [.. tok.EncodeOrdinary("Add them."), ThinkClose, .. tok.EncodeOrdinary("4"), ImEnd];

        (IOutputParser parser, List<ParsedEvent> events) = Run(request, reply, streamed);

        Assert.Equal("Add them.", parser.Result.Reasoning);
        Assert.Equal("4", TextService.FinalText(parser, tok.Decode(reply)));
        Assert.Equal("Add them.", string.Concat(events.Where(e => e.Kind == ParsedEventKind.ReasoningDelta).Select(e => e.Text)));
        Assert.Equal("4", string.Concat(events.Where(e => e.Kind == ParsedEventKind.ContentDelta).Select(e => e.Text)));
    }

    [Fact]
    public void ThinkingReply_NonStreamedEqualsStreamed_ReasoningReportedOnce()
    {
        GgufTokenizer tok = Tokenizer.Value;
        TextRequest request = new() { Messages = [new TextMessage { Role = TextRole.User, Content = "2+2?" }], EnableThinking = true };
        int[] reply = [.. tok.EncodeOrdinary("Add them."), ThinkClose, .. tok.EncodeOrdinary("4"), ImEnd];

        (IOutputParser streamed, _) = Run(request, reply, streamed: true);
        (IOutputParser plain, _) = Run(request, reply, streamed: false);

        Assert.Equal(streamed.Result.Reasoning, plain.Result.Reasoning);
        Assert.Equal(TextService.FinalText(streamed, tok.Decode(reply)), TextService.FinalText(plain, tok.Decode(reply)));
        Assert.DoesNotContain("Add them.", TextService.FinalText(plain, tok.Decode(reply)));
    }

    [Fact]
    public void ThinkingOff_TheWholeReplyIsTheAnswer()
    {
        GgufTokenizer tok = Tokenizer.Value;
        TextRequest request = new() { Messages = [new TextMessage { Role = TextRole.User, Content = "2+2?" }], EnableThinking = false };
        int[] reply = [.. tok.EncodeOrdinary("4"), ImEnd];

        (IOutputParser parser, _) = Run(request, reply, streamed: false);

        Assert.Equal("", parser.Result.Reasoning);
        Assert.Equal("4", TextService.FinalText(parser, tok.Decode(reply)));
    }

    [Fact]
    public void NonStreamedToolCall_IsReportedWithJsonArguments()
    {
        GgufTokenizer tok = Tokenizer.Value;
        TextRequest request = new()
        {
            Messages = [new TextMessage { Role = TextRole.User, Content = "Weather in Rome?" }],
            EnableThinking = true,
            Tools = [new ToolDefinition { Name = "get_weather", Description = "Weather.", JsonSchema = """{"type":"object","properties":{"city":{"type":"string"}}}""" }],
        };
        int[] reply =
        [
            .. tok.EncodeOrdinary("Use the tool."), ThinkClose, ToolOpen,
            .. tok.EncodeOrdinary("\n<function=get_weather>\n<parameter=city>\nRome\n</parameter>\n</function>\n"), ToolClose, ImEnd,
        ];

        (IOutputParser parser, _) = Run(request, reply, streamed: false);

        ChatToolCall call = Assert.Single(parser.Result.ToolCalls);
        Assert.Equal(("get_weather", """{"city":"Rome"}"""), (call.Name, call.ArgumentsJson));
        Assert.Equal("", TextService.FinalText(parser, tok.Decode(reply)));
    }

    /// <summary>The soak's empty replies: the model closed its reasoning and began a <c>write_file</c> call that ran past
    /// <c>max_tokens</c>. The reply's
    /// answer is that call as text, streamed or not, the call is not reported, the stop stays a length stop and the outcome is marked.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AReplyCutInsideAWriteFileCall_ComesBackAsText_StreamedOrNot(bool streamed)
    {
        GgufTokenizer tok = Tokenizer.Value;
        TextRequest request = new()
        {
            Messages = [new TextMessage { Role = TextRole.User, Content = "Write the tests." }],
            EnableThinking = true,
            MaxTokens = 64,
            Tools = [new ToolDefinition { Name = "write_file", Description = "Writes a file.",
                JsonSchema = """{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}}}""" }],
        };
        const string call = "\n<function=write_file>\n<parameter=path>\ntests/test_app.py\n</parameter>\n<parameter=content>\n"
            + "import pytest\n\ndef test_one():\n    assert";
        int[] reply = [.. tok.EncodeOrdinary("Write the test file right now."), ThinkClose, ToolOpen, .. tok.EncodeOrdinary(call)];

        (IOutputParser parser, List<ParsedEvent> events) = Run(request, reply, streamed);
        List<TextChunk> chunks = [];
        ParsedEventTranslator translator = new(chunks.Add, requestId: 7);
        foreach (ParsedEvent e in events) translator.Handle(e);
        TextService.GenOutcome outcome = TextService.WithTruncatedToolCall(
            new TextService.GenOutcome(TextService.FinalText(parser, tok.Decode(reply)), StopReason.Length, 100, reply.Length, translator.Calls),
            translator);

        Assert.Equal("<tool_call>" + call, outcome.Text);
        Assert.Equal(outcome.Text, string.Concat(chunks.Where(c => c.Kind == TextChunkKind.Chunk).Select(c => c.Text)));
        Assert.DoesNotContain(chunks, c => c.Kind is TextChunkKind.ToolCallDelta or TextChunkKind.NativeToolCall);
        Assert.Empty(translator.Calls);
        Assert.Equal(StopReason.Length, outcome.Stop);
        Assert.True(outcome.ToolCallTruncated);
        Assert.True(outcome.Usage.ToolCallTruncated);
        Assert.Equal("write_file", translator.TruncatedToolName);
        Assert.Equal(", tool_call_truncated", TextService.TruncatedNote(outcome.Usage));
    }

    /// <summary>A stop string is searched in the answer only. The cut call's text is the model's partial call, so a stop string inside it (here
    /// <c>assert</c>) neither cuts it nor ends the reply, as for a complete call, and the truncation still reaches the outcome.</summary>
    [Fact]
    public void AStopStringInsideTheCutCall_DoesNotCutIt_AndTheFlagSurvives()
    {
        GgufTokenizer tok = Tokenizer.Value;
        TextRequest request = new() { Messages = [new TextMessage { Role = TextRole.User, Content = "Write the tests." }], EnableThinking = false };
        const string call = "\n<function=write_file>\n<parameter=path>\nt.py\n</parameter>\n<parameter=content>\ndef test_one():\n    assert 1";
        int[] reply = [.. tok.EncodeOrdinary("Writing it."), ToolOpen, .. tok.EncodeOrdinary(call)];

        (IOutputParser parser, List<ParsedEvent> events) = Run(request, reply, streamed: true);
        List<TextChunk> chunks = [];
        ParsedEventTranslator translator = new(chunks.Add, requestId: 3);
        StopSequenceGate gate = new(["assert"], translator.Handle);
        foreach (ParsedEvent e in events) gate.Handle(e);
        gate.Flush();
        TextService.GenOutcome outcome = TextService.WithTruncatedToolCall(new TextService.GenOutcome(gate.Text, StopReason.Length, 10, reply.Length),
            translator, parser.Result.ToolCallTruncated);

        Assert.False(gate.Matched);
        Assert.Equal("Writing it.<tool_call>" + call, gate.Text);
        Assert.Equal(gate.Text, string.Concat(chunks.Where(c => c.Kind == TextChunkKind.Chunk).Select(c => c.Text)));
        Assert.True(translator.ToolCallTruncated);
        Assert.True(outcome.ToolCallTruncated);
        // A stop string in the answer before the call still ends the reply there.
        StopSequenceGate answerGate = new(["Writing"], _ => { });
        foreach (ParsedEvent e in events) answerGate.Handle(e);
        Assert.True(answerGate.Matched);
    }

    [Fact]
    public void TheParsersOwnFlag_MarksTheOutcome_WhenTheTruncationEventNeverReachedTheTranslator()
    {
        ParsedEventTranslator translator = new(_ => { }, requestId: 4);
        TextService.GenOutcome outcome = TextService.WithTruncatedToolCall(new TextService.GenOutcome("x", StopReason.Length, 10, 64), translator,
            parserTruncated: true);

        Assert.True(outcome.ToolCallTruncated);
        Assert.True(outcome.Usage.ToolCallTruncated);
    }

    [Fact]
    public void TheTruncationWarning_NamesTheCall_TheTokens_AndTheFinishReason()
    {
        Assert.Equal("Reply ended inside a tool call ('write_file', 4096 tokens generated, finish_reason length): returned as text, not executed.",
            TextService.TruncatedToolCallWarning("write_file", 4096, StopReason.Length));
        Assert.Equal("Reply ended inside a tool call (no function name yet, 12 tokens generated, finish_reason tool_calls): "
            + "returned as text, not executed.",
            TextService.TruncatedToolCallWarning(null, 12, StopReason.ToolCall));
    }

    [Fact]
    public void AnOutcomeWithoutATruncatedCall_IsUnchanged()
    {
        ParsedEventTranslator translator = new(_ => { }, requestId: 1);
        TextService.GenOutcome outcome = new("4", StopReason.Stop, 10, 2);

        Assert.Equal(outcome, TextService.WithTruncatedToolCall(outcome, translator));
        Assert.Equal("", TextService.TruncatedNote(outcome.Usage));
    }

    private static (IOutputParser Parser, List<ParsedEvent> Events) Run(TextRequest request, int[] reply, bool streamed)
    {
        GgufTokenizer tok = Tokenizer.Value;
        GenerationRequest genRequest = TextService.BuildRequest(request, rawCompletion: false, tok);
        IOutputParser parser = TextService.ParserFor(Template, tok, genRequest, request, rawCompletion: false, streamed, literalIds: null)
            ?? throw new InvalidOperationException("no parser for a Qwen4 reply");
        List<ParsedEvent> events = [];
        foreach (int id in reply) parser.Push(id, events.Add);
        parser.Finish(events.Add);
        return (parser, events);
    }

    /// <summary>The Qwen4 tiktoken rank file the LLM tests commit.</summary>
    private static string FixturePath()
    {
        for (string? dir = AppContext.BaseDirectory; dir is not null; dir = Path.GetDirectoryName(dir))
        {
            string candidate = Path.Combine(dir, "tests", "HartsyInference.LLM.Tests", "Fixtures", "Qwen4", "chat", "tiktoken.model");
            if (File.Exists(candidate)) return candidate;
        }
        throw new FileNotFoundException("tests/HartsyInference.LLM.Tests/Fixtures/Qwen4/chat/tiktoken.model is not in the repository.");
    }
}
