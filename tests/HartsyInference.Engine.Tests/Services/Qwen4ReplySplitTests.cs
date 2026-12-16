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
