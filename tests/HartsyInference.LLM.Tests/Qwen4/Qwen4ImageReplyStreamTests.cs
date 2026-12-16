using HartsyInference.LLM.ChatTemplates;
using HartsyInference.LLM.Multimodal;
using HartsyInference.LLM.OutputParsing;
using HartsyInference.LLM.Qwen4;
using HartsyInference.LLM.Sampling;
using HartsyInference.ModelAssets.Tokenizers;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>The Qwen4 image reply decodes through the text route's reply parser: reasoning deltas, then content deltas, one per token,
/// and the result is those
/// deltas joined. Logits are scripted so the reply is known, on the reference tokenizer.</summary>
public sealed class Qwen4ImageReplyStreamTests
{
    private const int ThinkClose = 248069, ImEnd = 248046, Vocab = 248100;

    private static readonly Lazy<GgufTokenizer> Tokenizer = new(() => TiktokenFileTokenizer.Load(
        Path.Combine(AppContext.BaseDirectory, "Fixtures", "Qwen4", "chat", "tiktoken.model"), Qwen4ChatEncoder.PreTokenPattern,
            Qwen4ChatEncoder.Specials, bosId: null, eosId: ImEnd));

    private static int[] Reply(string reasoning, string content) =>
        [.. Tokenizer.Value.EncodeOrdinary(reasoning), ThinkClose, .. Tokenizer.Value.EncodeOrdinary(content), ImEnd];

    private static float[] OneHot(int id)
    {
        float[] logits = new float[Vocab];
        logits[id] = 10f;
        return logits;
    }

    private static VisionGeneration Run(int[] reply, bool reasoningOpen, int maxTokens, List<ParsedEvent>? events,
        CancellationToken cancel = default, Action<int>? onStep = null)
    {
        int next = 1;
        IOutputParser parser = new Qwen4ConversationEncoder().CreateParser(Tokenizer.Value,
            reasoningOpen ? OutputParserState.Reasoning : OutputParserState.Content, tools: null);
        return Qwen4VlGenerator.DecodeReply(OneHot(reply[0]), token =>
        {
            onStep?.Invoke(token);
            return OneHot(reply[next++]);
        }, SamplerChain.FromOptions(SamplingOptions.GreedyPreset), new HashSet<int> { ImEnd }, maxTokens, parser,
            events is null ? null : events.Add, promptTokens: 70, cancel);
    }

    [Fact]
    public void AReasonedReplyStreamsReasoningThenContent_ATokenAtATime_AndTheResultIsTheDeltasJoined()
    {
        int[] reply = Reply("Two and two make four.", "The answer is 4.");
        List<ParsedEvent> events = [];
        VisionGeneration streamed = Run(reply, reasoningOpen: true, maxTokens: 64, events);

        ParsedEvent[] reasoning = [.. events.Where(e => e.Kind == ParsedEventKind.ReasoningDelta)];
        ParsedEvent[] content = [.. events.Where(e => e.Kind == ParsedEventKind.ContentDelta)];
        Assert.True(reasoning.Length >= 3 && content.Length >= 3,
            $"{reasoning.Length} reasoning and {content.Length} content deltas: the reply did not stream token by token");
        Assert.True(events.FindLastIndex(e => e.Kind == ParsedEventKind.ReasoningDelta) < events.FindIndex(e =>
            e.Kind == ParsedEventKind.ContentDelta));
        Assert.Equal("Two and two make four.", string.Concat(reasoning.Select(e => e.Text)));
        Assert.Equal("The answer is 4.", string.Concat(content.Select(e => e.Text)));

        VisionGeneration whole = Run(reply, reasoningOpen: true, maxTokens: 64, events: null);
        Assert.Equal(Untimed(whole), Untimed(streamed));
        Assert.Equal(("Two and two make four.", "The answer is 4.", true), (streamed.Reasoning, streamed.Text, streamed.StoppedOnToken));
        Assert.Equal((70, reply.Length - 1), (streamed.PromptTokens, streamed.Tokens));
    }

    [Fact]
    public void AToolCallInAnImageReplyStreamsAsBeginArgsEnd_AndLeavesNoContent()
    {
        const int ToolOpen = 248058, ToolClose = 248059;
        int[] reply =
        [
            .. Tokenizer.Value.EncodeOrdinary("The screenshot shows Rome."), ThinkClose, ToolOpen,
            .. Tokenizer.Value.EncodeOrdinary("\n<function=get_weather>\n<parameter=city>\nRome\n</parameter>\n</function>\n"), ToolClose, ImEnd,
        ];
        List<ParsedEvent> events = [];
        VisionGeneration result = Run(reply, reasoningOpen: true, maxTokens: 128, events);

        Assert.Equal("The screenshot shows Rome.", result.Reasoning);
        Assert.Equal("", result.Text);
        ParsedEvent begin = Assert.Single(events, e => e.Kind == ParsedEventKind.ToolCallBegin);
        Assert.Equal("get_weather", begin.Text);
        Assert.Contains(events, e => e.Kind == ParsedEventKind.ToolCallArgsDelta);
        Assert.Single(events, e => e.Kind == ParsedEventKind.ToolCallEnd);
    }

    [Fact]
    public void AnImagePromptRendersTheToolsBlockAndTheCallsInHistory()
    {
        Qwen4ChatEncoder.VisionLayout layout = new(248053, 248056, 248054);
        const string Tool = """{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}""";
        EncodeOptions options = ChatTemplateEncoderAdapter.Options(addGenerationPrompt: true, enableThinking: true, tools: [new ToolSpec(Tool)])
            with { Images = [new ImageGrid(2, 2)] };
        ChatMessage[] messages =
        [
            new ChatMessage("user", "") { Blocks = [new ImageBlock(0), new TextBlock("Weather where this is taken?")] },
            new ChatMessage("assistant", "") { ToolCalls = [new ChatToolCall("call_1", "get_weather", "{\"city\":\"Rome\"}")] },
            new ChatMessage("tool", "sunny") { ToolCallId = "call_1" },
        ];
        EncodedConversation prompt = new Qwen4ConversationEncoder(layout).Encode(Tokenizer.Value, messages, options);

        Assert.Single(prompt.ImageSpans);
        string text = Tokenizer.Value.Decode(prompt.Ids.Where(id => id != 248056).ToArray());
        Assert.Contains("get_weather", text, StringComparison.Ordinal);
        Assert.Contains("<function=get_weather>", text, StringComparison.Ordinal);
        Assert.Contains("sunny", text, StringComparison.Ordinal);
    }

    /// <summary>The result without its wall times, which differ between two runs of the same reply.</summary>
    private static VisionGeneration Untimed(VisionGeneration result) => result with { PrefillMilliseconds = 0, DecodeMilliseconds = 0 };

    /// <summary>The prefill runs from the timestamp the generator passes (before its prefill) to the first sampled token, and the decode covers the
    /// steps after it. Each scripted step sleeps, so the decode cannot read near zero.</summary>
    [Fact]
    public void TheReplyTimesItsPrefillFromTheGivenStartAndItsDecodeOverTheSteps()
    {
        int[] reply = [.. Tokenizer.Value.EncodeOrdinary("A blue bus."), ImEnd];
        IOutputParser parser = new Qwen4ConversationEncoder().CreateParser(Tokenizer.Value, OutputParserState.Content, tools: null);
        long started = System.Diagnostics.Stopwatch.GetTimestamp();
        Thread.Sleep(30);   // stands in for the prefill, which runs before the decode loop
        int next = 1, steps = 0;
        double firstStepAt = 0;
        VisionGeneration result = Qwen4VlGenerator.DecodeReply(OneHot(reply[0]), _ =>
        {
            if (steps++ == 0) firstStepAt = System.Diagnostics.Stopwatch.GetElapsedTime(started).TotalMilliseconds;
            Thread.Sleep(5);
            return OneHot(reply[next++]);
        }, SamplerChain.FromOptions(SamplingOptions.GreedyPreset), new HashSet<int> { ImEnd }, 64, parser, null, 70,
            CancellationToken.None, started: started);

        Assert.Equal(reply.Length - 1, steps);
        Assert.True(result.PrefillMilliseconds >= 25, $"prefill {result.PrefillMilliseconds:F1} ms, but 30 ms passed before the first token");
        Assert.True(result.DecodeMilliseconds >= steps * 4, $"decode {result.DecodeMilliseconds:F1} ms over {steps} steps of at least 5 ms");
        Assert.True(result.PrefillMilliseconds <= firstStepAt,
            $"prefill {result.PrefillMilliseconds:F1} ms ran past the first decode step at {firstStepAt:F1} ms");
    }

    [Fact]
    public void AHaltEndsTheReplyAtThatTokenWithoutFeedingAnotherStep()
    {
        int[] reply = Reply("Two and two make four.", "The answer is 4.");
        IOutputParser parser = new Qwen4ConversationEncoder().CreateParser(Tokenizer.Value, OutputParserState.Reasoning, tools: null);
        int next = 1, steps = 0, tokensSeen = 0;
        VisionGeneration result = Qwen4VlGenerator.DecodeReply(OneHot(reply[0]), _ =>
        {
            steps++;
            return OneHot(reply[next++]);
        }, SamplerChain.FromOptions(SamplingOptions.GreedyPreset), new HashSet<int> { ImEnd }, 64, parser,
            e => { if (e.Kind == ParsedEventKind.ReasoningDelta) tokensSeen++; },
            70, CancellationToken.None, halted: () => tokensSeen >= 3);

        Assert.Equal(3, result.Tokens);
        Assert.Equal(2, steps);
        Assert.True(result.StoppedOnToken);
    }

    [Fact]
    public void AReplyWithoutThinkingIsContentOnly()
    {
        List<ParsedEvent> events = [];
        VisionGeneration result = Run([.. Tokenizer.Value.EncodeOrdinary("A blue bus."), ImEnd], reasoningOpen: false, maxTokens: 64, events);

        Assert.DoesNotContain(events, e => e.Kind == ParsedEventKind.ReasoningDelta);
        Assert.Equal(("", "A blue bus."), (result.Reasoning, result.Text));
    }

    [Fact]
    public void ATokenLimitInsideTheReasoningLeavesItAllReasoning()
    {
        int[] reply = Reply("Let me describe the bus carefully", "never reached");
        VisionGeneration result = Run(reply, reasoningOpen: true, maxTokens: 4, events: null);

        Assert.False(result.StoppedOnToken);
        Assert.Equal(4, result.Tokens);
        Assert.Equal("", result.Text);
        Assert.NotEmpty(result.Reasoning!);
    }

    [Fact]
    public void CancellingMidReplyStopsDecodingAfterTheDeltaThatCancelled()
    {
        int[] reply = Reply("Two and two make four.", "The answer is 4.");
        using CancellationTokenSource cancel = new();
        List<ParsedEvent> events = [];
        int steps = 0;
        IOutputParser parser = new Qwen4ConversationEncoder().CreateParser(Tokenizer.Value, OutputParserState.Reasoning, tools: null);
        int next = 1;

        Assert.Throws<OperationCanceledException>(() => Qwen4VlGenerator.DecodeReply(OneHot(reply[0]), _ =>
        {
            steps++;
            return OneHot(reply[next++]);
        }, SamplerChain.FromOptions(SamplingOptions.GreedyPreset), new HashSet<int> { ImEnd }, 64, parser, e =>
        {
            events.Add(e);
            if (events.Count == 2) cancel.Cancel();
        }, 70, cancel.Token));

        Assert.Equal(2, events.Count);
        Assert.True(steps <= 3, $"decoding ran {steps} steps after it was cancelled");
    }
}
