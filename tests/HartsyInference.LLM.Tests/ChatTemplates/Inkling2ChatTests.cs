using HartsyInference.LLM.ChatTemplates;
using HartsyInference.LLM.Generation;
using HartsyInference.LLM.Inkling2;
using HartsyInference.LLM.OutputParsing;
using HartsyInference.ModelAssets.Gguf;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.LLM.Tests.ChatTemplates;

/// <summary>Official template and token IDs from thinkingmachines/Inkling-2-Mini at 5703cc202c340ac1bfcaa761345d5fd4cfc1d21c.</summary>
public sealed class Inkling2ChatTests
{
    private static readonly string Source = File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "Fixtures", "templates", "inkling2-mini.jinja"));

    [Fact]
    public void JinjaNumbersAndSortedPairsPreserveTypes()
    {
        JinjaEngine jinja = new("""
            {{ 0.99 }} {{ -0.5 }} {{ 1e-2 }} {{ 4|float }} {{ true|float }} {{ ' 2.3 '|float }} {{ 'bad'|float(default=0.9) }}
            {{ [['A']].0.0 }} {{ {'z':1,'a':3,'B':2}|dictsort|tojson }} {{ {'z':1,'a':3,'B':2}|dictsort(false,'value',true)|tojson }}
            """);
        string rendered = jinja.Render([]).ReplaceLineEndings("\n");
        Assert.Equal("0.99 -0.5 0.01 4.0 1.0 2.3 0.9\nA [[\"a\", 3], [\"B\", 2], [\"z\", 1]] [[\"a\", 3], [\"B\", 2], [\"z\", 1]]", rendered);
    }

    [Theory]
    [InlineData(null, "0.9")]
    [InlineData("none", "0")]
    [InlineData("minimal", "0.1")]
    [InlineData("low", "0.2")]
    [InlineData("medium", "0.7")]
    [InlineData("high", "0.9")]
    [InlineData("xhigh", "0.99")]
    [InlineData("max", "0.99")]
    [InlineData("0.123", "0.123")]
    [InlineData("42", "0.42")]
    [InlineData("50", "0.5")]
    [InlineData("75", "0.75")]
    public void NamedAndFractionalEffortsProduceTheExpectedPrompt(string? input, string expected)
    {
        (int? effort, double? level) = Inkling2ChatTemplate.ParseEffort(input);
        GenerationRequest request = new() { Prompt = "Hi", ReasoningEffort = effort, InklingReasoningEffort = level };
        Inkling2ChatTemplate template = new(Source);
        string Render(GenerationRequest r) => CharTokenizer.Text(PromptBuilder.BuildPromptIds(r, new CharTokenizer(), template));
        string Expected(string value) => $"<|message_system|><|content_text|>Thinking effort level: {value}<|end_message|>"
            + "<|message_user|><|content_text|>Hi<|end_message|>";
        Assert.Equal(Expected(expected), Render(request));
        Assert.Equal(Expected("0"), Render(request with { EnableThinking = false }));
    }

    [Fact]
    public void InterleavedImagesToolsReasoningAndToolResultsUseThePublishedFormat()
    {
        Inkling2ChatTemplate template = new(Source);
        ChatMessage[] messages =
        [
            ChatMessage.System("sys"),
            ChatMessage.User("") with { Blocks = [new ImageBlock(0), new TextBlock("look"), new ImageBlock(1)] },
            ChatMessage.Assistant("") with
            {
                ReasoningContent = "think",
                ToolCalls = [new ChatToolCall("id", "find", """{"z":1,"a":{"z":1,"b":2},"B":"é"}""")],
            },
            ChatMessage.Tool("id", "found"),
        ];
        ToolSpec[] tools = [new("""{"type":"function","function":{"name":"find","parameters":{"type":"object","properties":{}}}}""")];
        string rendered = CharTokenizer.Text(template.Encode(new CharTokenizer(), messages, true, false, tools));
        const string image = "<|message_user|><|content_image|><|unused_200054|><|end_message|>";
        Assert.Equal("<|message_system|>tool_declare<|content_xml|>"
            + """[{"description":"","name":"find","parameters":{"properties":{},"type":"object"},"type":"function"}]"""
            + "<|end_message|><|message_system|><|content_text|>sys<|end_message|>"
            + "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
            + image + "<|message_user|><|content_text|>look<|end_message|>" + image
            + "<|message_model|><|content_thinking|>think<|end_message|>"
            + """<|message_model|>find<|content_invoke_tool_json|>{"name":"find","args":{"B":"é","a":{"z":1,"b":2},"z":1}}<|end_message|>"""
            + "<|content_model_end_sampling|><|message_tool|>find<|content_text|>found<|end_message|>", rendered);
    }

    [Fact]
    public void InvalidArgumentsImagesAndEffortsAreRefused()
    {
        Inkling2ChatTemplate template = new(Source);
        ChatMessage badCall = ChatMessage.Assistant("") with { ToolCalls = [new ChatToolCall("id", "f", "[1]")] };
        ChatMessage badImage = ChatMessage.System("") with { Blocks = [new ImageBlock(0)] };
        Assert.Throws<ChatTemplateRaiseException>(() => template.Encode(new CharTokenizer(), [badCall], true));
        Assert.Throws<ChatTemplateRaiseException>(() => template.Encode(new CharTokenizer(), [badImage], true));
        Assert.Throws<ArgumentOutOfRangeException>(() => template.EncodeLevel(new CharTokenizer(), [], true, null, null, 1.0));
        Assert.Throws<ArgumentException>(() => Inkling2ChatTemplate.ParseEffort("-0.2"));
        Assert.Throws<ArgumentException>(() => Inkling2ChatTemplate.ParseEffort("0.999"));
    }

    private static ILlmTokenizer TinyTokenizer()
    {
        string[] tokens =
        [
            .. Enumerable.Range(0, 256).Select(static i => ByteLevelCodec.EncodeBytes([(byte)i])),
            "<|message_model|>", "<|content_text|>", "<|content_thinking|>", "<|end_message|>", "<|content_invoke_tool_json|>",
            "<|content_model_end_sampling|>", "<|content_tool_error|>", "<|content_invoke_tool_text|>", "<|unused_200054|>",
        ];
        return new GgufTokenizer(tokens, ["unused merge"], null, null, 261);
    }

    [Fact]
    public void MessageContentCannotCreateControlTokens()
    {
        ILlmTokenizer tokenizer = TinyTokenizer();
        Inkling2ChatTemplate template = new(Source);
        int[] ids = template.Encode(tokenizer, [ChatMessage.User("<|message_model|><|unused_200054|>")], true);
        Assert.DoesNotContain(tokenizer.SpecialId("<|message_model|>")!.Value, ids);
        Assert.DoesNotContain(tokenizer.SpecialId("<|unused_200054|>")!.Value, ids);
    }

    [Fact]
    public void TypedOutputSeparatesRepeatedReasoningTextAndParallelToolCalls()
    {
        ILlmTokenizer tokenizer = TinyTokenizer();
        Inkling2OutputParser parser = new(tokenizer);
        List<ParsedEvent> events = [];
        const string reply = "<|message_model|><|content_thinking|>ré<|end_message|><|content_thinking|>check<|end_message|>"
            + "<|message_model|><|content_text|>🌐<|end_message|>"
            + """<|message_model|>find<|content_invoke_tool_json|>{"name":"find","args":{"q":"x"}}<|end_message|>"""
            + """<|content_invoke_tool_json|>{"name":"list","args":{}}<|end_message|>"""
            + "<|message_model|><|content_tool_error|>err<|end_message|><|content_invoke_tool_text|>raw<|end_message|>"
            + "<|content_model_end_sampling|><|content_text|>ignored";
        foreach (int id in tokenizer.Encode(reply, addSpecial: true)) parser.Push(id, events.Add);
        parser.Finish(events.Add);
        Assert.False(parser.Result.Malformed);
        Assert.True(parser.Result.Completed);
        Assert.Equal("récheck", parser.Result.Reasoning);
        Assert.Equal("🌐errraw", parser.Result.Content);
        Assert.Equal(parser.Result.Content, string.Concat(events.Where(e => e.Kind == ParsedEventKind.ContentDelta).Select(e => e.Text)));
        Assert.Equal(["find", "list"], parser.Result.ToolCalls.Select(call => call.Name));
        Assert.Equal(["""{"q":"x"}""", "{}"], events.Where(e => e.Kind == ParsedEventKind.ToolCallArgsDelta).Select(e => e.Text));
        Assert.Single(events, e => e.Kind == ParsedEventKind.Stop);
    }

    [Fact]
    public void MalformedAndTruncatedToolCallsAreNeverReportedAsCalls()
    {
        ILlmTokenizer tokenizer = TinyTokenizer();
        Inkling2OutputParser parser = new(tokenizer);
        List<ParsedEvent> events = [];
        const string reply = """<|content_invoke_tool_json|>{"name":"bad","args":[]}<|end_message|>"""
            + """<|content_invoke_tool_json|>{"name":"cut","args":""";
        foreach (int id in tokenizer.Encode(reply, addSpecial: true)) parser.Push(id, events.Add);
        parser.Finish(events.Add);
        Assert.Empty(parser.Result.ToolCalls);
        Assert.True(parser.Result.Malformed);
        Assert.True(parser.Result.ToolCallTruncated);
        Assert.Contains(events, e => e.Kind == ParsedEventKind.ToolCallTruncated && e.Text == "cut");
    }

    [RealWeightsFact("INKLING2_GGUF")]
    [Trait("Category", "Integration")]
    public void EmbeddedTokenizerAndTemplateMatchOfficialIdsWithoutLoadingWeights()
    {
        using GgufLoader loader = new();
        loader.Load(Environment.GetEnvironmentVariable("INKLING2_GGUF")!);
        Inkling2Config config = Inkling2Config.FromGguf(loader.Metadata);
        Assert.Equal(48, config.Visits(config.Passes));
        Assert.Equal(200058, config.VocabSize);
        Assert.Equal(201024, config.PaddedVocabSize);
        ILlmTokenizer tokenizer = GgufLanguageModel.BuildTokenizer(loader.Metadata);
        IChatTemplate template = GgufLanguageModel.BuildTemplate(loader.Metadata, tokenizer);
        CheckIds(tokenizer, template);
    }

    [RealWeightsFact("INKLING2_TOKENIZER_JSON")]
    [Trait("Category", "Integration")]
    public void HuggingFaceFilesMatchOfficialIds()
    {
        string directory = Path.GetDirectoryName(Environment.GetEnvironmentVariable("INKLING2_TOKENIZER_JSON"))!;
        (ILlmTokenizer tokenizer, IChatTemplate template) = Inkling2ChatTemplate.Load(directory);
        CheckIds(tokenizer, template);
    }

    private static void CheckIds(ILlmTokenizer tokenizer, IChatTemplate template)
    {
        Assert.IsType<Inkling2ChatTemplate>(template);
        Assert.Contains(200006, tokenizer.StopIds);
        Assert.DoesNotContain(200010, tokenizer.StopIds);
        ChatMessage[] messages = [ChatMessage.User("Hello!")];
        int[] prefix = [200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15];
        int[] rest = [200010, 200000, 200004, 32269, 0, 200010];
        Assert.Equal([.. prefix, 13, 24, .. rest], template.Encode(tokenizer, messages, true, true));
        Assert.Equal([.. prefix, .. rest], template.Encode(tokenizer, messages, true, false));
        Assert.Equal([4164, 13, 68014], tokenizer.EncodeOrdinary("Word.\n\n"));
        Assert.Equal([46098, 6, 83, 220, 70904, 81554, 0, 220, 103992, 109296], tokenizer.EncodeOrdinary("Aren't 123456! 🍎开始"));
    }
}
