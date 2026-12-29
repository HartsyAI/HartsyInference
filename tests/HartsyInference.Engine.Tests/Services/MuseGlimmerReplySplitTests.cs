using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.LLM.ChatTemplates;
using HartsyInference.LLM.Generation;
using HartsyInference.LLM.OutputParsing;
using HartsyInference.ModelAssets.Gguf;
using HartsyInference.ModelAssets.Tokenizers;
using Xunit;

namespace HartsyInference.Engine.Tests.Services;

/// <summary>Muse Glimmer's GGUF template, prompt ids and parser must agree on who the reply is addressed to.</summary>
public sealed class MuseGlimmerReplySplitTests
{
    private const string Source = """
        {%- if tools -%}T{%- endif -%}
        {%- for message in messages -%}
            {%- if message.role == 'assistant' -%}
                {%- if message.get('reasoning_content') -%}
                    {{- '<|start|>assistant to=self<|message|>' ~ message.reasoning_content ~ '<|eom|>' -}}
                {%- endif -%}
                {{- '<|start|>assistant to=user<|message|>' ~ message.content ~ '<|eot|>' -}}
            {%- else -%}
                {{- message.content ~ '<|eot|>' -}}
            {%- endif -%}
        {%- endfor -%}
        {%- if add_generation_prompt -%}{{- '<|start|>assistant' -}}{%- endif -%}
        """;

    private static readonly TextRequest Direct = new()
    {
        SystemPrompt = "S",
        Messages = [new TextMessage { Role = TextRole.User, Content = "X" }],
        EnableThinking = false,
    };

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void NoThinkingContinuesInContentAndPreservesTheNextTurnPrefix(bool streamed)
    {
        (IChatTemplate template, ILlmTokenizer tokenizer) = Load();
        GenerationRequest generation = TextService.BuildRequest(Direct, false, tokenizer);
        int[] prompt = PromptBuilder.BuildPromptIds(generation, tokenizer, template);
        Assert.Equal(SpecialLiteralEscaper.EncodeRendered("<|bos|>S<|eot|>X<|eot|><|start|>assistant to=user<|message|>", tokenizer), prompt);
        Assert.Equal(prompt, PromptBuilder.BuildPromptIds(generation with { Messages = null, Prompt = "X" }, tokenizer, template));
        Assert.Equal(new[] { 1, 2 }, PromptBuilder.BuildPromptIds(generation with { RawTokenIds = [1, 2] }, tokenizer, template));

        // A single "a" would be held as a possible partial assistant header in the ordinary parser state.
        ParsedAssistant reply = Parse(template, tokenizer, Direct, generation, "a", streamed);
        Assert.Equal("a", reply.Content);
        Assert.Empty(reply.Reasoning);
        GenerationRequest next = generation with { Messages = [ChatMessage.User("X"), ChatMessage.Assistant("a"), ChatMessage.User("Y")] };
        int[] continued = PromptBuilder.BuildPromptIds(next, tokenizer, template);
        int[] prefix = [.. prompt, .. tokenizer.EncodeOrdinary("a"), .. SpecialLiteralEscaper.EncodeRendered("<|eot|>", tokenizer)];
        Assert.True(continued.AsSpan().StartsWith(prefix));
    }

    [Theory]
    [InlineData("muse-glimmer", null, null)]
    [InlineData("muse-glimmer", true, null)]
    [InlineData("muse-glimmer", null, 42)]
    [InlineData("muse-spark", false, null)]
    public void NormalRecipientSelectionKeepsReasoningSeparate(string architecture, bool? thinking, int? effort)
    {
        (IChatTemplate template, ILlmTokenizer tokenizer) = Load(architecture);
        TextRequest request = Direct with { EnableThinking = thinking, ReasoningEffort = effort };
        GenerationRequest generation = TextService.BuildRequest(request, false, tokenizer);
        int[] prompt = PromptBuilder.BuildPromptIds(generation, tokenizer, template);
        Assert.Equal(SpecialLiteralEscaper.EncodeRendered("<|bos|>S<|eot|>X<|eot|><|start|>assistant", tokenizer), prompt);
        ParsedAssistant reply = Parse(template, tokenizer, request, generation,
            " to=self<|message|>X<|eom|><|start|>assistant to=user<|message|>Y", streamed: false);
        Assert.Equal("X", reply.Reasoning);
        Assert.Equal("Y", reply.Content);
    }

    [Fact]
    public void NoThinkingWithToolsStillAllowsAToolRecipient()
    {
        (IChatTemplate template, ILlmTokenizer tokenizer) = Load();
        TextRequest request = Direct with { Tools = [new ToolDefinition { Name = "lookup" }], ReasoningEffort = 42 };
        Assert.False(TextService.ShouldInjectToolPrompt(request, false, template));
        GenerationRequest generation = TextService.BuildRequest(request, false, tokenizer);
        int[] prompt = PromptBuilder.BuildPromptIds(generation, tokenizer, template);
        Assert.Equal(SpecialLiteralEscaper.EncodeRendered("<|bos|>TS<|eot|>X<|eot|><|start|>assistant", tokenizer), prompt);
        ParsedAssistant reply = Parse(template, tokenizer, request, generation,
            """ to=lookup<|message|><atem:invoke name="lookup"></atem:invoke>""", streamed: true);
        Assert.Equal("lookup", Assert.Single(reply.ToolCalls).Name);
        Assert.Empty(reply.Content);
    }

    [Fact]
    public void DirectAnswerRejectsAnUnexpectedAssistantRecipient()
    {
        (IChatTemplate template, ILlmTokenizer tokenizer) = Load(source: Source.Replace("to=user", "to=self", StringComparison.Ordinal));
        GenerationRequest generation = TextService.BuildRequest(Direct, false, tokenizer);
        Assert.Throws<InvalidOperationException>(() => PromptBuilder.BuildPromptIds(generation, tokenizer, template));
    }

    private static ParsedAssistant Parse(IChatTemplate template, ILlmTokenizer tokenizer, TextRequest request,
        GenerationRequest generation, string completion, bool streamed)
    {
        IOutputParser parser = Assert.IsType<MuseSparkOutputParser>(TextService.ParserFor(template, tokenizer, generation,
            request, rawCompletion: false, streamed, literalIds: null));
        List<ParsedEvent> events = [];
        int[] ids = SpecialLiteralEscaper.EncodeRendered(completion, tokenizer);
        foreach (int id in ids) parser.Push(id, events.Add);
        parser.Finish(events.Add);
        Assert.False(parser.Result.Malformed);
        Assert.Equal(parser.Result.Content, TextService.FinalText(parser, tokenizer.Decode(ids)));
        if (streamed)
            Assert.Equal(parser.Result.Content, string.Concat(events.Where(e => e.Kind == ParsedEventKind.ContentDelta).Select(e => e.Text)));
        return parser.Result;
    }

    private static (IChatTemplate, ILlmTokenizer) Load(string architecture = "muse-glimmer", string source = Source)
    {
        string path = Path.Combine(Path.GetTempPath(), $"muse-{Guid.NewGuid():N}.gguf");
        string[] controls = ["<|bos|>", "<|start|>", "<|message|>", "<|eom|>", "<|eot|>", "<|end_of_text|>"];
        string[] text = [.. Enumerable.Range(33, 94).Select(static c => ((char)c).ToString()), "Ġ", "XX"];
        try
        {
            using (GgufWriter writer = new(path))
            {
                writer.SetMetadata("general.architecture", architecture);
                writer.SetMetadata("tokenizer.chat_template", source);
                writer.SetMetadata("tokenizer.ggml.pre", "inkling2");
                writer.SetMetadata("tokenizer.ggml.tokens", controls.Concat(text).ToArray());
                writer.SetMetadata("tokenizer.ggml.merges", new[] { "X X" });
                writer.SetMetadata("tokenizer.ggml.token_type", Enumerable.Repeat(3, controls.Length).Concat(Enumerable.Repeat(1, text.Length)).ToArray());
                writer.SetMetadata("tokenizer.ggml.bos_token_id", 0u);
                writer.SetMetadata("tokenizer.ggml.add_bos_token", true);
                writer.SetMetadata("tokenizer.ggml.eot_token_id", 4u);
                writer.SetMetadata("tokenizer.ggml.eos_token_id", 5u);
                writer.Flush();
            }
            using GgufLoader file = new();
            file.Load(path);
            ILlmTokenizer tokenizer = GgufLanguageModel.BuildTokenizer(file.Metadata);
            Assert.DoesNotContain(3, tokenizer.StopIds);
            Assert.Contains(4, tokenizer.StopIds);
            return (GgufLanguageModel.BuildTemplate(file.Metadata, tokenizer), tokenizer);
        }
        finally
        {
            File.Delete(path);
        }
    }
}
