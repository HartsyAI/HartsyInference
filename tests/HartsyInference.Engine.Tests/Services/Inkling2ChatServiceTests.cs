using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.LLM.ChatTemplates;
using HartsyInference.LLM.Generation;
using HartsyInference.LLM.OutputParsing;
using HartsyInference.ModelAssets.Gguf;
using HartsyInference.ModelAssets.Tokenizers;
using Xunit;

namespace HartsyInference.Engine.Tests.Services;

/// <summary>Model selection and the request-to-parser contract, without loading the decoder.</summary>
public sealed class Inkling2ChatServiceTests
{
    [Theory]
    [InlineData(null, null, true)]
    [InlineData(0.0, null, false)]
    [InlineData(0.35, null, true)]
    [InlineData(0.99, false, false)]
    public void SamplingHonorsNativeEffortAndThinkingSwitch(double? level, bool? thinking, bool expected)
    {
        const string architecture = "inkling2_loop";
        TextRequest request = TextSamplingDefaults.WithDefaultThinking(new TextRequest
        {
            Messages = [new TextMessage { Role = TextRole.User, Content = "Hello" }],
            InklingReasoningEffort = level,
            EnableThinking = thinking,
        }, architecture);
        Assert.Equal(expected, TextSamplingDefaults.IsThinking(request, architecture));
        TextSamplingDefaults.Resolved sampling = TextSamplingDefaults.Resolve(request, architecture);
        Assert.Equal(1.0, sampling.Temperature);
        Assert.Equal(1.0, sampling.TopP);
        Assert.Equal(50, sampling.TopK);
        Assert.Equal(0.0, sampling.MinP);
    }

    [Theory]
    [InlineData("inkling2_loop", true)]
    [InlineData("qwen3", false)]
    public void OnlyInklingAcceptsNativeEfforts(string architecture, bool supported)
    {
        string path = Path.Combine(Path.GetTempPath(), $"inkling-{Guid.NewGuid():N}.gguf");
        try
        {
            using (GgufWriter writer = new(path))
            {
                writer.SetMetadata("general.architecture", architecture);
                writer.Flush();
            }
            if (supported) TextService.RequireInklingEffortSupport(path);
            else Assert.Throws<ArgumentException>(() => TextService.RequireInklingEffortSupport(path));
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Theory]
    [InlineData(false, null)]
    [InlineData(true, true)]
    [InlineData(false, false)]
    [InlineData(true, false)]
    public void ParsedChatAndRawCompletionsStayDistinct(bool streamed, bool? thinking)
    {
        string[] tokens =
        [
            "A", "B", "<|message_model|>", "<|content_text|>", "<|content_thinking|>", "<|end_message|>",
            "<|content_invoke_tool_json|>", "<|content_model_end_sampling|>",
        ];
        ILlmTokenizer tokenizer = new GgufTokenizer(tokens, ["A B"], null, null, 7);
        IChatTemplate template = new Inkling2ChatTemplate("{% if tools %}A{% endif %}{{ messages[0].content }}");
        TextRequest request = new()
        {
            Messages = [new TextMessage { Role = TextRole.User, Content = "A" }],
            Tools = [new ToolDefinition { Name = "lookup" }],
            EnableThinking = thinking,
            InklingReasoningEffort = 0.123,
            SpeculativeDecode = true,
        };
        Assert.False(TextService.ShouldInjectToolPrompt(request, false, template));
        GenerationRequest generation = TextService.BuildRequest(request, false, tokenizer);
        Assert.True(generation.SpeculativeDecode);
        Assert.Equal(0.123, generation.InklingReasoningEffort);
        IOutputParser parser = Assert.IsType<Inkling2OutputParser>(TextService.ParserFor(template, tokenizer, generation, request, false, streamed, null));
        List<ParsedEvent> events = [];
        foreach (int id in new[] { 2, 4, 0, 5, 2, 3, 1, 5, 7 }) parser.Push(id, events.Add);
        parser.Finish(events.Add);
        Assert.Equal(thinking == false ? "" : "A", parser.Result.Reasoning);
        Assert.Equal(thinking != false, events.Any(e => e.Kind == ParsedEventKind.ReasoningDelta));
        Assert.Equal("B", TextService.FinalText(parser, "AB"));
        GenerationRequest raw = TextService.BuildRequest(request, true, tokenizer);
        Assert.IsNotType<Inkling2OutputParser>(TextService.ParserFor(template, tokenizer, raw, request, true, streamed, null));
    }
}
