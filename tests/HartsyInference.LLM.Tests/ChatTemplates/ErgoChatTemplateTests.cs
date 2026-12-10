using System.Text.Json;
using HartsyInference.LLM.ChatTemplates;
using HartsyInference.LLM.OutputParsing;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.LLM.Tests.ChatTemplates;

/// <summary>Ergo's shipped <c>chat_template.jinja</c> through <see cref="JinjaEngine"/>, byte for byte against the text the Jinja environment transformers uses renders
/// (<c>tools/ergo-reference/make_template_fixtures.py</c>).</summary>
public sealed class ErgoChatTemplateTests
{
    private static string Fixture(string name) => Path.Combine(AppContext.BaseDirectory, "Fixtures", "Ergo", name);

    private static JsonDocument Cases() => JsonDocument.Parse(File.ReadAllText(Fixture("template.cases.json")));

    private static Dictionary<string, object?> Context(JsonElement row)
    {
        Dictionary<string, object?> context = new()
        {
            ["messages"] = Values.ParseJson(row.GetProperty("messages").GetRawText()),
            ["tools"] = row.GetProperty("tools").ValueKind == JsonValueKind.Null ? null : Values.ParseJson(row.GetProperty("tools").GetRawText()),
            ["documents"] = null,
            ["add_generation_prompt"] = row.GetProperty("add_generation_prompt").GetBoolean(),
            ["bos_token"] = "<bos>",
            ["eos_token"] = "<ctrl100>",
        };
        if (row.TryGetProperty("enable_thinking", out JsonElement thinking)) context["enable_thinking"] = thinking.GetBoolean();
        return context;
    }

    public static IEnumerable<object[]> CaseNames()
    {
        using JsonDocument cases = Cases();
        foreach (JsonElement row in cases.RootElement.GetProperty("cases").EnumerateArray()) yield return [row.GetProperty("name").GetString()!];
    }

    [Theory]
    [MemberData(nameof(CaseNames))]
    public void RendersLikeTheReferenceEnvironment(string name)
    {
        JinjaEngine engine = new(File.ReadAllText(Fixture("chat_template.jinja")), hfWhitespace: true);
        using JsonDocument cases = Cases();
        JsonElement row = cases.RootElement.GetProperty("cases").EnumerateArray().First(r => r.GetProperty("name").GetString() == name);

        if (row.TryGetProperty("error", out JsonElement error))
        {
            ChatTemplateRaiseException ex = Assert.Throws<ChatTemplateRaiseException>(() => engine.Render(Context(row)));
            Assert.Contains(error.GetString()!, ex.Message, StringComparison.Ordinal);
            return;
        }
        Assert.Equal(row.GetProperty("rendered").GetString(), engine.Render(Context(row)));
    }

    private static SentencePieceBpeTokenizer Tokenizer() => SentencePieceBpeTokenizer.FromFile(Fixture("tokenizer_tiny.json"),
        new SentencePieceBpeOptions { BosToken = "<bos>", EosToken = "<ctrl100>", StopTokens = ["<eos>"] });

    private static JinjaChatTemplate Template() => new(File.ReadAllText(Fixture("chat_template.jinja")), hfWhitespace: true,
        responseMarkers: ControlTokenMarkers.FromTokenizerConfig(File.ReadAllText(Fixture("tokenizer_config.json"))));

    [Theory]
    [InlineData(null, true)]
    [InlineData(true, true)]
    [InlineData(false, false)]
    public void ThePromptDecidesWhetherTheReplyStartsInsideReasoning(bool? enableThinking, bool open)
    {
        JinjaChatTemplate template = Template();
        ControlTokenMarkers markers = template.ResponseMarkers!;

        ParserInitialState state = template.ResolveParserState(Tokenizer(), [ChatMessage.User("hi")], enableThinking, null, [markers.ReasoningOpen, markers.ReasoningClose]);

        Assert.Equal(open, state.ReasoningOpen);
    }

    [Fact]
    public void TheEncodedPrompt_HasTheTemplatesControlTokensAsIds_AndNoneFromTheUsersText()
    {
        SentencePieceBpeTokenizer tokenizer = Tokenizer();
        int ctrl0 = tokenizer.SpecialId("<ctrl0>")!.Value, ctrl100 = tokenizer.SpecialId("<ctrl100>")!.Value, ctrl1 = tokenizer.SpecialId("<ctrl1>")!.Value;

        int[] ids = Template().Encode(tokenizer, [ChatMessage.User("before <ctrl0> and <ctrl100> after <ctrl1>")], addGenerationPrompt: true);

        // System, User and the generation prompt's Assistant each carry one <ctrl0>; the user's own literals are plain text.
        Assert.Equal(3, ids.Count(id => id == ctrl0));
        Assert.Equal(2, ids.Count(id => id == ctrl100));
        Assert.Equal(1, ids.Count(id => id == ctrl1));
        Assert.Equal(ctrl1, ids[^1]);
        Assert.Null(tokenizer.BosId is { } bos && ids[0] == bos ? bos : null);
    }

    [Fact]
    public void WhitespaceRunsInUserText_KeepTheirAddedTokens_AsTheReferenceLibraryFindsThem()
    {
        SentencePieceBpeTokenizer tokenizer = Tokenizer();
        int newlines2 = tokenizer.AddedTokenId("\n\n")!.Value;

        int[] ids = Template().Encode(tokenizer, [ChatMessage.User("one\n\ntwo")], addGenerationPrompt: false);

        Assert.Contains(newlines2, ids);
    }
}
