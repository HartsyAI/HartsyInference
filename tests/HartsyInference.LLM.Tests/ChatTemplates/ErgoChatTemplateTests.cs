using System.Text.Json;
using HartsyInference.LLM.ChatTemplates;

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
}
