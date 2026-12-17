using System.Text.Json;
using HartsyInference.LLM.Decision;
using HartsyInference.LLM.Decision.Nemotron;
using Xunit;

namespace HartsyInference.LLM.Tests.Decision;

public sealed class SystemOneRequestTests
{
    private static readonly NemotronDecisionConfig Config = NemotronDecisionConfig.FromJson(
        File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "Fixtures", "Nemotron", "config.json")),
        File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "Fixtures", "Nemotron", "decision.json")));

    private static SystemOneQuestion[] Parse(string json, out JsonElement state)
    {
        using JsonDocument doc = JsonDocument.Parse(json);
        return SystemOneRequest.Parse(doc.RootElement.Clone(), Config.SystemOneLimits, out state);
    }

    private static string Message(string json) => Assert.Throws<ArgumentException>(() => Parse(json, out _)).Message;

    [Fact]
    public void AllThreeTypes_ParseInRequestOrder()
    {
        SystemOneQuestion[] questions = Parse("""
            {"model":"m","state":{"a":1},"questions":{
              "z":{"type":"score","instructions":"i","criteria":["low","high"]},
              "a":{"type":"choice","instructions":"i","criteria":{"x":"X","y":null}},
              "m":{"type":"noul","instructions":"i","criteria":{"true":"yes"}}}}
            """, out JsonElement state);

        Assert.Equal(1, state.GetProperty("a").GetInt32());
        Assert.Equal(["z", "a", "m"], questions.Select(q => q.Name));
        Assert.Equal(["0", "1"], questions[0].Options);
        Assert.Equal(["x", "y"], questions[1].Options);
        Assert.Equal(JsonValueKind.Null, questions[1].Descriptions[1].ValueKind);
        Assert.Equal(["false", "true"], questions[2].Options);
        // An omitted boolean criterion falls back to the checkpoint's default wording; a given one is kept.
        Assert.Equal("No, the condition does not hold.", questions[2].Descriptions[0].GetString());
        Assert.Equal("yes", questions[2].Descriptions[1].GetString());
    }

    [Theory]
    [InlineData("""{"questions":{"q":{"type":"noul","instructions":"i"}}}""", "state and questions")]
    [InlineData("""{"state":"s"}""", "state and questions")]
    [InlineData("""{"state":"s","questions":{}}""", "1-512 named questions")]
    [InlineData("""{"state":"s","questions":{"q":{"type":"rank","instructions":"i"}}}""", "type must be choice, noul, or score")]
    [InlineData("""{"state":"s","questions":{"q":{"type":"noul"}}}""", "instructions is required")]
    [InlineData("""{"state":"s","questions":{"q":{"type":"noul","instructions":"i","extra":1}}}""", "unsupported question fields")]
    [InlineData("""{"state":"s","questions":{"q":{"type":"noul","instructions":"i","criteria":{"maybe":"?"}}}}""", "may only contain false and true")]
    [InlineData("""{"state":"s","questions":{"q":{"type":"choice","instructions":"i","criteria":{"only":"one"}}}}""", "at least two named choices")]
    [InlineData("""{"state":"s","questions":{"q":{"type":"score","instructions":"i","criteria":["only"]}}}""", "at least two ordered levels")]
    [InlineData("""{"state":"s","questions":{"q":{"type":"noul","instructions":"i"}},"images":[]}""", "Unsupported request fields")]
    [InlineData("""{"state":"s","questions":{"q":{"type":"noul","instructions":"i"}},"assets":{"img":{}}}""", "assets must be an empty object")]
    public void AMalformedRequest_IsRefusedWithTheUpstreamWording(string json, string expected)
    {
        Assert.Contains(expected, Message(json));
    }

    [Fact]
    public void MoreOptionsThanLabels_AreRefused()
    {
        string options = string.Join(",", Enumerable.Range(0, 300).Select(i => $"\"o{i}\":\"d\""));
        string json = "{\"state\":\"s\",\"questions\":{\"q\":{\"type\":\"choice\",\"instructions\":\"i\",\"criteria\":{" + options + "}}}}";
        Assert.Contains("at most 256 options", Message(json));
    }

    [Fact]
    public void AnEmptyAssetsObject_IsAccepted()
    {
        Assert.Single(Parse("""{"state":"s","questions":{"q":{"type":"noul","instructions":"i"}},"assets":{}}""", out _));
    }

    [Fact]
    public void ThePackedLayouts_AreRefusedByName_AndTheDefaultIsAccepted()
    {
        const string Body = """{"state":"s","questions":{"q":{"type":"noul","instructions":"i"}},"read_kwargs":{"decision_attention_layout":"LAYOUT"}}""";
        Assert.Single(Parse(Body.Replace("LAYOUT", "state_sees_own_question"), out _));
        NotSupportedException error = Assert.Throws<NotSupportedException>(() => Parse(Body.Replace("LAYOUT", "state_sees_no_questions"), out _));
        Assert.Contains("state_sees_own_question", error.Message);
    }
}
