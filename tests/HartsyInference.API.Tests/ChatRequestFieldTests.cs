using System.Text.Json;
using HartsyInference.API.Endpoints;
using HartsyInference.Engine.Requests;

namespace HartsyInference.API.Tests;

/// <summary>Every field of a chat request the text engine can take reaches its <see cref="TextRequest"/>, and one it cannot is refused by
/// name instead of ignored.</summary>
public sealed class ChatRequestFieldTests
{
    private static ChatCompletionRequest Parse(string extra) => JsonSerializer.Deserialize<ChatCompletionRequest>(
        $$"""{"model":"qwen3","messages":[{"role":"user","content":"hi"}]{{(extra.Length == 0 ? "" : "," + extra)}}}""", new JsonSerializerOptions(JsonSerializerDefaults.Web))!;

    [Fact]
    public void PenaltiesAndTheirWindowReachTheTextRequest()
    {
        TextRequest request = CompatEndpoints.ToTextRequest(Parse("\"presence_penalty\":1.5,\"frequency_penalty\":-0.5,\"repeat_last_n\":64,\"repetition_penalty\":1.1"));

        Assert.Equal(1.5, request.PresencePenalty);
        Assert.Equal(-0.5, request.FrequencyPenalty);
        Assert.Equal(64, request.PenaltyLastN);
        Assert.Equal(1.1f, (float)request.RepetitionPenalty!.Value);
    }

    [Fact]
    public void UnsetPenaltiesStayNull()
    {
        TextRequest request = CompatEndpoints.ToTextRequest(Parse(""));
        Assert.Null(request.PresencePenalty);
        Assert.Null(request.FrequencyPenalty);
        Assert.Null(request.PenaltyLastN);
    }

    [Theory]
    [InlineData("\"speculative_decode\":true,\"temperature\":0", true, true)]
    [InlineData("\"speculative_decode\":false", false, false)]
    [InlineData("", null, false)]
    public void SpeculationIsOptInAndKeepsTheRequestedSampling(string fields, bool? enabled, bool greedy)
    {
        TextRequest request = CompatEndpoints.ToTextRequest(Parse(fields));
        Assert.Equal(enabled, request.SpeculativeDecode);
        Assert.Equal(greedy, request.Greedy);
    }

    [Fact]
    public void NativeTextRequestKeepsSpeculativeDecoding()
    {
        NativeTextRequest request = JsonSerializer.Deserialize<NativeTextRequest>(
            """{"model":"inkling2","request":{"messages":[],"greedy":true,"speculativeDecode":true}}""",
            new JsonSerializerOptions(JsonSerializerDefaults.Web))!;
        Assert.True(request.Request.SpeculativeDecode);
        Assert.True(request.Request.Greedy);
    }

    [Theory]
    [InlineData("\"reasoning_effort\":\"minimal\"", null, 0.1)]
    [InlineData("\"reasoning_effort\":0", null, 0.0)]
    [InlineData("\"reasoning_effort\":0.123", null, 0.123)]
    [InlineData("\"chat_template_kwargs\":{\"reasoning_effort\":\"medium\"}", null, 0.7)]
    [InlineData("\"reasoning_effort\":\"high\",\"chat_template_kwargs\":{\"reasoning_effort\":\"none\"}", 75, null)]
    [InlineData("\"reasoning_effort\":51", 51, null)]
    [InlineData("\"reasoning_effort\":50", 50, 0.5)]
    [InlineData("\"reasoning_effort\":75", 75, 0.75)]
    public void InklingAndStandardEffortsReachTheEngine(string fields, int? expectedEffort, double? expectedLevel)
    {
        TextRequest request = CompatEndpoints.ToTextRequest(Parse(fields));
        Assert.Equal(expectedEffort, request.ReasoningEffort);
        Assert.Equal(expectedLevel, request.InklingReasoningEffort);
    }

    [Theory]
    [InlineData("\"max_tokens\":50,\"max_completion_tokens\":70", 50)]
    [InlineData("\"max_completion_tokens\":70", 70)]
    [InlineData("\"max_tokens\":50", 50)]
    [InlineData("", 4096)]
    public void MaxCompletionTokensIsTheNewNameForMaxTokens(string fields, int expected) =>
        Assert.Equal(expected, CompatEndpoints.ToTextRequest(Parse(fields)).MaxTokens);

    [Theory]
    [InlineData("\"max_tokens\":50", true)]
    [InlineData("\"max_completion_tokens\":4096", true)]
    [InlineData("", false)]
    public void ALimitTheCallerNeverSetStaysUnsetSoAModelCanFillInItsOwn(string fields, bool set) =>
        Assert.Equal(set, CompatEndpoints.ToTextRequest(Parse(fields)).HasMaxTokens);

    [Theory]
    [InlineData("\"stop\":[\"a\",\"b\",\"c\",\"d\",\"e\"]", "at most 4")]
    [InlineData("\"stop\":[\"a\",\"\",\"\",\"\",\"b\"]", "at most 4")]
    [InlineData("\"stop\":[1]", "stop must be")]
    [InlineData("\"stop\":5", "stop must be")]
    [InlineData("\"tool_choice\":\"required\"", "\"required\" is not supported")]
    [InlineData("\"tool_choice\":\"sometimes\"", "'sometimes'")]
    [InlineData("\"tool_choice\":{\"type\":\"function\"}", "tool_choice as an object")]
    [InlineData("\"n\":2", "n=2")]
    [InlineData("\"logit_bias\":{\"50256\":-100}", "logit_bias")]
    [InlineData("\"logprobs\":true", "logprobs")]
    [InlineData("\"max_tokens\":0", "max_tokens must be at least 1; got 0")]
    [InlineData("\"max_tokens\":-5", "max_tokens must be at least 1; got -5")]
    [InlineData("\"max_completion_tokens\":0", "max_tokens must be at least 1; got 0")]
    public void AFieldTheEngineCannotHonourIsRefusedByName(string fields, string expected)
    {
        ArgumentException refused = Assert.Throws<ArgumentException>(() => CompatEndpoints.ToTextRequest(Parse(fields)));
        Assert.Contains(expected, refused.Message, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("\"tool_choice\":\"auto\"")]
    [InlineData("\"tool_choice\":null")]
    [InlineData("\"stop\":null")]
    [InlineData("\"stop\":[]")]
    [InlineData("\"stop\":\"\"")]
    [InlineData("\"n\":1")]
    [InlineData("\"logit_bias\":{}")]
    [InlineData("\"logprobs\":false")]
    public void TheDefaultValueOfAnUnsupportedFieldPasses(string fields) => CompatEndpoints.ToTextRequest(Parse(fields));

    [Theory]
    [InlineData("\"stop\":\"END\"", new[] { "END" })]
    [InlineData("\"stop\":[\"a\",\"\\n\\n\",\"\"]", new[] { "a", "\n\n" })]
    [InlineData("\"stop\":[]", null)]
    public void StopReachesTheTextRequest(string fields, string[]? expected) =>
        Assert.Equal(expected, CompatEndpoints.ToTextRequest(Parse(fields)).StopSequences?.ToArray());

    [Fact]
    public void ToolChoiceNoneOffersNoTools_AndANamedFunctionForcesThatTool()
    {
        string tools = "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"parameters\":{}}}]";
        TextRequest none = CompatEndpoints.ToTextRequest(Parse(tools + ",\"tool_choice\":\"none\""));
        Assert.Null(none.Tools);
        Assert.Null(none.ForceToolId);

        TextRequest named = CompatEndpoints.ToTextRequest(Parse(tools + ",\"tool_choice\":{\"type\":\"function\",\"function\":{\"name\":\"get_weather\"}}"));
        Assert.Single(named.Tools!);
        Assert.Equal("get_weather", named.ForceToolId);

        TextRequest auto = CompatEndpoints.ToTextRequest(Parse(tools));
        Assert.Single(auto.Tools!);
        Assert.Null(auto.ForceToolId);
    }

    [Theory]
    [InlineData("system", TextRole.System)]
    [InlineData("developer", TextRole.System)]
    [InlineData("User", TextRole.User)]
    [InlineData("assistant", TextRole.Assistant)]
    [InlineData("tool", TextRole.Tool)]
    public void AKnownRoleKeepsItsAuthor(string role, TextRole expected)
    {
        ChatCompletionRequest req = Parse("");
        req.Messages[0].Role = role;
        Assert.Equal(expected, CompatEndpoints.ToTextRequest(req).Messages[0].Role);
    }

    [Fact]
    public void AnUnknownRoleIsRefusedInsteadOfReadAsTheUser()
    {
        ChatCompletionRequest req = Parse("");
        req.Messages[0].Role = "narrator";
        Assert.Contains("'narrator'", Assert.Throws<ArgumentException>(() => CompatEndpoints.ToTextRequest(req)).Message, StringComparison.Ordinal);
    }
}
