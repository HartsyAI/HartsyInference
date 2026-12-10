using System.Text.Json;
using HartsyInference.API.Endpoints;
using HartsyInference.Engine.Requests;

namespace HartsyInference.API.Tests;

/// <summary>Every field of a chat request the text engine can take reaches its <see cref="TextRequest"/>, and one it cannot is refused by name instead of ignored.</summary>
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
    [InlineData("\"max_tokens\":50,\"max_completion_tokens\":70", 50)]
    [InlineData("\"max_completion_tokens\":70", 70)]
    [InlineData("\"max_tokens\":50", 50)]
    [InlineData("", 4096)]
    public void MaxCompletionTokensIsTheNewNameForMaxTokens(string fields, int expected) =>
        Assert.Equal(expected, CompatEndpoints.ToTextRequest(Parse(fields)).MaxTokens);

    [Theory]
    [InlineData("\"stop\":\"END\"", "stop sequences")]
    [InlineData("\"stop\":[\"a\",\"b\"]", "stop sequences")]
    [InlineData("\"n\":2", "n=2")]
    [InlineData("\"logit_bias\":{\"50256\":-100}", "logit_bias")]
    [InlineData("\"logprobs\":true", "logprobs")]
    public void AFieldTheEngineCannotHonourIsRefusedByName(string fields, string expected)
    {
        ArgumentException refused = Assert.Throws<ArgumentException>(() => CompatEndpoints.ToTextRequest(Parse(fields)));
        Assert.Contains(expected, refused.Message, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("\"stop\":null")]
    [InlineData("\"stop\":[]")]
    [InlineData("\"stop\":\"\"")]
    [InlineData("\"n\":1")]
    [InlineData("\"logit_bias\":{}")]
    [InlineData("\"logprobs\":false")]
    public void TheDefaultValueOfAnUnsupportedFieldPasses(string fields) => CompatEndpoints.ToTextRequest(Parse(fields));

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
