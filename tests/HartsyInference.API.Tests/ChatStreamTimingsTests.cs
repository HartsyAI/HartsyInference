using System.Text.Json;
using HartsyInference.API;
using HartsyInference.API.Endpoints;
using HartsyInference.Engine.Requests;
using Xunit;

namespace HartsyInference.API.Tests;

/// <summary>The streamed usage frame carries the request's prefill and decode timings, as the non-streamed reply does, with the rates
/// <see cref="TextUsage"/> defines.</summary>
public sealed class ChatStreamTimingsTests
{
    [Fact]
    public void UsageFrame_CarriesPrefillAndDecodeRates()
    {
        ChatStreamTranslator translator = new("id", 1, "model", includeUsage: true);
        TextUsage usage = new(2000, 301) { PrefillMilliseconds = 500, DecodeMilliseconds = 6000 };
        _ = translator.Handle(new TextChunk { Kind = TextChunkKind.Usage, Usage = usage }).ToList();

        ChatCompletionChunk last = translator.End().Last();
        ChatTimings timings = Assert.IsType<ChatTimings>(last.Timings);
        Assert.Equal(2000, timings.PromptN);
        Assert.Equal(4000, timings.PromptPerSecond, 6);
        // The decode time covers the 300 tokens after the first.
        Assert.Equal(50, timings.PredictedPerSecond, 6);
        Assert.Equal(usage.PromptTokensPerSecond, timings.PromptPerSecond, 6);
        Assert.Equal(usage.DecodeTokensPerSecond, timings.PredictedPerSecond, 6);
    }

    [Fact]
    public void FinishFrame_CarriesTimings_WithoutIncludeUsage()
    {
        ChatStreamTranslator translator = new("id", 1, "model", includeUsage: false);
        TextUsage usage = new(2000, 301) { PrefillMilliseconds = 500, DecodeMilliseconds = 6000 };
        _ = translator.Handle(new TextChunk { Kind = TextChunkKind.Usage, Usage = usage }).ToList();

        ChatCompletionChunk finish = Assert.Single(translator.End());
        Assert.Null(finish.Usage);
        string json = JsonSerializer.Serialize(finish);
        using JsonDocument doc = JsonDocument.Parse(json);
        JsonElement timings = doc.RootElement.GetProperty("timings");
        Assert.Equal(2000, timings.GetProperty("prompt_n").GetInt32());
        Assert.Equal(500, timings.GetProperty("prompt_ms").GetDouble(), 6);
        Assert.Equal(4000, timings.GetProperty("prompt_per_second").GetDouble(), 6);
        Assert.Equal(50, timings.GetProperty("predicted_per_second").GetDouble(), 6);
        Assert.Equal("stop", doc.RootElement.GetProperty("choices")[0].GetProperty("finish_reason").GetString());
    }

    /// <summary>A second turn that reused 7,900 of its 8,000 prompt tokens: the prefill ran 100 of them, so the rate is over those, and the
    /// usage reports the reused ones as OpenAI's <c>prompt_tokens_details.cached_tokens</c>.</summary>
    [Fact]
    public void ReusedPrefix_IsLeftOutOfThePromptRate_AndReportedAsCached()
    {
        ChatStreamTranslator translator = new("id", 1, "model", includeUsage: true);
        TextUsage usage = new(8000, 11, CachedPromptTokens: 7900) { PrefillMilliseconds = 50, DecodeMilliseconds = 200 };
        _ = translator.Handle(new TextChunk { Kind = TextChunkKind.Usage, Usage = usage }).ToList();

        ChatCompletionChunk last = translator.End().Last();
        using JsonDocument doc = JsonDocument.Parse(JsonSerializer.Serialize(last));
        JsonElement u = doc.RootElement.GetProperty("usage");
        Assert.Equal(8000, u.GetProperty("prompt_tokens").GetInt32());
        Assert.Equal(7900, u.GetProperty("prompt_tokens_details").GetProperty("cached_tokens").GetInt32());
        JsonElement timings = doc.RootElement.GetProperty("timings");
        Assert.Equal(100, timings.GetProperty("prompt_n").GetInt32());
        Assert.Equal(2000, timings.GetProperty("prompt_per_second").GetDouble(), 6);
        Assert.Equal(50, timings.GetProperty("predicted_per_second").GetDouble(), 6);
    }

    [Fact]
    public void UntimedUsage_ReportsZeroRates()
    {
        TextUsage usage = new(12, 3);
        Assert.Equal(0, usage.PromptTokensPerSecond);
        Assert.Equal(0, usage.DecodeTokensPerSecond);
    }
}
