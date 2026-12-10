using System.Text.Json;
using HartsyInference.API;
using HartsyInference.API.Endpoints;
using HartsyInference.Engine.Requests;
using Xunit;

namespace HartsyInference.API.Tests;

/// <summary>The streamed usage frame carries the request's prefill and decode timings, as the non-streamed reply does.</summary>
public sealed class ChatStreamTimingsTests
{
    [Fact]
    public void UsageFrame_CarriesPrefillAndDecodeRates()
    {
        ChatStreamTranslator translator = new("id", 1, "model", includeUsage: true);
        TextUsage usage = new(2000, 300) { PrefillMilliseconds = 500, DecodeMilliseconds = 6000 };
        _ = translator.Handle(new TextChunk { Kind = TextChunkKind.Usage, Usage = usage }).ToList();

        ChatCompletionChunk last = translator.End().Last();
        ChatTimings timings = Assert.IsType<ChatTimings>(last.Timings);
        Assert.Equal(2000, timings.PromptN);
        Assert.Equal(4000, timings.PromptPerSecond, 6);
        Assert.Equal(50, timings.PredictedPerSecond, 6);
        Assert.Equal(usage.PromptTokensPerSecond, timings.PromptPerSecond, 6);
        Assert.Equal(usage.DecodeTokensPerSecond, timings.PredictedPerSecond, 6);
    }

    [Fact]
    public void FinishFrame_CarriesTimings_WithoutIncludeUsage()
    {
        ChatStreamTranslator translator = new("id", 1, "model", includeUsage: false);
        TextUsage usage = new(2000, 300) { PrefillMilliseconds = 500, DecodeMilliseconds = 6000 };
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

    [Fact]
    public void UntimedUsage_ReportsZeroRates()
    {
        TextUsage usage = new(12, 3);
        Assert.Equal(0, usage.PromptTokensPerSecond);
        Assert.Equal(0, usage.DecodeTokensPerSecond);
    }
}
