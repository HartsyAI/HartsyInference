using System.Text;
using System.Text.Json;
using HartsyInference.API.Endpoints;
using HartsyInference.Engine;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.Extensions.DependencyInjection;
using Xunit;

namespace HartsyInference.API.Tests;

/// <summary>A reply the token limit cut inside a tool call reaches <c>/v1/chat/completions</c> as the end of <c>content</c>, the same
/// streamed as not:
/// <c>finish_reason</c> keeps its reason, no partial call is in <c>tool_calls</c>, and <c>timings.tool_call_truncated</c> says what
/// happened.</summary>
public sealed class ChatTruncatedToolCallTests : IAsyncLifetime
{
    private const string CallText =
        "<tool_call>\n<function=write_file>\n<parameter=path>\ntests/test_app.py\n</parameter>\n<parameter=content>\nimport pytest\n";
    private readonly TruncatedText _text = new();
    private WebApplication? _app;
    private HttpClient _http = null!;   // set in InitializeAsync

    public async Task InitializeAsync()
    {
        WebApplicationBuilder builder = WebApplication.CreateBuilder();
        builder.WebHost.UseUrls("http://127.0.0.1:0");
        builder.Services.AddHartsyInference();
        builder.Services.AddSingleton(RealtimeRouteTests.FakeEngine.Create(_text));
        _app = builder.Build();
        _app.MapHartsyInferenceEndpoints();
        await _app.StartAsync();
        string address = _app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First();
        _http = new HttpClient { BaseAddress = new Uri(address), Timeout = TimeSpan.FromSeconds(30) };
    }

    public async Task DisposeAsync()
    {
        _http.Dispose();
        if (_app is not null) await _app.DisposeAsync();
    }

    [Fact]
    public async Task ACutCall_IsContentWithALengthFinish_StreamedAndNot()
    {
        using JsonDocument plain = JsonDocument.Parse(await (await Post(stream: false)).Content.ReadAsStringAsync());
        string body = await (await Post(stream: true)).Content.ReadAsStringAsync();
        JsonElement[] frames = [.. body.Split("\n\n", StringSplitOptions.RemoveEmptyEntries).Where(f => f != "data: [DONE]")
            .Select(f => JsonDocument.Parse(f[6..]).RootElement)];

        JsonElement choice = plain.RootElement.GetProperty("choices")[0];
        Assert.Equal(CallText, choice.GetProperty("message").GetProperty("content").GetString());
        Assert.False(choice.GetProperty("message").TryGetProperty("tool_calls", out JsonElement calls) && calls.ValueKind == JsonValueKind.Array);
        Assert.Equal("length", choice.GetProperty("finish_reason").GetString());
        Assert.True(plain.RootElement.GetProperty("timings").GetProperty("tool_call_truncated").GetBoolean());

        string streamed = string.Concat(frames.Select(f => f.GetProperty("choices")[0].GetProperty("delta"))
            .Where(d => d.TryGetProperty("content", out _)).Select(d => d.GetProperty("content").GetString()));
        Assert.Equal(CallText, streamed);
        Assert.DoesNotContain("tool_calls", body, StringComparison.Ordinal);
        JsonElement finish = frames[^1];
        Assert.Equal("length", finish.GetProperty("choices")[0].GetProperty("finish_reason").GetString());
        Assert.True(finish.GetProperty("timings").GetProperty("tool_call_truncated").GetBoolean());
        Assert.Equal(plain.RootElement.GetProperty("timings").GetProperty("predicted_n").GetInt32(),
            finish.GetProperty("timings").GetProperty("predicted_n").GetInt32());
    }

    [Fact]
    public void CompletedCallsBeforeACutOne_StayCalls_AndTheCutOneStaysContent()
    {
        NativeToolCall done = new() { Id = "call_1_0", Name = "get_time", Arguments = """{"zone":"UTC"}""" };
        TextResult result = new() { Text = CallText, Stop = StopReason.ToolCall, ToolCall = done, ToolCalls = [done], ToolCallTruncated = true };

        ChatMessageDto message = CompatEndpoints.ToAssistantMessage(result);

        Assert.Equal(CallText, message.Content?.Text);
        Assert.Equal("get_time", Assert.Single(message.ToolCalls!).Function.Name);
        Assert.Equal("tool_calls", CompatEndpoints.ToFinishReason(result.Stop));
    }

    [Fact]
    public void AReplyThatWasNotCut_HasNoTruncationField()
    {
        string json = JsonSerializer.Serialize(ChatTimings.From(new TextUsage(10, 5) { PrefillMilliseconds = 1, DecodeMilliseconds = 1 }));
        Assert.DoesNotContain("tool_call_truncated", json, StringComparison.Ordinal);
    }

    private Task<HttpResponseMessage> Post(bool stream)
    {
        string flag = stream ? "true" : "false";
        string json = $$"""{"model":"qwen3","stream":{{flag}},"max_tokens":16,"messages":[{"role":"user","content":"Write the tests."}]}""";
        StringContent body = new(json, Encoding.UTF8, "application/json");
        return _http.PostAsync("/v1/chat/completions", body);
    }

    /// <summary>Replays what the text service returns for a reply cut inside a call: the call's text as the last content, a length stop,
    /// and the flag on
    /// the usage.</summary>
    private sealed class TruncatedText : ITextService
    {
        private static readonly TextUsage Usage = new(40, 16) { PrefillMilliseconds = 20, DecodeMilliseconds = 150, ToolCallTruncated = true };

        public Task<TextResult> GenerateAsync(ModelSpec spec, TextRequest request, CancellationToken cancel = default) =>
            Task.FromResult(new TextResult
        {
            Text = CallText, Stop = StopReason.Length, PromptTokens = 40, CompletionTokens = 16, PrefillMilliseconds = 20, DecodeMilliseconds = 150,
            ToolCallTruncated = true,
        });

        public IAsyncEnumerable<TextChunk> StreamAsync(ModelSpec spec, TextRequest request, CancellationToken cancel = default) =>
            TextStreamPump.Run((sink, _) =>
            {
                sink(new TextChunk { Kind = TextChunkKind.Reasoning, Text = "Write the test file right now." });
                sink(new TextChunk { Kind = TextChunkKind.Chunk, Text = CallText });
                return Task.FromResult<IReadOnlyList<TextChunk>>(
                [
                    new TextChunk { Kind = TextChunkKind.Result, Text = CallText },
                    new TextChunk { Kind = TextChunkKind.StopReason, Stop = StopReason.Length },
                    new TextChunk { Kind = TextChunkKind.Usage, Usage = Usage },
                ]);
            }, cancel);

        public int CountTokens(ModelSpec spec, string text) => 0;

        public bool Unload(string? device = null) => false;
    }
}
