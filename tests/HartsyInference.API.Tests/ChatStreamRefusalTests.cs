using System.Net;
using System.Reflection;
using System.Text;
using System.Text.Json;
using HartsyInference.Core.Exceptions;
using HartsyInference.Engine;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.LLM.Generation;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.Extensions.DependencyInjection;

namespace HartsyInference.API.Tests;

/// <summary>A refusal on <c>/v1/chat/completions</c> answers the same way streamed as not: the status and body of the non-streamed route
/// when the engine refuses
/// before it generates, an error frame without a finish reason when it fails after, or after the stream committed at its deadline.</summary>
public sealed class ChatStreamRefusalTests : IAsyncLifetime
{
    private const double CommitSeconds = 2;
    private readonly ScriptedText _text = new();
    private WebApplication? _app;
    private HttpClient _http = null!;   // set in InitializeAsync

    public async Task InitializeAsync()
    {
        WebApplicationBuilder builder = WebApplication.CreateBuilder();
        builder.WebHost.UseUrls("http://127.0.0.1:0");
        builder.Services.AddHartsyInference(options => options.ChatStreamCommitSeconds = CommitSeconds);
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

    public static TheoryData<string, int> Refusals => new()
    {
        { nameof(HartsyInferenceException), (int)HttpStatusCode.BadRequest },
        { nameof(ArgumentException), (int)HttpStatusCode.BadRequest },
        { nameof(FileNotFoundException), (int)HttpStatusCode.BadRequest },
        { nameof(NotSupportedException), (int)HttpStatusCode.NotImplemented },
        { nameof(ModelUnloadedException), (int)HttpStatusCode.ServiceUnavailable },
        { nameof(SchedulerStoppedException), (int)HttpStatusCode.ServiceUnavailable },
        { nameof(SchedulerQueueFullException), (int)HttpStatusCode.TooManyRequests },
        { nameof(InvalidOperationException), (int)HttpStatusCode.InternalServerError },
    };

    [Theory]
    [MemberData(nameof(Refusals))]
    public async Task ARefusalBeforeTheFirstChunkIsTheSameResponseStreamedAsNot(string exception, int status)
    {
        _text.Fail = Make(exception);
        HttpResponseMessage plain = await Post(stream: false);
        HttpResponseMessage streamed = await Post(stream: true);

        Assert.Equal(status, (int)plain.StatusCode);
        Assert.Equal(plain.StatusCode, streamed.StatusCode);
        Assert.Equal(await plain.Content.ReadAsStringAsync(), await streamed.Content.ReadAsStringAsync());
        Assert.Equal("application/json", streamed.Content.Headers.ContentType?.MediaType);
    }

    [Fact]
    public async Task AFailureAfterTheFirstChunkEndsTheStreamWithAnErrorFrameAndNoStop()
    {
        _text.Fail = new NotSupportedException("the third token is refused");
        _text.ChunksBeforeFailure = ["Hello", " there"];
        HttpResponseMessage response = await Post(stream: true);
        string body = await response.Content.ReadAsStringAsync();

        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        string[] frames = [.. body.Split("\n\n", StringSplitOptions.RemoveEmptyEntries)];
        Assert.Equal("assistant", Json(frames[0]).GetProperty("choices")[0].GetProperty("delta").GetProperty("role").GetString());
        Assert.Equal("Hello", Json(frames[1]).GetProperty("choices")[0].GetProperty("delta").GetProperty("content").GetString());
        JsonElement error = Json(frames[^1]).GetProperty("error");
        Assert.Equal("the third token is refused", error.GetProperty("message").GetString());
        Assert.Equal("invalid_request_error", error.GetProperty("type").GetString());
        Assert.DoesNotContain("finish_reason\":\"stop", body, StringComparison.Ordinal);
        Assert.DoesNotContain("[DONE]", body, StringComparison.Ordinal);
    }

    [Fact]
    public async Task AFirstChunkLaterThanTheDeadlineFindsTheStreamCommitted_SoARefusalIsAnErrorFrame()
    {
        _text.Fail = new NotSupportedException("refused after a long load");
        _text.DelayBeforeFailure = TimeSpan.FromSeconds(CommitSeconds * 2);
        HttpResponseMessage response = await Post(stream: true);
        string body = await response.Content.ReadAsStringAsync();

        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        string[] frames = [.. body.Split("\n\n", StringSplitOptions.RemoveEmptyEntries)];
        Assert.Equal("assistant", Json(frames[0]).GetProperty("choices")[0].GetProperty("delta").GetProperty("role").GetString());
        Assert.Equal("refused after a long load", Json(frames[^1]).GetProperty("error").GetProperty("message").GetString());
        Assert.DoesNotContain("[DONE]", body, StringComparison.Ordinal);
    }

    [Fact]
    public async Task AReplyThatCompletesStillEndsWithItsFinishReasonAndDone()
    {
        _text.ChunksBeforeFailure = ["Hi"];
        HttpResponseMessage response = await Post(stream: true);
        string body = await response.Content.ReadAsStringAsync();

        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        Assert.Contains("\"finish_reason\":\"stop\"", body, StringComparison.Ordinal);
        Assert.EndsWith("data: [DONE]\n\n", body, StringComparison.Ordinal);
        Assert.DoesNotContain("\"error\"", body, StringComparison.Ordinal);
    }

    private Task<HttpResponseMessage> Post(bool stream)
    {
        StringContent body = new($$"""{"model":"qwen3","stream":{{(stream ? "true" : "false")}},"messages":[{"role":"user","content":"hi"}]}""", Encoding.UTF8, "application/json");
        return _http.PostAsync("/v1/chat/completions", body);
    }

    private static JsonElement Json(string frame) => JsonDocument.Parse(frame.StartsWith("data: ",
        StringComparison.Ordinal) ? frame[6..] : frame).RootElement;

    private static Exception Make(string name) => name switch
    {
        nameof(HartsyInferenceException) => new HartsyInferenceException("refused by name"),
        nameof(ArgumentException) => new ArgumentException("refused by name"),
        nameof(FileNotFoundException) => new FileNotFoundException("refused by name"),
        nameof(NotSupportedException) => new NotSupportedException("refused by name"),
        nameof(ModelUnloadedException) => new ModelUnloadedException("refused by name"),
        nameof(SchedulerStoppedException) => new SchedulerStoppedException(),
        nameof(SchedulerQueueFullException) => new SchedulerQueueFullException(4),
        _ => new InvalidOperationException("refused by name"),
    };

    /// <summary>A text service that fails the way the engine does, through the real stream pump, so the streamed and non-streamed routes
    /// see one exception.</summary>
    private sealed class ScriptedText : ITextService
    {
        public Exception? Fail { get; set; }
        public string[] ChunksBeforeFailure { get; set; } = [];
        public TimeSpan DelayBeforeFailure { get; set; }

        public Task<TextResult> GenerateAsync(ModelSpec spec, TextRequest request, CancellationToken cancel = default) =>
            Fail is { } fail ? Task.FromException<TextResult>(fail) : Task.FromResult(new TextResult { Text = "Hi", Stop = StopReason.Stop });

        public IAsyncEnumerable<TextChunk> StreamAsync(ModelSpec spec, TextRequest request, CancellationToken cancel = default) =>
            TextStreamPump.Run((sink, _) =>
            {
                foreach (string piece in ChunksBeforeFailure) sink(new TextChunk { Kind = TextChunkKind.Chunk, Text = piece });
                Thread.Sleep(DelayBeforeFailure);
                if (Fail is { } fail) throw fail;
                return Task.FromResult<IReadOnlyList<TextChunk>>([new TextChunk { Kind = TextChunkKind.StopReason, Stop = StopReason.Stop }]);
            }, cancel);

        public int CountTokens(ModelSpec spec, string text) => 0;

        public bool Unload(string? device = null) => false;
    }
}
