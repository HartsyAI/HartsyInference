using System.Buffers.Binary;
using System.Net;
using System.Net.WebSockets;
using System.Reflection;
using System.Text.Json;
using HartsyInference.Engine;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.Extensions.DependencyInjection;

namespace HartsyInference.API.Tests;

/// <summary>The live music route over a real WebSocket, against a scripted stream of 20 ms stereo frames: open, ready, paced frames, style
/// and sampling changes acknowledged with the frame they land at, errors as events, close with the final stats.</summary>
public sealed class LiveMusicRouteTests : IAsyncLifetime
{
    private const int Frame = 480;
    private readonly FakeStream _stream = new();
    private WebApplication? _app;
    private Uri _address = null!;

    public async Task InitializeAsync()
    {
        WebApplicationBuilder builder = WebApplication.CreateBuilder();
        builder.WebHost.UseUrls("http://127.0.0.1:0");
        builder.Services.AddHartsyInference();
        builder.Services.AddSingleton(FakeEngine.Create(_stream));
        _app = builder.Build();
        _app.MapHartsyInferenceEndpoints();
        await _app.StartAsync();
        _address = new Uri(_app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First());
    }

    public async Task DisposeAsync()
    {
        if (_app is not null) await _app.DisposeAsync();
    }

    private async Task<ClientWebSocket> ConnectAsync()
    {
        ClientWebSocket socket = new();
        await socket.ConnectAsync(new Uri($"ws://{_address.Authority}/v1/native/live-music/ws"),
            new CancellationTokenSource(TimeSpan.FromSeconds(10)).Token);
        return socket;
    }

    private static async Task SendTextAsync(ClientWebSocket socket, object message) =>
        await socket.SendAsync(JsonSerializer.SerializeToUtf8Bytes(message, new JsonSerializerOptions(JsonSerializerDefaults.Web)),
            WebSocketMessageType.Text, true, CancellationToken.None);

    private static async Task<(WebSocketMessageType Type, byte[] Data)> ReceiveAsync(ClientWebSocket socket)
    {
        using CancellationTokenSource cts = new(TimeSpan.FromSeconds(15));
        using MemoryStream message = new();
        byte[] buffer = new byte[8192];
        WebSocketReceiveResult result;
        do
        {
            result = await socket.ReceiveAsync(buffer, cts.Token);
            message.Write(buffer, 0, result.Count);
        }
        while (!result.EndOfMessage);
        return (result.MessageType, message.ToArray());
    }

    private static JsonElement Json(byte[] data) => JsonDocument.Parse(data).RootElement.Clone();

    /// <summary>Reads until a text event of <paramref name="type"/>, counting the audio frames on the way.</summary>
    private static async Task<(JsonElement Event, int Frames)> UntilAsync(ClientWebSocket socket, string type)
    {
        int frames = 0;
        while (true)
        {
            (WebSocketMessageType kind, byte[] data) = await ReceiveAsync(socket);
            if (kind == WebSocketMessageType.Binary)
            {
                Assert.Equal(Frame * 2 * 2, data.Length);
                frames++;
            }
            else if (kind == WebSocketMessageType.Text && Json(data) is { } message && message.GetProperty("type").GetString() == type)
            {
                return (message, frames);
            }
            else if (kind == WebSocketMessageType.Close)
            {
                throw new InvalidOperationException($"The socket closed before a '{type}' event.");
            }
        }
    }

    [Fact]
    public async Task APlainHttpRequestIsToldItNeedsAWebSocket()
    {
        using HttpClient http = new() { BaseAddress = _address };
        HttpResponseMessage response = await http.GetAsync("/v1/native/live-music/ws");
        Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
    }

    [Fact]
    public async Task AStream_OpensSendsPacedFrames_TakesStyleAndSamplingChanges_AndClosesWithStats()
    {
        using ClientWebSocket socket = await ConnectAsync();
        await SendTextAsync(socket, new
        {
            model = "magenta-rt3", modelPath = Path.GetTempPath(), leadFrames = 3, request = new { prompt = "disco funk", seed = 4 },
        });

        (WebSocketMessageType type, byte[] data) = await ReceiveAsync(socket);
        JsonElement ready = Json(data);
        Assert.Equal("ready", ready.GetProperty("type").GetString());
        Assert.Equal((24000, 2, Frame, 20.0, 3, "pcm16"), (ready.GetProperty("sampleRate").GetInt32(), ready.GetProperty("channels").GetInt32(),
            ready.GetProperty("frameSamples").GetInt32(), ready.GetProperty("frameMs").GetDouble(), ready.GetProperty("leadFrames").GetInt32(),
            ready.GetProperty("format").GetString()));
        Assert.Equal(("disco funk", 4), (_stream.Request!.Prompt, _stream.Request.Seed));
        Assert.Null(_stream.Request.Memory);

        (type, data) = await ReceiveAsync(socket);
        Assert.Equal(WebSocketMessageType.Binary, type);
        Assert.Equal(16384, BinaryPrimitives.ReadInt16LittleEndian(data));

        await SendTextAsync(socket, new { type = "style", prompt = "a jazz piano trio" });
        (JsonElement style, _) = await UntilAsync(socket, "style");
        Assert.Equal("a jazz piano trio", style.GetProperty("prompt").GetString());
        Assert.Equal([7, 7], style.GetProperty("tokens").EnumerateArray().Select(t => t.GetInt32()));
        Assert.Contains(("a jazz piano trio", style.GetProperty("frame").GetInt64()), _stream.Styles);

        await SendTextAsync(socket, new { type = "style", tokens = new[] { 1, 2, 3 } });
        (style, _) = await UntilAsync(socket, "style");
        Assert.Equal([1, 2, 3], style.GetProperty("tokens").EnumerateArray().Select(t => t.GetInt32()));
        Assert.Equal([1, 2, 3], _stream.Tokens);

        await SendTextAsync(socket, new { type = "sampling", temperature = 0.5, topK = 12 });
        (JsonElement sampling, _) = await UntilAsync(socket, "sampling");
        Assert.Equal((0.5f, 12), _stream.Sampling);
        Assert.Equal(12, sampling.GetProperty("topK").GetInt32());

        await SendTextAsync(socket, new { type = "sampling", temperature = 0.5 });
        (JsonElement error, _) = await UntilAsync(socket, "error");
        Assert.Contains("topK", error.GetProperty("message").GetString());

        // Paced: about one frame per 20 ms past the lead, never a burst of the whole stream.
        long before = _stream.FramesGenerated;
        await Task.Delay(400);
        long made = _stream.FramesGenerated - before;
        Assert.InRange(made, 1, 40);

        await SendTextAsync(socket, new { type = "close" });
        JsonElement last = default;
        while (true)
        {
            (type, data) = await ReceiveAsync(socket);
            if (type == WebSocketMessageType.Close)
            {
                break;
            }
            if (type == WebSocketMessageType.Text)
            {
                last = Json(data);
            }
        }
        Assert.Equal("stats", last.GetProperty("type").GetString());
        Assert.True(last.GetProperty("final").GetBoolean());
        Assert.True(last.GetProperty("stats").GetProperty("frames").GetInt64() >= 1);
        await Task.Delay(100);
        Assert.True(_stream.Disposed);
    }

    [Fact]
    public async Task ARefusedOpenForwardsTheSessionPolicyAndReportsAnErrorBeforeReady()
    {
        _stream.OpenError = new NotSupportedException("The lease cannot enforce this memory limit.");
        using ClientWebSocket socket = await ConnectAsync();
        await SendTextAsync(socket, new
        {
            model = "magenta-rt3", modelPath = Path.GetTempPath(),
            request = new { memory = new { devices = new[] { "cuda:2", "cuda:0" }, multiGpu = "off", ramLimit = "1GiB", retention = "keep" } },
        });
        (WebSocketMessageType type, byte[] data) = await ReceiveAsync(socket);
        Assert.Equal(WebSocketMessageType.Text, type);
        JsonElement error = Json(data);
        Assert.Equal("error", error.GetProperty("type").GetString());
        Assert.Contains("memory limit", error.GetProperty("message").GetString());
        Assert.Equal(0, _stream.FramesGenerated);
        Assert.NotNull(_stream.Request?.Memory);
        Assert.Equal(new[] { "cuda:2", "cuda:0" }, _stream.Request.Memory.Devices);
        Assert.Equal("off", _stream.Request.Memory.MultiGpu);
        Assert.Equal("1GiB", _stream.Request.Memory.RamLimit);
        Assert.Equal("keep", _stream.Request.Memory.Retention);
    }

    [Fact]
    public async Task ABadLead_IsReportedAsAnErrorAndTheSocketCloses()
    {
        using ClientWebSocket socket = await ConnectAsync();
        await SendTextAsync(socket, new { model = "magenta-rt3", modelPath = Path.GetTempPath(), leadFrames = 0 });
        (WebSocketMessageType type, byte[] data) = await ReceiveAsync(socket);
        Assert.Equal(WebSocketMessageType.Text, type);
        JsonElement error = Json(data);
        Assert.Equal("error", error.GetProperty("type").GetString());
        Assert.Contains("leadFrames", error.GetProperty("message").GetString());
        Assert.Null(_stream.Request);
    }

    [Fact]
    public async Task WhenTheStreamFails_TheClientGetsAnErrorEventAndAServerErrorClose()
    {
        _stream.ThrowAtFrame = 3;
        using ClientWebSocket socket = await ConnectAsync();
        await SendTextAsync(socket, new { model = "magenta-rt3", modelPath = Path.GetTempPath() });
        (JsonElement error, int frames) = await UntilAsync(socket, "error");
        Assert.Contains("the model broke", error.GetProperty("message").GetString());
        Assert.Equal(2, frames);
        WebSocketReceiveResult closed;
        byte[] buffer = new byte[8192];
        using CancellationTokenSource cts = new(TimeSpan.FromSeconds(15));
        do
        {
            closed = await socket.ReceiveAsync(buffer, cts.Token);
        }
        while (closed.MessageType != WebSocketMessageType.Close);
        Assert.Equal(WebSocketCloseStatus.InternalServerError, closed.CloseStatus);
        await socket.CloseAsync(WebSocketCloseStatus.NormalClosure, "bye", cts.Token);
        await Task.Delay(100);
        Assert.True(_stream.Disposed);
    }

    [Fact]
    public async Task AnEngineReleaseMidStream_IsAnErrorEventAndAnUnavailableClose_NotANormalEnd()
    {
        _stream.ReleaseAtFrame = 3;
        using ClientWebSocket socket = await ConnectAsync();
        await SendTextAsync(socket, new { model = "magenta-rt3", modelPath = Path.GetTempPath() });
        (JsonElement error, int frames) = await UntilAsync(socket, "error");
        Assert.Contains("released", error.GetProperty("message").GetString());
        Assert.Equal(2, frames);
        (JsonElement stats, _) = await UntilAsync(socket, "stats");
        Assert.True(stats.GetProperty("final").GetBoolean());
        WebSocketReceiveResult closed;
        byte[] buffer = new byte[8192];
        using CancellationTokenSource cts = new(TimeSpan.FromSeconds(15));
        do
        {
            closed = await socket.ReceiveAsync(buffer, cts.Token);
        }
        while (closed.MessageType != WebSocketMessageType.Close);
        Assert.Equal(WebSocketCloseStatus.EndpointUnavailable, closed.CloseStatus);
    }

    [Fact]
    public async Task ASecondStream_IsRefusedWhileOneIsOpen_AndOpensOnceItCloses()
    {
        using ClientWebSocket first = await ConnectAsync();
        await SendTextAsync(first, new { model = "magenta-rt3", modelPath = Path.GetTempPath() });
        (WebSocketMessageType _, byte[] ready) = await ReceiveAsync(first);
        Assert.Equal("ready", Json(ready).GetProperty("type").GetString());

        using ClientWebSocket second = await ConnectAsync();
        await SendTextAsync(second, new { model = "magenta-rt3", modelPath = Path.GetTempPath() });
        (JsonElement refused, _) = await UntilAsync(second, "error");
        Assert.Contains("already open", refused.GetProperty("message").GetString());

        await SendTextAsync(first, new { type = "close" });
        (_, _) = await UntilAsync(first, "stats");
        using ClientWebSocket third = await ConnectAsync();
        await SendTextAsync(third, new { model = "magenta-rt3", modelPath = Path.GetTempPath() });
        (JsonElement next, _) = await UntilAsync(third, "ready");
        Assert.Equal(2, next.GetProperty("channels").GetInt32());
        await SendTextAsync(third, new { type = "close" });
        (_, _) = await UntilAsync(third, "stats");
    }

    private sealed class FakeStream : ILiveMusicSession
    {
        private long _frames;
        public LiveMusicRequest? Request { get; set; }
        public Exception? OpenError { get; set; }
        public List<(string Prompt, long Frame)> Styles { get; } = [];
        public IReadOnlyList<int>? Tokens { get; private set; }
        public (float Temperature, int TopK) Sampling { get; private set; }
        public int ThrowAtFrame { get; set; }
        public int ReleaseAtFrame { get; set; }
        public bool Disposed { get; private set; }
        public int SampleRate => 24000;
        public int Channels => 2;
        public int FrameSamples => Frame;
        public long FramesGenerated => Interlocked.Read(ref _frames);

        public IReadOnlyList<int> SetStyle(string prompt)
        {
            lock (Styles)
            {
                Styles.Add((prompt, FramesGenerated));
            }
            return [7, 7];
        }

        public void SetStyleTokens(IReadOnlyList<int>? tokens) => Tokens = tokens;

        public void SetSampling(float temperature, int topK) => Sampling = (temperature, topK);

        public void Generate(int frames, Span<float> audio)
        {
            if (ThrowAtFrame > 0 && FramesGenerated + 1 == ThrowAtFrame)
            {
                throw new InvalidOperationException("the model broke");
            }
            if (ReleaseAtFrame > 0 && FramesGenerated + 1 == ReleaseAtFrame)
            {
                throw new ObjectDisposedException("lease");
            }
            audio[..(frames * Frame * 2)].Fill(0.5f);
            Interlocked.Add(ref _frames, frames);
        }

        public void Dispose() => Disposed = true;
    }

    private sealed class FakeService(FakeStream stream) : ILiveMusicService
    {
        public Task<ILiveMusicSession> OpenAsync(ModelSpec spec, LiveMusicRequest request, CancellationToken cancel = default)
        {
            stream.Request = request;
            if (stream.OpenError is { } error) return Task.FromException<ILiveMusicSession>(error);
            return Task.FromResult<ILiveMusicSession>(stream);
        }
    }

    public class FakeEngine : DispatchProxy
    {
        private ILiveMusicService? _service;

        internal static IInferenceEngine Create(object stream)
        {
            IInferenceEngine engine = Create<IInferenceEngine, FakeEngine>();
            ((FakeEngine)(object)engine)._service = new FakeService((FakeStream)stream);
            return engine;
        }

        protected override object? Invoke(MethodInfo? method, object?[]? args) => method?.Name switch
        {
            "get_LiveMusic" => _service,
            "Dispose" => null,
            "get_BackendSelector" or "get_BackendDescription" => "fake",
            _ => throw new NotSupportedException($"The fake engine does not serve {method?.Name}."),
        };
    }
}
