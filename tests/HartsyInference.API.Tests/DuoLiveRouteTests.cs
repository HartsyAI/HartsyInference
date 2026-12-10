using System.Buffers.Binary;
using System.Diagnostics;
using System.Net;
using System.Net.Http.Json;
using System.Net.WebSockets;
using System.Reflection;
using System.Text.Json;
using System.Text.Json.Nodes;
using HartsyInference.Core.Configuration;
using HartsyInference.Tools.DuoLive;
using HartsyInference.Engine;
using HartsyInference.Engine.Features.DuoConversation;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.Engine.Services;
using HartsyInference.Engine.Tests.Duo;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.Extensions.DependencyInjection;

namespace HartsyInference.API.Tests;

/// <summary>The live Duo route over a real WebSocket against the in-process server on the CPU with the tiny release (real tiny Intent, synthetic
/// DiT, fake decoders): the handshake, a typed turn, chunks paced on the 0.708 s clock with their A/V clock and media, the statistics, the end;
/// the refusals the HTTP open gives (paths, limits, the shared session cap); a client that disconnects frees the cap.</summary>
[Collection("ModelsRootKnob")]
public sealed class DuoLiveRouteTests : IAsyncLifetime
{
    private readonly DuoConversationRelease _release = new();
    private WebApplication? _app;
    private Uri _address = null!;
    private HttpClient _http = null!;

    public async Task InitializeAsync()
    {
        KnobStore.Set(EngineKnobs.ModelsRoot, _release.Fixture.Root);
        WebApplicationBuilder builder = WebApplication.CreateBuilder();
        builder.WebHost.UseUrls("http://127.0.0.1:0");
        builder.Services.AddHartsyInference(options => options.Backend = "cpu");
        _app = builder.Build();
        _app.MapHartsyInferenceEndpoints();
        await _app.StartAsync();
        _address = new Uri(_app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First());
        _http = new HttpClient { BaseAddress = _address, Timeout = TimeSpan.FromSeconds(300) };
    }

    public async Task DisposeAsync()
    {
        _http?.Dispose();
        if (_app is not null)
        {
            await _app.DisposeAsync();
        }
        KnobStore.Clear(EngineKnobs.ModelsRoot);
        _release.Dispose();
    }

    [Fact]
    public async Task APlainHttpRequestIsToldItNeedsAWebSocket()
    {
        HttpResponseMessage response = await _http.GetAsync("/v1/native/duo/ws");
        Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
    }

    /// <summary>Open, a typed turn, two chunks a slot apart with their clock, frames and audio, then the end: the last block, the final statistics
    /// with every stage, the end reason and a normal close.</summary>
    [Fact]
    public async Task ATypedTurn_IsPacedOutWithItsClockAndEnds()
    {
        using ClientWebSocket socket = await DuoLiveClient.ConnectAsync(_address);
        await DuoLiveClient.SendAsync(socket, new { session = Open(), leadChunks = 1, maxAheadChunks = 2, turns = "client" });
        JsonElement ready = await DuoLiveClient.ReceiveJsonAsync(socket);
        Assert.Equal("ready", ready.GetProperty("type").GetString());
        Assert.Equal(17_000.0 / 24, ready.GetProperty("chunkMs").GetDouble(), 6);
        Assert.Equal((24, 32_000, 16_000), (ready.GetProperty("fps").GetInt32(), ready.GetProperty("sampleRate").GetInt32(),
            ready.GetProperty("inputSampleRate").GetInt32()));
        Assert.False(ready.GetProperty("hearsSpeech").GetBoolean());
        Assert.False(ready.GetProperty("realTime").GetProperty("capable").GetBoolean());
        Assert.Contains("ignored", ready.GetProperty("camera").GetString(), StringComparison.Ordinal);

        await DuoLiveClient.SendAsync(socket, new { type = "video_frame", jpeg = "AAAA" });
        await DuoLiveClient.SendAsync(socket, new { type = "text", text = "hi there" });
        List<DuoLiveClient.Chunk> chunks = await DuoLiveClient.ReceiveChunksAsync(socket, 2);
        Assert.Equal([0, 1], chunks.Select(c => c.Header.GetProperty("index").GetInt32()));
        Assert.Equal(JsonValueKind.Null, chunks[0].Header.GetProperty("clock").ValueKind);
        Assert.Empty(chunks[0].Payload);
        // Paced: the second chunk is not sent before its slot, 0.708 s after the first.
        Assert.True(chunks[1].ArrivedMs - chunks[0].ArrivedMs >= 650, $"{chunks[1].ArrivedMs - chunks[0].ArrivedMs} ms apart");
        AssertMedia(chunks[1], block: 0);

        await DuoLiveClient.SendAsync(socket, new { type = "end" });
        List<JsonElement> tail = [];
        DuoLiveClient.Chunk? last = null;
        while (true)
        {
            (WebSocketMessageType type, byte[] data) = await DuoLiveClient.ReceiveAsync(socket);
            if (type == WebSocketMessageType.Close)
            {
                break;
            }
            if (type == WebSocketMessageType.Binary)
            {
                continue;
            }
            JsonElement message = DuoLiveClient.Json(data);
            tail.Add(message);
            if (message.GetProperty("type").GetString() == "chunk" && message.GetProperty("final").GetBoolean())
            {
                (WebSocketMessageType _, byte[] payload) = await DuoLiveClient.ReceiveAsync(socket);
                last = new DuoLiveClient.Chunk(message, payload, 0);
            }
        }
        Assert.NotNull(last);
        Assert.True(last.Header.GetProperty("clock").GetProperty("block").GetInt32() >= 1);
        Assert.Contains(tail, m => m.GetProperty("type").GetString() == "ended" && m.GetProperty("reason").GetString() == "client");
        JsonElement stats = tail.Last(m => m.GetProperty("type").GetString() == "stats").GetProperty("stats");
        foreach (string stage in new[] { "recognition", "intent", "denoise", "decode", "pull", "endToEnd", "send", "lateness" })
        {
            Assert.True(stats.GetProperty("stages").TryGetProperty(stage, out JsonElement s), stage);
            Assert.True(s.TryGetProperty("p90Ms", out _) && s.TryGetProperty("buckets", out _), stage);
        }
        Assert.True(stats.GetProperty("chunks").GetInt64() >= 2);
        Assert.Equal(1, stats.GetProperty("cameraFramesIgnored").GetInt64());
        Assert.True(stats.GetProperty("realTimeChunksPerSecond").GetDouble() > 1.4);
        Assert.True(stats.TryGetProperty("realTimeFactor", out _));
        Assert.Equal(WebSocketCloseStatus.NormalClosure, socket.CloseStatus);
    }

    /// <summary>The open is checked as the HTTP open is: a path outside the models root, a live option out of range and a bad JSON body are 400s
    /// with the HTTP body; the session cap is shared both ways (a live conversation fills it for HTTP and an HTTP one for live).</summary>
    [Fact]
    public async Task Refusals_MatchTheHttpOpen_AndTheCapIsShared()
    {
        await AssertRefused(new { session = Open(modelPath: "../elsewhere") }, 400, "outside the models root");
        await AssertRefused(new { session = Open(), leadChunks = 99 }, 400, "leadChunks");
        await AssertRefused(new { session = Open(), inputSampleRate = 48_000 }, 400, "16 kHz");
        await AssertRefused(new { session = Open(voice: true) }, 400, "Duo v1 has no voice input");
        // The recogniser is checked by the HTTP open's code too.
        await AssertRefused(new { session = Open(speechModel: "whisper:base", speechEngine: "deepspeech") }, 400, "Unknown speech engine");
        await AssertRefused(new { session = Open(speechModel: "whisper:base") }, 404, "audio/stt/openai--whisper-base under the models root");
        await AssertRefused("not json", 400, "not valid JSON");

        HttpResponseMessage opened = await _http.PostAsJsonAsync("/v1/native/duo/sessions", Open());
        Assert.Equal(HttpStatusCode.OK, opened.StatusCode);
        string id = JsonDocument.Parse(await opened.Content.ReadAsStringAsync()).RootElement.GetProperty("sessionId").GetString()!;
        await AssertRefused(new { session = Open() }, 429, "rate_limit_error");
        await _http.DeleteAsync($"/v1/native/duo/sessions/{id}");

        using ClientWebSocket socket = await DuoLiveClient.ConnectAsync(_address);
        await DuoLiveClient.SendAsync(socket, new { session = Open() });
        Assert.Equal("ready", (await DuoLiveClient.ReceiveJsonAsync(socket)).GetProperty("type").GetString());
        Assert.Equal(HttpStatusCode.TooManyRequests, (await _http.PostAsJsonAsync("/v1/native/duo/sessions", Open())).StatusCode);
        await DuoLiveClient.SendAsync(socket, new { type = "close" });
        await DuoLiveClient.WaitForAsync(async () => (await _http.PostAsJsonAsync("/v1/native/duo/sessions", Open())) is { StatusCode: HttpStatusCode.OK } r
            && await _http.DeleteAsync($"/v1/native/duo/sessions/{await SessionId(r)}") is not null);
    }

    /// <summary>A client that drops mid-conversation (no close frame) stops it: the conversation is released and the cap frees for the next
    /// open.</summary>
    [Fact]
    public async Task ADisconnect_ReleasesTheConversation()
    {
        ClientWebSocket socket = await DuoLiveClient.ConnectAsync(_address);
        await DuoLiveClient.SendAsync(socket, new { session = Open() });
        Assert.Equal("ready", (await DuoLiveClient.ReceiveJsonAsync(socket)).GetProperty("type").GetString());
        await DuoLiveClient.SendAsync(socket, new { type = "text", text = "hi there" });
        await DuoLiveClient.ReceiveChunksAsync(socket, 1);
        socket.Abort();
        socket.Dispose();
        await DuoLiveClient.WaitForAsync(async () => (await _http.PostAsJsonAsync("/v1/native/duo/sessions", Open())) is { StatusCode: HttpStatusCode.OK } r
            && await _http.DeleteAsync($"/v1/native/duo/sessions/{await SessionId(r)}") is not null);
    }

    private static async Task<string> SessionId(HttpResponseMessage response) =>
        JsonDocument.Parse(await response.Content.ReadAsStringAsync()).RootElement.GetProperty("sessionId").GetString()!;

    private async Task AssertRefused(object open, int status, string reason)
    {
        using ClientWebSocket socket = await DuoLiveClient.ConnectAsync(_address);
        if (open is string raw)
        {
            await socket.SendAsync(System.Text.Encoding.UTF8.GetBytes(raw), WebSocketMessageType.Text, true, CancellationToken.None);
        }
        else
        {
            await DuoLiveClient.SendAsync(socket, open);
        }
        JsonElement error = await DuoLiveClient.ReceiveJsonAsync(socket);
        string text = error.GetRawText();
        Assert.Equal("error", error.GetProperty("type").GetString());
        Assert.True(error.GetProperty("status").GetInt32() == status, text);
        Assert.Contains(reason, text, StringComparison.Ordinal);
        Assert.DoesNotContain(_release.Fixture.Root.Replace("\\", "\\\\", StringComparison.Ordinal), text, StringComparison.Ordinal);
        (WebSocketMessageType type, byte[] _) = await DuoLiveClient.ReceiveAsync(socket);
        Assert.Equal(WebSocketMessageType.Close, type);
        Assert.Equal(status >= 500 ? WebSocketCloseStatus.InternalServerError : WebSocketCloseStatus.PolicyViolation, socket.CloseStatus);
    }

    /// <summary>A chunk's media: 17 PNG frames and the block's 22,667 stereo samples as 16-bit PCM, on one clock.</summary>
    internal static void AssertMedia(DuoLiveClient.Chunk chunk, int block)
    {
        JsonElement clock = chunk.Header.GetProperty("clock");
        Assert.Equal(block, clock.GetProperty("block").GetInt32());
        Assert.Equal(17L * block, clock.GetProperty("frameStart").GetInt64());
        Assert.Equal(DuoRecipePipeline.FirstSample(block), clock.GetProperty("audioStartSample").GetInt64());
        int[] frameBytes = [.. chunk.Header.GetProperty("frameBytes").EnumerateArray().Select(e => e.GetInt32())];
        Assert.Equal(17, frameBytes.Length);
        int audioBytes = chunk.Header.GetProperty("audioBytes").GetInt32();
        Assert.Equal(clock.GetProperty("audioSamples").GetInt32() * 2 * 2, audioBytes);
        Assert.Equal(frameBytes.Sum() + audioBytes, chunk.Payload.Length);
        // Every frame is a PNG.
        int at = 0;
        foreach (int length in frameBytes)
        {
            Assert.Equal(0x89, chunk.Payload[at]);
            Assert.Equal((byte)'P', chunk.Payload[at + 1]);
            at += length;
        }
    }

    private static object Open(bool voice = false, string modelPath = "release", string? speechModel = null, string? speechEngine = null) => new
    {
        model = DuoConversationRelease.Family,
        modelPath,
        portrait = Convert.ToBase64String(PngEncoder.Encode(DuoConversationRelease.Portrait().Rgb, 48, 80)),
        description = "A tiny test assistant.",
        width = DuoReleaseFixture.Size,
        height = DuoReleaseFixture.Size,
        steps = DuoReleaseFixture.Steps,
        maxNewTokens = 3,
        maxIntentTokens = 4096,
        speechModel,
        speechEngine,
        voice = voice ? new { data = Convert.ToBase64String([1, 2, 3]) } : null,
    };
}

/// <summary>The live route with microphone audio: a fake engine opens tiny-release conversations with a scripted recogniser on a memory-tracking
/// device, so the server's VAD, the spoken turn and the release of device memory after a disconnect can be seen.</summary>
[Collection("ModelsRootKnob")]
public sealed class DuoLiveSpeechRouteTests : IAsyncLifetime
{
    private readonly DuoConversationHarness _harness = new();
    private readonly HarnessDuoService _service;
    private WebApplication? _app;
    private Uri _address = null!;

    public DuoLiveSpeechRouteTests()
    {
        _service = new HarnessDuoService(_harness);
    }

    public async Task InitializeAsync()
    {
        KnobStore.Set(EngineKnobs.ModelsRoot, _harness.Release.Root);
        WebApplicationBuilder builder = WebApplication.CreateBuilder();
        builder.WebHost.UseUrls("http://127.0.0.1:0");
        builder.Services.AddHartsyInference();
        IInferenceEngine engine = DispatchProxy.Create<IInferenceEngine, DuoFakeEngine>();
        ((DuoFakeEngine)(object)engine).Service = _service;
        builder.Services.AddSingleton(engine);
        _app = builder.Build();
        _app.MapHartsyInferenceEndpoints();
        await _app.StartAsync();
        _address = new Uri(_app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First());
    }

    public async Task DisposeAsync()
    {
        if (_app is not null)
        {
            await _app.DisposeAsync();
        }
        KnobStore.Clear(EngineKnobs.ModelsRoot);
        _service.Kept?.Dispose();
        _harness.Dispose();
    }

    /// <summary>Microphone PCM in odd-sized messages: the server's VAD closes the spoken turn after the silence, the recogniser hears it, and the
    /// chunks carry its words. Then the client drops: the loop stops and nothing the conversation placed is left on the device.</summary>
    [Fact]
    public async Task MicrophoneSpeech_IsHeardAndADisconnectReleasesTheDevice()
    {
        using ClientWebSocket socket = await DuoLiveClient.ConnectAsync(_address);
        await DuoLiveClient.SendAsync(socket, new
        {
            session = new { model = "duo-v1-causal", modelPath = "release", portrait = Convert.ToBase64String(PngEncoder.Encode(new byte[48 * 80 * 3], 48, 80)),
                description = "A tiny test assistant." },
            turns = "vad",
            vadSilenceMs = 400,
        });
        JsonElement ready = await DuoLiveClient.ReceiveJsonAsync(socket);
        Assert.True(ready.GetProperty("hearsSpeech").GetBoolean());
        Assert.Equal("vad", ready.GetProperty("turns").GetString());

        float[] speech = [.. new float[3_200], .. Enumerable.Range(0, 16_000).Select(i => 0.35f * MathF.Sin(2 * MathF.PI * 220 * i / 16_000)), .. new float[16_000]];
        byte[] pcm = new byte[speech.Length * 2];
        for (int i = 0; i < speech.Length; i++)
        {
            BinaryPrimitives.WriteInt16LittleEndian(pcm.AsSpan(i * 2), (short)(speech[i] * 32767));
        }
        for (int at = 0; at < pcm.Length; at += 3_201)
        {
            await socket.SendAsync(pcm.AsMemory(at, Math.Min(3_201, pcm.Length - at)), WebSocketMessageType.Binary, true, CancellationToken.None);
        }
        List<DuoLiveClient.Chunk> chunks = await DuoLiveClient.ReceiveChunksAsync(socket, 2);
        Assert.Contains("hello", chunks[0].Header.GetProperty("userText").GetString(), StringComparison.Ordinal);
        DuoLiveRouteTests.AssertMedia(chunks[1], block: 0);
        Assert.True(_service.Device.ResidentBytes > 0 || _service.Device.Placements > 0);

        socket.Abort();
        await DuoLiveClient.WaitForAsync(() => Task.FromResult(_service.Asr.Disposed));
        Assert.Equal(0, _service.Device.ResidentBytes);
    }

    /// <summary>Other clients filling the long-running queue do not end a running conversation: its calls wait for a slot (the queue refuses new
    /// work meanwhile), and once the queue drains the chunks arrive with no error.</summary>
    [Fact]
    public async Task AFullQueue_DelaysButDoesNotEndTheConversation()
    {
        using ClientWebSocket socket = await DuoLiveClient.ConnectAsync(_address);
        await DuoLiveClient.SendAsync(socket, new { session = Session(), turns = "vad", vadSilenceMs = 400 });
        Assert.Equal("ready", (await DuoLiveClient.ReceiveJsonAsync(socket)).GetProperty("type").GetString());

        InferenceQueue queue = _app!.Services.GetRequiredKeyedService<InferenceQueue>(QueueKeys.LongRunning);
        TaskCompletionSource release = new(TaskCreationOptions.RunContinuationsAsynchronously);
        List<Task<int>> blockers = [];
        for (int i = 0; i < 32; i++)
        {
            Task<int> blocker = queue.EnqueueAsync(async () =>
            {
                await release.Task;
                return 0;
            }, CancellationToken.None);
            if (blocker.IsFaulted)
            {
                _ = blocker.Exception;
                break;
            }
            blockers.Add(blocker);
        }
        await Assert.ThrowsAsync<QueueFullException>(() => queue.EnqueueAsync(() => Task.FromResult(0), CancellationToken.None));

        await socket.SendAsync(Pcm16(Speech()), WebSocketMessageType.Binary, true, CancellationToken.None);
        await Task.Delay(1_000);
        release.SetResult();
        await Task.WhenAll(blockers);
        List<DuoLiveClient.Chunk> chunks = await DuoLiveClient.ReceiveChunksAsync(socket, 2);
        Assert.Contains("hello", chunks[0].Header.GetProperty("userText").GetString(), StringComparison.Ordinal);
    }

    /// <summary>A message past the limit mid-conversation is refused with the HTTP error shape, the final statistics still go out, and the socket
    /// closes as a policy violation.</summary>
    [Fact]
    public async Task AnOversizedMessage_IsRefusedWithTheFinalStats()
    {
        using ClientWebSocket socket = await DuoLiveClient.ConnectAsync(_address);
        await DuoLiveClient.SendAsync(socket, new { session = Session() });
        Assert.Equal("ready", (await DuoLiveClient.ReceiveJsonAsync(socket)).GetProperty("type").GetString());
        await socket.SendAsync(new byte[9 << 20], WebSocketMessageType.Text, true, CancellationToken.None);
        List<string> types = [];
        while (true)
        {
            (WebSocketMessageType type, byte[] data) = await DuoLiveClient.ReceiveAsync(socket);
            if (type == WebSocketMessageType.Close)
            {
                break;
            }
            JsonElement message = DuoLiveClient.Json(data);
            types.Add(message.GetProperty("type").GetString()!);
            if (types[^1] == "error")
            {
                Assert.Equal(400, message.GetProperty("status").GetInt32());
                Assert.Contains("too large", message.GetRawText(), StringComparison.Ordinal);
            }
        }
        Assert.Equal(["error", "stats"], types);
        Assert.Equal(WebSocketCloseStatus.PolicyViolation, socket.CloseStatus);
    }

    private static object Session() => new
    {
        model = "duo-v1-causal", modelPath = "release", portrait = Convert.ToBase64String(PngEncoder.Encode(new byte[48 * 80 * 3], 48, 80)),
        description = "A tiny test assistant.",
    };

    private static float[] Speech() =>
        [.. new float[3_200], .. Enumerable.Range(0, 16_000).Select(i => 0.35f * MathF.Sin(2 * MathF.PI * 220 * i / 16_000)), .. new float[16_000]];

    private static byte[] Pcm16(float[] samples)
    {
        byte[] pcm = new byte[samples.Length * 2];
        for (int i = 0; i < samples.Length; i++)
        {
            BinaryPrimitives.WriteInt16LittleEndian(pcm.AsSpan(i * 2), (short)(samples[i] * 32767));
        }
        return pcm;
    }

    /// <summary>The soak client the box jobs run (<c>tools/DuoLiveClient</c>) against this server: it streams a spoken turn, stops after three
    /// chunks, finds no A/V clock problem, and writes its record (table, statistics, frames, soundtrack, summary).</summary>
    [Fact]
    public async Task TheSoakClient_RecordsARun()
    {
        string dir = Path.Combine(_harness.Release.Root, "soak");
        float[] speech = [.. new float[3_200], .. Enumerable.Range(0, 16_000).Select(i => 0.35f * MathF.Sin(2 * MathF.PI * 220 * i / 16_000)), .. new float[16_000]];
        JsonObject open = new()
        {
            ["session"] = new JsonObject
            {
                ["model"] = "duo-v1-causal", ["modelPath"] = "release", ["description"] = "A tiny test assistant.",
                ["portrait"] = Convert.ToBase64String(PngEncoder.Encode(new byte[48 * 80 * 3], 48, 80)),
            },
            ["turns"] = "vad",
            ["vadSilenceMs"] = 400,
        };
        SoakResult result = await DuoLiveSoak.RunAsync(new SoakOptions
        {
            Url = new Uri($"ws://{_address.Authority}/v1/native/duo/ws"), Open = open, Microphone = speech, Paced = false, MaxChunks = 3,
            IdleSeconds = 30, TimeoutSeconds = 120, OutDir = dir,
        }, TextWriter.Null);

        Assert.Null(result.Error);
        Assert.Equal("client", result.EndReason);
        Assert.True(result.Chunks.Count >= 4, $"{result.Chunks.Count} chunks");
        Assert.True(result.Chunks[^1].Final);
        Assert.Empty(result.AvProblems);
        Assert.NotNull(result.FinalStats);
        Assert.Contains("real-time flag: false", result.Summary, StringComparison.Ordinal);
        Assert.Equal(result.Chunks.Count + 1, File.ReadAllLines(Path.Combine(dir, "chunks.tsv")).Length);
        Assert.True(File.Exists(Path.Combine(dir, "stats.json")) && File.Exists(Path.Combine(dir, "audio.wav")));
        Assert.True(File.Exists(Path.Combine(dir, "frames", "frame_000000.png")));
    }

    /// <summary>Opens tiny-release conversations through the harness: a scripted recogniser, a memory-tracking device, and the pipeline kept
    /// outside the session as the engine's cache keeps it.</summary>
    internal sealed class HarnessDuoService(DuoConversationHarness harness) : IDuoConversationService
    {
        public DuoTrackingDevice Device { get; } = new(harness.Cpu);

        public DuoScriptedTranscriber Asr { get; } = new([("hello", 0.10, 0.40), ("there", 0.60, 0.90)]);

        public IDisposable? Kept { get; private set; }

        public Task<DuoConversationSession> OpenAsync(DuoConversationRequest request, CancellationToken cancel = default) =>
            Task.FromResult(harness.Open(chunk => chunk == 2 ? DuoConversationFakes.Say("hi") : DuoConversationFakes.Listen(), Asr, Device,
                keep: p => Kept = p).Session);
    }

    public class DuoFakeEngine : DispatchProxy
    {
        internal IDuoConversationService? Service { get; set; }

        protected override object? Invoke(MethodInfo? method, object?[]? args) => method?.Name switch
        {
            "get_DuoConversations" => Service,
            "Dispose" => null,
            "get_BackendSelector" or "get_BackendDescription" => "fake",
            _ => throw new NotSupportedException($"The fake engine does not serve {method?.Name}."),
        };
    }
}

/// <summary>The live route's input caps and open timeout with the server options set low: dropped turns as <c>warning</c> events, the
/// <c>input_flood</c> end with a policy-violation close, and a client that never sends the open message.</summary>
[Collection("ModelsRootKnob")]
public sealed class DuoLiveCapsRouteTests : IAsyncLifetime
{
    private readonly DuoConversationHarness _harness = new();
    private DuoLiveSpeechRouteTests.HarnessDuoService _service = null!;
    private WebApplication? _app;
    private Uri _address = null!;

    public async Task InitializeAsync()
    {
        _service = new DuoLiveSpeechRouteTests.HarnessDuoService(_harness);
        KnobStore.Set(EngineKnobs.ModelsRoot, _harness.Release.Root);
        WebApplicationBuilder builder = WebApplication.CreateBuilder();
        builder.WebHost.UseUrls("http://127.0.0.1:0");
        builder.Services.AddHartsyInference(options =>
        {
            options.DuoLiveMaxPendingTurns = 1;
            options.DuoLiveDroppedTurnLimit = 3;
            options.DuoLiveOpenTimeoutSeconds = 1;
        });
        IInferenceEngine engine = DispatchProxy.Create<IInferenceEngine, DuoLiveSpeechRouteTests.DuoFakeEngine>();
        ((DuoLiveSpeechRouteTests.DuoFakeEngine)(object)engine).Service = _service;
        builder.Services.AddSingleton(engine);
        _app = builder.Build();
        _app.MapHartsyInferenceEndpoints();
        await _app.StartAsync();
        _address = new Uri(_app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First());
    }

    public async Task DisposeAsync()
    {
        if (_app is not null)
        {
            await _app.DisposeAsync();
        }
        KnobStore.Clear(EngineKnobs.ModelsRoot);
        _service.Kept?.Dispose();
        _harness.Dispose();
    }

    /// <summary>Typed turns flooded at a conversation that holds one waiting: each drop is a <c>warning</c>, three in a row end it with
    /// <c>input_flood</c>, and the socket closes as a policy violation after the final statistics.</summary>
    [Fact]
    public async Task AFloodOfTurns_IsWarnedThenClosed()
    {
        using ClientWebSocket socket = await DuoLiveClient.ConnectAsync(_address);
        await DuoLiveClient.SendAsync(socket, new
        {
            session = new { model = "duo-v1-causal", modelPath = "release", portrait = Convert.ToBase64String(PngEncoder.Encode(new byte[48 * 80 * 3], 48, 80)),
                description = "A tiny test assistant." },
        });
        Assert.Equal("ready", (await DuoLiveClient.ReceiveJsonAsync(socket)).GetProperty("type").GetString());
        for (int i = 0; i < 12; i++)
        {
            await DuoLiveClient.SendAsync(socket, new { type = "text", text = $"turn number {i}" });
        }
        List<JsonElement> events = [];
        while (true)
        {
            (WebSocketMessageType type, byte[] data) = await DuoLiveClient.ReceiveAsync(socket);
            if (type == WebSocketMessageType.Close)
            {
                break;
            }
            if (type == WebSocketMessageType.Text)
            {
                events.Add(DuoLiveClient.Json(data));
            }
        }
        string[] kinds = [.. events.Select(e => e.GetProperty("type").GetString()!)];
        Assert.Contains(events, e => e.GetProperty("type").GetString() == "warning"
            && e.GetProperty("message").GetString()!.Contains("dropped", StringComparison.Ordinal));
        Assert.Contains(events, e => e.GetProperty("type").GetString() == "ended" && e.GetProperty("reason").GetString() == "input_flood");
        Assert.Equal("stats", kinds[^1]);
        Assert.Equal(WebSocketCloseStatus.PolicyViolation, socket.CloseStatus);
    }

    /// <summary>A client that upgrades and sends nothing gets the HTTP error shape after the open timeout, and the socket closes.</summary>
    [Fact]
    public async Task NoOpenMessage_IsRefusedAfterTheTimeout()
    {
        using ClientWebSocket socket = await DuoLiveClient.ConnectAsync(_address);
        JsonElement error = await DuoLiveClient.ReceiveJsonAsync(socket);
        Assert.Equal(("error", 400), (error.GetProperty("type").GetString(), error.GetProperty("status").GetInt32()));
        Assert.Contains("No open message", error.GetRawText(), StringComparison.Ordinal);
        (WebSocketMessageType type, byte[] _) = await DuoLiveClient.ReceiveAsync(socket);
        Assert.Equal(WebSocketMessageType.Close, type);
        Assert.Equal(WebSocketCloseStatus.PolicyViolation, socket.CloseStatus);
    }
}

/// <summary>A minimal client of the live Duo route for the tests.</summary>
internal static class DuoLiveClient
{
    private static readonly TimeSpan Timeout = TimeSpan.FromSeconds(120);
    private static readonly Stopwatch Clock = Stopwatch.StartNew();

    /// <summary>A chunk event, its binary payload and when the event arrived (ms on the test clock).</summary>
    public sealed record Chunk(JsonElement Header, byte[] Payload, double ArrivedMs);

    public static async Task<ClientWebSocket> ConnectAsync(Uri address)
    {
        ClientWebSocket socket = new();
        await socket.ConnectAsync(new Uri($"ws://{address.Authority}/v1/native/duo/ws"), new CancellationTokenSource(TimeSpan.FromSeconds(10)).Token);
        return socket;
    }

    public static async Task SendAsync(ClientWebSocket socket, object message) =>
        await socket.SendAsync(JsonSerializer.SerializeToUtf8Bytes(message, new JsonSerializerOptions(JsonSerializerDefaults.Web)),
            WebSocketMessageType.Text, true, CancellationToken.None);

    public static async Task<(WebSocketMessageType Type, byte[] Data)> ReceiveAsync(ClientWebSocket socket)
    {
        using CancellationTokenSource cts = new(Timeout);
        using MemoryStream message = new();
        byte[] buffer = new byte[64 * 1024];
        WebSocketReceiveResult result;
        do
        {
            result = await socket.ReceiveAsync(buffer, cts.Token);
            message.Write(buffer, 0, result.Count);
        }
        while (!result.EndOfMessage);
        return (result.MessageType, message.ToArray());
    }

    public static JsonElement Json(byte[] data) => JsonDocument.Parse(data).RootElement.Clone();

    public static async Task<JsonElement> ReceiveJsonAsync(ClientWebSocket socket)
    {
        (WebSocketMessageType type, byte[] data) = await ReceiveAsync(socket);
        Assert.Equal(WebSocketMessageType.Text, type);
        return Json(data);
    }

    /// <summary>The next <paramref name="count"/> chunk events with their payloads, skipping statistics and warnings.</summary>
    public static async Task<List<Chunk>> ReceiveChunksAsync(ClientWebSocket socket, int count)
    {
        List<Chunk> chunks = [];
        while (chunks.Count < count)
        {
            JsonElement message = await ReceiveJsonAsync(socket);
            string type = message.GetProperty("type").GetString()!;
            Assert.NotEqual("error", type);
            if (type != "chunk")
            {
                continue;
            }
            double arrived = Clock.Elapsed.TotalMilliseconds;
            (WebSocketMessageType kind, byte[] payload) = await ReceiveAsync(socket);
            Assert.Equal(WebSocketMessageType.Binary, kind);
            chunks.Add(new Chunk(message, payload, arrived));
        }
        return chunks;
    }

    public static async Task WaitForAsync(Func<Task<bool>> condition)
    {
        Stopwatch clock = Stopwatch.StartNew();
        while (!await condition())
        {
            Assert.True(clock.Elapsed < Timeout, "timed out");
            await Task.Delay(100);
        }
    }
}
