using System.Buffers.Binary;
using System.Diagnostics;
using System.Net.WebSockets;
using System.Text.Json;
using System.Threading.Channels;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Runtime;
using HartsyInference.Engine;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Registry;
using HartsyInference.Engine.Services;
using Microsoft.AspNetCore.Mvc;
using Microsoft.Extensions.DependencyInjection;

namespace HartsyInference.API.Endpoints;

/// <summary>The live music route: <c>GET /v1/native/live-music/ws</c> upgrades to a WebSocket that streams music and takes style changes
/// while it plays.</summary>
/// <remarks>
/// <para><b>Protocol.</b> The client's first message is text, a <see cref="NativeLiveMusicOpenRequest"/> as JSON. The server opens the model
/// through the long-running queue and replies <c>{"type":"ready","sampleRate":48000,"channels":2,"frameSamples":1920,"frameMs":40,
/// "leadFrames":4,"format":"pcm16"}</c>. From then on it sends one binary message per frame (interleaved samples, <c>frameSamples ·
/// channels</c> of them) and text events: <c>{"type":"style","frame":n,"tokens":[...]}</c> when a style change is taken,
/// <c>{"type":"stats",...}</c> every few seconds and at the end, and <c>{"type":"error","message":"..."}</c>.</para>
/// <para><b>Control.</b> The client sends text: <c>{"type":"style","prompt":"a jazz piano trio"}</c> or <c>{"type":"style","tokens":[...]}</c>
/// (an empty prompt and no tokens mask the style), <c>{"type":"sampling","temperature":1.0,"topK":30}</c>, and <c>{"type":"close"}</c>. A change
/// lands at the first frame that starts after it; the frames already sent stay as they are. Binary messages are ignored.</para>
/// <para><b>Pacing.</b> The server runs at most <c>leadFrames</c> ahead of playback, counted from the ready message, so a change is heard about
/// that many frames later. A device that cannot keep up sends frames as fast as it makes them, and the stats count the frames that came late.
/// Only the open runs in the long-running queue; the stream holds the model, not a queue slot, until it closes.</para></remarks>
public static class LiveMusicEndpoints
{
    private const string Route = "/v1/native/live-music/ws";

    /// <summary>Frames between statistics events (5 s at 40 ms frames).</summary>
    private const int StatsEveryFrames = 125;

    /// <summary>Maps <c>/v1/native/live-music/ws</c>.</summary>
    public static void MapLiveMusicEndpoints(this WebApplication app)
    {
        app.MapGet(Route, async (HttpContext ctx, IInferenceEngine engine, [FromKeyedServices(QueueKeys.LongRunning)] InferenceQueue queue) =>
        {
            if (!ctx.WebSockets.IsWebSocketRequest)
            {
                await HartsyInferenceServiceExtensions.WriteErrorAsync(
                    ctx, StatusCodes.Status400BadRequest, "This route is a WebSocket: connect with ws:// or wss:// and send the open message first.", "invalid_request_error");
                return;
            }
            using WebSocket socket = await ctx.WebSockets.AcceptWebSocketAsync();
            await ServeAsync(socket, ctx, engine, queue);
        });
    }

    /// <summary>One outgoing message: binary audio or a JSON event. One sender drains them, since a socket takes one send at a time.</summary>
    private readonly record struct Outgoing(byte[]? Audio, object? Event);

    private sealed class Counters
    {
        public long Frames;
        public long Late;
        public double ComputeSeconds;
    }

    private static async Task ServeAsync(WebSocket socket, HttpContext ctx, IInferenceEngine engine, InferenceQueue queue)
    {
        CancellationToken aborted = ctx.RequestAborted;
        JsonSerializerOptions json = SseHelpers.ResolveJsonOptions(ctx);
        ILiveMusicSession? session = null;
        WebSocketCloseStatus status = WebSocketCloseStatus.NormalClosure;
        Counters counters = new();
        try
        {
            NativeLiveMusicOpenRequest open = await ReadOpenAsync(socket, json, aborted);
            bool pcm16 = ParseFormat(open.Format);
            ModelSpec spec = ModelResolver.Resolve(open.Model, open.ModelPath, Modality.LiveMusic);
            session = await queue.EnqueueAsync(() => engine.LiveMusic.OpenAsync(spec, open.Request, aborted), aborted);
            double frameMs = session.FrameSamples * 1000.0 / session.SampleRate;
            await WebSocketMessaging.SendJsonAsync(socket, json, new
            {
                type = "ready",
                sampleRate = session.SampleRate,
                channels = session.Channels,
                frameSamples = session.FrameSamples,
                frameMs,
                leadFrames = open.LeadFrames,
                format = pcm16 ? "pcm16" : "f32",
            }, aborted);

            // The reader has its own token: cancelling a pending read aborts the socket, which would lose the last messages.
            using CancellationTokenSource work = CancellationTokenSource.CreateLinkedTokenSource(aborted);
            using CancellationTokenSource listen = CancellationTokenSource.CreateLinkedTokenSource(aborted);
            Channel<Outgoing> outbox = Channel.CreateBounded<Outgoing>(new BoundedChannelOptions(64) { SingleReader = true });
            Task send = SendAsync(socket, json, outbox.Reader, work.Token);
            Task generate = Task.Factory.StartNew(() => GenerateAsync(session, open.LeadFrames, pcm16, outbox.Writer, counters, work.Token),
                work.Token, TaskCreationOptions.LongRunning, TaskScheduler.Default).Unwrap();
            Task receive = ReceiveAsync(socket, session, outbox.Writer, listen.Token);
            Task first = await Task.WhenAny(receive, generate, send);
            if (first == generate)
            {
                // The generator completed the outbox; the frames it made before it stopped still go out, then the error.
                await WebSocketMessaging.Swallow(send);
            }
            await work.CancelAsync();
            Exception? failure = first != receive && first.IsFaulted ? first.Exception!.GetBaseException() : null;
            await WebSocketMessaging.Swallow(generate);
            await WebSocketMessaging.Swallow(send);
            if (failure is not null && failure is not (WebSocketException or OperationCanceledException or ObjectDisposedException))
            {
                Logs.Warning($"[LiveMusic] A stream ended with an error: {failure.Message}");
                await WebSocketMessaging.SendJsonAsync(socket, json, new { type = "error", message = failure.Message }, CancellationToken.None);
                status = WebSocketCloseStatus.InternalServerError;
            }
            await WebSocketMessaging.SendJsonAsync(socket, json, new { type = "stats", final = true, stats = Stats(counters, frameMs) },
                CancellationToken.None);
            if (first != receive)
            {
                await WebSocketMessaging.CloseOutputAsync(socket, status, "stream ended");
                // Give the client a moment to answer with its own close frame; after that the read is cancelled.
                if (await Task.WhenAny(receive, Task.Delay(TimeSpan.FromSeconds(5))) != receive)
                {
                    await listen.CancelAsync();
                }
            }
            await WebSocketMessaging.Swallow(receive);
        }
        catch (OperationCanceledException)
        {
            // The client went away or the server is stopping.
        }
        catch (Exception ex) when (ex is not WebSocketException)
        {
            Logs.Warning($"[LiveMusic] A stream ended with an error: {ex.Message}");
            await WebSocketMessaging.SendJsonAsync(socket, json, new { type = "error", message = ex.Message }, CancellationToken.None);
            status = WebSocketCloseStatus.InternalServerError;
        }
        catch (WebSocketException)
        {
            // The connection dropped.
        }
        finally
        {
            session?.Dispose();
            await WebSocketMessaging.CloseAsync(socket, status, "stream ended");
        }
    }

    private static async Task<NativeLiveMusicOpenRequest> ReadOpenAsync(WebSocket socket, JsonSerializerOptions json, CancellationToken ct)
    {
        (WebSocketMessageType type, byte[] data) = await WebSocketMessaging.ReadMessageAsync(socket, 1024 * 1024, "The open message", ct)
            ?? throw new OperationCanceledException("The client closed the socket before opening a stream.");
        if (type != WebSocketMessageType.Text)
        {
            throw new InvalidOperationException("The first message must be text: the JSON open request.");
        }
        NativeLiveMusicOpenRequest open = JsonSerializer.Deserialize<NativeLiveMusicOpenRequest>(data, json)
            ?? throw new InvalidOperationException("The open request is empty.");
        if (open.LeadFrames is < 1 or > 50)
        {
            throw new ArgumentOutOfRangeException(nameof(open), "leadFrames is 1 to 50.");
        }
        return open;
    }

    private static bool ParseFormat(string? format) => (format ?? "pcm16").ToLowerInvariant() switch
    {
        "pcm16" => true,
        "f32" => false,
        _ => throw new ArgumentException("format is pcm16 or f32."),
    };

    /// <summary>Makes frames no more than <paramref name="lead"/> ahead of playback, which starts when the stream does.</summary>
    private static async Task GenerateAsync(ILiveMusicSession session, int lead, bool pcm16, ChannelWriter<Outgoing> outbox, Counters counters,
        CancellationToken ct)
    {
        int perFrame = session.FrameSamples * session.Channels;
        double frameMs = session.FrameSamples * 1000.0 / session.SampleRate;
        PacedClock clock = new((long)(frameMs * 1_000_000), lead);
        Stopwatch elapsed = Stopwatch.StartNew();
        clock.Start(0);
        float[] frame = new float[perFrame];
        try
        {
            await RunFramesAsync(session, lead, pcm16, outbox, counters, clock, elapsed, frame, frameMs, ct);
        }
        finally
        {
            outbox.TryComplete();
        }
    }

    private static async Task RunFramesAsync(ILiveMusicSession session, int lead, bool pcm16, ChannelWriter<Outgoing> outbox,
        Counters counters, PacedClock clock, Stopwatch elapsed, float[] frame, double frameMs, CancellationToken ct)
    {
        for (long f = 0; !ct.IsCancellationRequested; f++)
        {
            long waitNs = clock.SlotNs(f - lead) - (elapsed.Elapsed.Ticks * 100);
            if (waitNs > 1_000_000)
            {
                await Task.Delay(TimeSpan.FromTicks(waitNs / 100), ct);
            }
            long startTicks = elapsed.Elapsed.Ticks;
            session.Generate(1, frame);
            long endTicks = elapsed.Elapsed.Ticks;
            Interlocked.Increment(ref counters.Frames);
            lock (counters)
            {
                counters.ComputeSeconds += (endTicks - startTicks) / (double)TimeSpan.TicksPerSecond;
            }
            if (endTicks * 100 > clock.SlotNs(f))
            {
                Interlocked.Increment(ref counters.Late);
            }
            await outbox.WriteAsync(new Outgoing(Encode(frame, pcm16), null), ct);
            if (f > 0 && f % StatsEveryFrames == 0)
            {
                await outbox.WriteAsync(new Outgoing(null, new { type = "stats", stats = Stats(counters, frameMs) }), ct);
            }
        }
    }

    /// <summary>Client control messages to the stream; returns when the client closes.</summary>
    private static async Task ReceiveAsync(WebSocket socket, ILiveMusicSession session, ChannelWriter<Outgoing> outbox, CancellationToken ct)
    {
        while (!ct.IsCancellationRequested && socket.State == WebSocketState.Open)
        {
            (WebSocketMessageType Type, byte[] Data)? message = await WebSocketMessaging.ReadMessageAsync(socket, 64 * 1024, "A control message", ct);
            if (message is not { } m)
            {
                return;
            }
            if (m.Type != WebSocketMessageType.Text)
            {
                continue;
            }
            string? kind = WebSocketMessaging.MessageType(m.Data, out JsonDocument? doc);
            using (doc)
            {
                if (kind == "close")
                {
                    return;
                }
                object? reply = null;
                try
                {
                    reply = kind switch
                    {
                        "style" => await Task.Run(() => ApplyStyle(session, doc!.RootElement), ct),
                        "sampling" => ApplySampling(session, doc!.RootElement),
                        _ => null,
                    };
                }
                catch (Exception ex) when (ex is ArgumentException or NotSupportedException or InvalidOperationException or JsonException
                    or FormatException)
                {
                    reply = new { type = "error", message = ex.Message };
                }
                // Never waits: once the stream stops nobody drains the outbox, and an acknowledgement is not worth a hang.
                if (reply is not null)
                {
                    outbox.TryWrite(new Outgoing(null, reply));
                }
            }
        }
    }

    /// <summary>Applies <c>{"type":"style","prompt":...}</c> or <c>{"type":"style","tokens":[...]}</c>.</summary>
    internal static object ApplyStyle(ILiveMusicSession session, JsonElement message)
    {
        long frame = session.FramesGenerated;
        if (message.TryGetProperty("tokens", out JsonElement tokens) && tokens.ValueKind == JsonValueKind.Array)
        {
            int[] values = [.. tokens.EnumerateArray().Select(t => t.GetInt32())];
            session.SetStyleTokens(values);
            return new { type = "style", frame, tokens = values };
        }
        string? prompt = message.TryGetProperty("prompt", out JsonElement p) && p.ValueKind == JsonValueKind.String ? p.GetString() : null;
        if (string.IsNullOrWhiteSpace(prompt))
        {
            session.SetStyleTokens(null);
            return new { type = "style", frame, tokens = Array.Empty<int>() };
        }
        IReadOnlyList<int> set = session.SetStyle(prompt);
        return new { type = "style", frame, prompt, tokens = set };
    }

    /// <summary>Applies <c>{"type":"sampling","temperature":t,"topK":k}</c>.</summary>
    internal static object ApplySampling(ILiveMusicSession session, JsonElement message)
    {
        float temperature = message.TryGetProperty("temperature", out JsonElement t) ? t.GetSingle()
            : throw new ArgumentException("A sampling change needs temperature and topK.");
        int topK = message.TryGetProperty("topK", out JsonElement k) ? k.GetInt32()
            : throw new ArgumentException("A sampling change needs temperature and topK.");
        session.SetSampling(temperature, topK);
        return new { type = "sampling", frame = session.FramesGenerated, temperature, topK };
    }

    private static async Task SendAsync(WebSocket socket, JsonSerializerOptions json, ChannelReader<Outgoing> outbox, CancellationToken ct)
    {
        await foreach (Outgoing item in outbox.ReadAllAsync(ct))
        {
            if (item.Audio is not null)
            {
                await socket.SendAsync(item.Audio, WebSocketMessageType.Binary, true, ct);
            }
            else if (item.Event is not null)
            {
                await WebSocketMessaging.SendJsonAsync(socket, json, item.Event, ct);
            }
        }
    }

    private static byte[] Encode(ReadOnlySpan<float> frame, bool pcm16)
    {
        byte[] bytes = new byte[frame.Length * (pcm16 ? 2 : 4)];
        for (int i = 0; i < frame.Length; i++)
        {
            if (pcm16)
            {
                BinaryPrimitives.WriteInt16LittleEndian(bytes.AsSpan(i * 2, 2), (short)Math.Clamp((int)MathF.Round(frame[i] * 32767f), -32768, 32767));
            }
            else
            {
                BinaryPrimitives.WriteSingleLittleEndian(bytes.AsSpan(i * 4, 4), frame[i]);
            }
        }
        return bytes;
    }

    private static object Stats(Counters counters, double frameMs)
    {
        long frames = Interlocked.Read(ref counters.Frames);
        double compute;
        lock (counters)
        {
            compute = counters.ComputeSeconds;
        }
        double msPerFrame = frames == 0 ? 0 : compute * 1000 / frames;
        return new { frames, late = Interlocked.Read(ref counters.Late), msPerFrame, realTimeFactor = msPerFrame / frameMs };
    }
}
