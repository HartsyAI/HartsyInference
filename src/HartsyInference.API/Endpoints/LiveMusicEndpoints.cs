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
/// applies from the acknowledgement's <c>frame</c>, or the one after if a frame was being made; the frames already sent stay as they are.
/// Binary messages are ignored.</para>
/// <para><b>End.</b> On <c>close</c> the frames already made are sent, then the final stats and a normal close. If the stream fails, or the
/// engine releases the model under it, the frames made so far are sent, then an error event, the final stats and a close with
/// <c>InternalServerError</c> or <c>EndpointUnavailable</c>.</para>
/// <para><b>Pacing.</b> The server runs at most <c>leadFrames</c> ahead of playback, counted from the ready message, so a change is heard about
/// that many frames later. A device that cannot keep up sends frames as fast as it makes them, and the stats count the frames that came late.
/// Only the open runs in the long-running queue; the stream holds the model, not a queue slot, until it closes. One stream is open at a
/// time, as each one keeps its own state on the device and two already halve the speed; a second open is refused with an error.</para>
/// </remarks>
public static class LiveMusicEndpoints
{
    private const string Route = "/v1/native/live-music/ws";

    /// <summary>Frames between statistics events (5 s at 40 ms frames).</summary>
    private const int StatsEveryFrames = 125;

    /// <summary>Streams open at once.</summary>
    private const int MaxStreams = 1;

    /// <summary>How long the last messages of a stream may take to go out.</summary>
    private static readonly TimeSpan DrainTimeout = TimeSpan.FromSeconds(10);

    private static int _open;

    /// <summary>Maps <c>/v1/native/live-music/ws</c>.</summary>
    public static void MapLiveMusicEndpoints(this WebApplication app)
    {
        app.MapGet(Route, async (HttpContext ctx, IInferenceEngine engine,
            [FromKeyedServices(QueueKeys.LongRunning)] InferenceQueue queue) =>
        {
            if (!ctx.WebSockets.IsWebSocketRequest)
            {
                await HartsyInferenceServiceExtensions.WriteErrorAsync(ctx, StatusCodes.Status400BadRequest,
                    "This route is a WebSocket: connect with ws:// or wss:// and send the open message first.", "invalid_request_error");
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

        /// <summary>Why the generator stopped by itself, before anyone asked it to; set before it completes the outbox.</summary>
        public Exception? Failure;
    }

    private static async Task ServeAsync(WebSocket socket, HttpContext ctx, IInferenceEngine engine, InferenceQueue queue)
    {
        CancellationToken aborted = ctx.RequestAborted;
        JsonSerializerOptions json = SseHelpers.ResolveJsonOptions(ctx);
        ILiveMusicSession? session = null;
        WebSocketCloseStatus status = WebSocketCloseStatus.NormalClosure;
        Counters counters = new();
        bool counted = false;
        try
        {
            NativeLiveMusicOpenRequest open = await ReadOpenAsync(socket, json, aborted);
            bool pcm16 = ParseFormat(open.Format);
            ModelSpec spec = ModelResolver.Resolve(open.Model, open.ModelPath, Modality.LiveMusic);
            counted = true;
            if (Interlocked.Increment(ref _open) > MaxStreams)
            {
                throw new InvalidOperationException("A live music stream is already open on this server; close it first.");
            }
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

            // Only the generator is stopped by a token. The sender drains the outbox until the generator completes it, and the reader
            // has its own token: cancelling a pending send or read aborts the socket, which would lose the last messages.
            using CancellationTokenSource work = CancellationTokenSource.CreateLinkedTokenSource(aborted);
            using CancellationTokenSource listen = CancellationTokenSource.CreateLinkedTokenSource(aborted);
            using CancellationTokenSource sending = CancellationTokenSource.CreateLinkedTokenSource(aborted);
            Channel<Outgoing> outbox = Channel.CreateBounded<Outgoing>(new BoundedChannelOptions(64) { SingleReader = true });
            Task send = SendAsync(socket, json, outbox.Reader, sending.Token);
            Task generate = Task.Run(() => GenerateAsync(session, open.LeadFrames, pcm16, outbox.Writer, counters, work.Token), work.Token);
            Task receive = ReceiveAsync(socket, session, outbox.Writer, listen.Token);
            Task first = await Task.WhenAny(receive, generate, send);
            await work.CancelAsync();
            await Settle(generate);
            // A client that stopped reading would hold the last sends forever; past this wait they are cut off.
            Task drained = Settle(send);
            if (await Task.WhenAny(drained, Task.Delay(DrainTimeout)) != drained)
            {
                await sending.CancelAsync();
                await Settle(send);
            }
            // Read from the generator, not from which task ended first: completing the outbox can end the sender before the
            // generator's own task is marked done.
            if (first != receive && !aborted.IsCancellationRequested && counters.Failure is { } failure)
            {
                // The generator stopped by itself: a failure, or the engine released the model (a closed lease or a cancelled gate).
                bool released = failure is ObjectDisposedException or OperationCanceledException;
                string message = released ? "The stream was closed: the engine released the model." : failure.Message;
                Logs.Warning($"[LiveMusic] A stream ended with an error: {message}");
                await SendLastAsync(socket, json, new { type = "error", message });
                status = released ? WebSocketCloseStatus.EndpointUnavailable : WebSocketCloseStatus.InternalServerError;
            }
            Release();
            await SendLastAsync(socket, json, new { type = "stats", final = true, stats = Stats(counters, frameMs) });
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
            await SendLastAsync(socket, json, new { type = "error", message = ex.Message });
            status = WebSocketCloseStatus.InternalServerError;
        }
        catch (WebSocketException)
        {
            // The connection dropped.
        }
        finally
        {
            Release();
            await WebSocketMessaging.CloseAsync(socket, status, "stream ended");
        }

        // Frees the model and the stream's place before the close goes out, so a client may open the next stream as soon as it sees it.
        void Release()
        {
            session?.Dispose();
            session = null;
            if (counted)
            {
                counted = false;
                Interlocked.Decrement(ref _open);
            }
        }
    }

    private static async Task SendLastAsync(WebSocket socket, JsonSerializerOptions json, object message)
    {
        using CancellationTokenSource timeout = new(DrainTimeout);
        await WebSocketMessaging.Swallow(WebSocketMessaging.SendJsonAsync(socket, json, message, timeout.Token));
    }

    /// <summary>Waits for <paramref name="task"/> to end, whatever its outcome.</summary>
    private static Task Settle(Task task) =>
        task.ContinueWith(static _ => { }, CancellationToken.None, TaskContinuationOptions.ExecuteSynchronously, TaskScheduler.Default);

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
        catch (Exception ex) when (!ct.IsCancellationRequested)
        {
            // A closed lease (ObjectDisposedException) or a cancelled device gate means the engine released the model.
            counters.Failure = ex;
            throw;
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
                // Waits for room, so a slow reader does not lose an acknowledgement; once the stream has stopped the outbox is complete.
                if (reply is not null && !await TryReplyAsync(outbox, reply, ct))
                {
                    return;
                }
            }
        }
    }

    private static async Task<bool> TryReplyAsync(ChannelWriter<Outgoing> outbox, object reply, CancellationToken ct)
    {
        try
        {
            await outbox.WriteAsync(new Outgoing(null, reply), ct);
            return true;
        }
        catch (ChannelClosedException)
        {
            return false;
        }
    }

    /// <summary>Applies <c>{"type":"style","prompt":...}</c> or <c>{"type":"style","tokens":[...]}</c>. The frame is read after the change,
    /// since a text style takes MusicCoCa some frames to embed.</summary>
    internal static object ApplyStyle(ILiveMusicSession session, JsonElement message)
    {
        if (message.TryGetProperty("tokens", out JsonElement tokens) && tokens.ValueKind == JsonValueKind.Array)
        {
            int[] values = [.. tokens.EnumerateArray().Select(t => t.GetInt32())];
            session.SetStyleTokens(values);
            return new { type = "style", frame = session.FramesGenerated, tokens = values };
        }
        string? prompt = message.TryGetProperty("prompt", out JsonElement p) && p.ValueKind == JsonValueKind.String ? p.GetString() : null;
        if (string.IsNullOrWhiteSpace(prompt))
        {
            session.SetStyleTokens(null);
            return new { type = "style", frame = session.FramesGenerated, tokens = Array.Empty<int>() };
        }
        IReadOnlyList<int> set = session.SetStyle(prompt);
        return new { type = "style", frame = session.FramesGenerated, prompt, tokens = set };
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
                short sample = (short)Math.Clamp((int)MathF.Round(frame[i] * 32767f), -32768, 32767);
                BinaryPrimitives.WriteInt16LittleEndian(bytes.AsSpan(i * 2, 2), sample);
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
