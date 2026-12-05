using System.Buffers.Binary;
using System.Diagnostics;
using System.Net.WebSockets;
using System.Text.Json;
using HartsyInference.Core.Logging;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Engine;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Features.DuoConversation;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using Microsoft.Extensions.DependencyInjection;

namespace HartsyInference.API.Endpoints;

/// <summary>The live Duo route: <c>GET /v1/native/duo/ws</c> upgrades to a WebSocket that runs a conversation continuously (see
/// <see cref="DuoLiveSession"/>).</summary>
/// <remarks>
/// <para><b>Open.</b> The client's first message is text, a <see cref="NativeDuoLiveOpenRequest"/>: <c>session</c> is the body of
/// <c>POST /v1/native/duo/sessions</c> and is checked the same way (every path under the models root, the same limits, the same session cap,
/// opened through the long-running queue). A refusal is sent as <c>{"type":"error","status":N,"error":{...}}</c>, the body the HTTP route would
/// answer, and the socket closes. Then the server sends <c>{"type":"ready",...}</c> with the clock, the formats and the real-time flag.</para>
/// <para><b>Client to server.</b> Binary messages are microphone audio, 16 kHz mono PCM in the open's format, any length. Text messages:
/// <c>{"type":"text","text":"..."}</c> a typed turn; <c>{"type":"turn_end"}</c> ends the spoken turn (with <c>turns: client</c>, or to cut one
/// early); <c>{"type":"video_frame",...}</c> a camera frame, counted and not used (the Intent sees the open's still); <c>{"type":"end"}</c> ends
/// the conversation and publishes the last block; <c>{"type":"close"}</c> or closing the socket stops it at once.</para>
/// <para><b>Server to client.</b> Per output, a text <c>{"type":"chunk",...}</c> (decision, texts, the A/V <c>clock</c>, <c>timings</c>,
/// <c>pacing</c>, and the byte lengths of what follows) and then exactly one binary message: the frames (<c>frameBytes</c> each, PNG or raw RGB)
/// followed by the audio (<c>audioBytes</c>, interleaved stereo at 32 kHz). <c>{"type":"stats",...}</c> every 8 chunks and at the end (cadence,
/// real-time factor, per-stage latency histograms, the real-time flag), <c>{"type":"warning","message":...}</c> for a dropped or refused turn or
/// microphone audio dropped for running ahead of real time, <c>{"type":"ended","reason":...}</c> when the conversation ends, and
/// <c>{"type":"error",...}</c>.</para>
/// <para><b>Lifetime.</b> The conversation is held for the socket's life and counts against the Duo session cap; each push and pull takes a
/// long-running slot, as the HTTP routes do. A client that disconnects cancels the pull in flight between denoise steps, and the conversation is
/// released on every way out.</para></remarks>
internal static class DuoLiveEndpoints
{
    private const string Route = "/v1/native/duo/ws";
    /// <summary>The open message's limit when the server reports no request body limit: Kestrel's default, which the HTTP open is held to.</summary>
    private const long DefaultOpenBytes = 30_000_000;

    private const long MaxMessageBytes = 8L << 20;
    private const int StatsEveryChunks = 8;

    /// <summary>Longest one output may take to write before the client is taken as gone.</summary>
    private static readonly TimeSpan SendTimeout = TimeSpan.FromSeconds(60);

    public static void MapDuoLiveEndpoints(this WebApplication app)
    {
        // The server's input caps are checked once, at startup: a bad value is a configuration error, not something to refuse each client for.
        HartsyInferenceServerOptions server = app.Services.GetRequiredService<HartsyInferenceServerOptions>();
        try
        {
            Wire.Caps(new DuoLiveOptions(), server).Validate();
            if (!(server.DuoLiveOpenTimeoutSeconds is > 0 and <= 600))
            {
                throw new ArgumentOutOfRangeException(nameof(server.DuoLiveOpenTimeoutSeconds), server.DuoLiveOpenTimeoutSeconds, "must be more than 0 and at most 600.");
            }
        }
        catch (ArgumentOutOfRangeException ex)
        {
            throw new InvalidOperationException($"HartsyInference:DuoLive settings are out of range: {ex.Message}", ex);
        }

        app.MapGet(Route, async (HttpContext ctx, IInferenceEngine engine, DuoSessionRegistry registry, HartsyInferenceServerOptions options,
            [FromKeyedServices(QueueKeys.LongRunning)] InferenceQueue queue) =>
        {
            if (!ctx.WebSockets.IsWebSocketRequest)
            {
                await HartsyInferenceServiceExtensions.WriteErrorAsync(ctx, StatusCodes.Status400BadRequest,
                    "This route is a WebSocket: connect with ws:// or wss:// and send the open message first.", "invalid_request_error");
                return;
            }
            // The open message carries the HTTP open's body, so it is held to the same limit.
            long openBytes = ctx.Features.Get<Microsoft.AspNetCore.Http.Features.IHttpMaxRequestBodySizeFeature>()?.MaxRequestBodySize
                ?? DefaultOpenBytes;
            using WebSocket socket = await ctx.WebSockets.AcceptWebSocketAsync();
            await ServeAsync(socket, ctx, engine, registry, queue, options, openBytes);
        });
    }

    private static async Task ServeAsync(WebSocket socket, HttpContext ctx, IInferenceEngine engine, DuoSessionRegistry registry, InferenceQueue queue,
        HartsyInferenceServerOptions options, long openBytes)
    {
        CancellationToken aborted = ctx.RequestAborted;
        JsonSerializerOptions json = SseHelpers.ResolveJsonOptions(ctx);
        DuoConversationSession? session = null;
        DuoLiveSession? live = null;
        bool reserved = false;
        WebSocketCloseStatus status = WebSocketCloseStatus.NormalClosure;
        // A cancelled send or receive aborts the socket, so tokens only end waits: sends run on their own timeout, and the loops are stopped
        // through `done`, which never cancels a write in flight.
        using CancellationTokenSource done = CancellationTokenSource.CreateLinkedTokenSource(aborted);
        using CancellationTokenSource noticing = CancellationTokenSource.CreateLinkedTokenSource(done.Token);
        using SemaphoreSlim sending = new(1, 1);
        Task? receive = null, send = null, notices = null;
        try
        {
            // The open message must come within the timeout. The read is not cancelled when it does not (that would abort the socket before
            // the refusal is sent): the refusal goes out, the socket closes, and a client that does not answer is aborted.
            TimeSpan openTimeout = TimeSpan.FromSeconds(options.DuoLiveOpenTimeoutSeconds);
            Task<(WebSocketMessageType Type, byte[] Data)?> reading =
                WebSocketMessaging.ReadMessageAsync(socket, openBytes, "The open message (including the portrait)", aborted);
            if (await Task.WhenAny(reading, Task.Delay(openTimeout, aborted)) != reading)
            {
                status = Refused(await WebSocketMessaging.SendResultAsync(socket, json, HartsyInferenceServiceExtensions.Problem(
                    StatusCodes.Status400BadRequest, $"No open message arrived within {openTimeout.TotalSeconds:F0} s of the upgrade.",
                    "invalid_request_error"), ctx.RequestServices));
                await WebSocketMessaging.CloseOutputAsync(socket, status, "no open message");
                if (await Task.WhenAny(reading, Task.Delay(TimeSpan.FromSeconds(5), CancellationToken.None)) != reading)
                {
                    socket.Abort();
                }
                await Observe(reading);
                return;
            }
            if (await reading is not { } first)
            {
                return;
            }
            if (first.Type != WebSocketMessageType.Text)
            {
                throw new ArgumentException("The first message must be text: the JSON open request.");
            }
            NativeDuoLiveOpenRequest open;
            try
            {
                open = JsonSerializer.Deserialize<NativeDuoLiveOpenRequest>(first.Data, json)
                    ?? throw new ArgumentException("The open request is empty.");
            }
            catch (JsonException ex)
            {
                throw new ArgumentException($"The open request is not valid JSON for this route: {ex.Message}", ex);
            }
            Wire wire = Wire.From(open, options);
            if (DuoConversationGate.Confine(open.Session) is { } refused)
            {
                status = Refused(await WebSocketMessaging.SendResultAsync(socket, json, refused, ctx.RequestServices));
                return;
            }
            if (!registry.TryBeginOpen())
            {
                status = Refused(await WebSocketMessaging.SendResultAsync(socket, json, HartsyInferenceServiceExtensions.Problem(
                    StatusCodes.Status429TooManyRequests, $"{registry.MaxSessions} Duo conversation(s) are open, the most this server holds; close one first.",
                    "rate_limit_error"), ctx.RequestServices));
                return;
            }
            reserved = true;
            DuoConversationRequest request = DuoEndpoints.ToRequest(open.Session);
            session = await queue.EnqueueAsync(() => engine.DuoConversations.OpenAsync(request, aborted), aborted);
            // The conversation was admitted at the open (the cap and the queue's depth): its calls wait their turn for a slot rather than be
            // refused by a queue other clients filled, which would end a running conversation.
            live = new DuoLiveSession(session, wire.Options,
                (call, cancel) => queue.EnqueueAdmittedAsync(() => Task.Run(() =>
                {
                    call();
                    return true;
                }, cancel), cancel));
            live.Start();
            await WebSocketMessaging.SendJsonAsync(socket, json, new
            {
                type = "ready",
                chunkMs = DuoChunkTimings.ChunkMilliseconds,
                fps = ModelAssets.Duo.DuoCodecSpec.Fps,
                sampleRate = ModelAssets.Duo.DuoCodecSpec.SampleRate,
                channels = 2,
                inputSampleRate = IDuoUserSpeechTranscriber.SampleRate,
                audioFormat = wire.Pcm16 ? "pcm16" : "f32",
                imageFormat = wire.Png ? "png" : "rgb",
                leadChunks = wire.Options.LeadChunks,
                maxAheadChunks = wire.Options.MaxAheadChunks,
                turns = wire.Options.Turns == DuoLiveTurnMode.Vad ? "vad" : "client",
                hearsSpeech = live.HearsSpeech,
                camera = "ignored: the Intent sees the open request's userImage (or mid-grey) for every chunk",
                realTime = live.RealTime(),
                memoryPlan = session.MemoryPlan.Describe(),
            }, CancellationToken.None);

            receive = ReceiveAsync(socket, live, wire, json, sending, done.Token);
            send = SendAsync(socket, live, wire, json, sending, done.Token);
            notices = NoticesAsync(socket, live, json, sending, noticing.Token);
            Task ended = await Task.WhenAny(receive, send);
            if (ended == receive)
            {
                // The client went away, closed, or sent a message past the limit: stop the conversation now.
                Exception? overLimit = receive.IsFaulted ? receive.Exception!.GetBaseException() : null;
                await done.CancelAsync();
                await live.DisposeAsync();
                await WebSocketMessaging.Swallow(send);
                await WebSocketMessaging.Swallow(notices);
                if (overLimit is ArgumentException)
                {
                    Logs.Warning($"[DuoLive] A client message was refused: {overLimit.Message}");
                    status = Refused(await Locked(sending, () => WebSocketMessaging.SendResultAsync(socket, json, DuoEndpoints.Map(overLimit),
                        ctx.RequestServices)));
                }
            }
            else
            {
                await noticing.CancelAsync();
                await WebSocketMessaging.Swallow(notices);
                Exception? failure = send.IsFaulted ? send.Exception!.GetBaseException() : null;
                if (failure is not null && failure is not (WebSocketException or OperationCanceledException or ObjectDisposedException))
                {
                    Logs.Warning($"[DuoLive] A conversation ended with an error: {failure.Message}");
                    status = Refused(await Locked(sending, () => WebSocketMessaging.SendResultAsync(socket, json, DuoEndpoints.Map(failure),
                        ctx.RequestServices)));
                }
                else if (live.Stats().EndReason == "input_flood")
                {
                    status = WebSocketCloseStatus.PolicyViolation;
                }
            }
            await Locked(sending, async () =>
            {
                await WebSocketMessaging.SendJsonAsync(socket, json, new { type = "stats", final = true, stats = live.Stats() }, CancellationToken.None);
                return 0;
            });
            if (ended != receive)
            {
                await Locked(sending, async () =>
                {
                    await WebSocketMessaging.CloseOutputAsync(socket, status, "conversation ended");
                    return 0;
                });
                // Give the client a moment to answer with its own close frame; after that the read is cancelled (the output is already
                // closed, so nothing is lost).
                if (await Task.WhenAny(receive, Task.Delay(TimeSpan.FromSeconds(5), CancellationToken.None)) != receive)
                {
                    await done.CancelAsync();
                }
                await WebSocketMessaging.Swallow(receive);
            }
        }
        catch (OperationCanceledException)
        {
            // The client went away or the server is stopping.
        }
        catch (WebSocketException)
        {
            // The connection dropped.
        }
        catch (Exception ex)
        {
            Logs.Warning($"[DuoLive] A conversation could not start or stopped: {ex.Message}");
            status = Refused(await Locked(sending, () => WebSocketMessaging.SendResultAsync(socket, json, DuoEndpoints.Map(ex), ctx.RequestServices)));
        }
        finally
        {
            // Every way out: stop the loops, release the conversation (inside the device slots, by its own Dispose), then the cap.
            await done.CancelAsync();
            await Observe(receive);
            await Observe(send);
            await Observe(notices);
            if (live is not null)
            {
                await live.DisposeAsync();
            }
            if (session is not null)
            {
                await Task.Run(session.Dispose);
            }
            if (reserved)
            {
                registry.EndOpen();
            }
            await WebSocketMessaging.CloseAsync(socket, status, "conversation ended");
        }
    }

    /// <summary>Waits for a loop that may still run and ignores how it ended: by now its result has been handled or no longer matters.</summary>
    private static async Task Observe(Task? task)
    {
        if (task is null)
        {
            return;
        }
        try
        {
            await task;
        }
        // Any ending: the loop's own failure was reported where it was seen.
        catch (Exception)
        {
        }
    }

    /// <summary>Runs one send (or a group that must not be split) while holding the socket's send lock.</summary>
    private static async Task<T> Locked<T>(SemaphoreSlim sending, Func<Task<T>> send)
    {
        await sending.WaitAsync();
        try
        {
            return await send();
        }
        finally
        {
            sending.Release();
        }
    }

    /// <summary>The session's notices (dropped or refused turns, microphone audio dropped for running ahead) as
    /// <c>{"type":"warning","message":...}</c>, whether or not chunks are flowing.</summary>
    private static async Task NoticesAsync(WebSocket socket, DuoLiveSession live, JsonSerializerOptions json, SemaphoreSlim sending,
        CancellationToken ct)
    {
        await foreach (string notice in live.Notices.ReadAllAsync(ct))
        {
            await Locked(sending, async () =>
            {
                await WebSocketMessaging.SendJsonAsync(socket, json, new { type = "warning", message = notice }, CancellationToken.None);
                return 0;
            });
        }
    }

    /// <summary>The close status for an error answer: a refusal (4xx) is a policy violation, a fault an internal error.</summary>
    private static WebSocketCloseStatus Refused(int status) =>
        status >= 500 ? WebSocketCloseStatus.InternalServerError : WebSocketCloseStatus.PolicyViolation;

    /// <summary>Client messages to the conversation: microphone PCM (a partial sample carried across messages) and the text controls.</summary>
    private static async Task ReceiveAsync(WebSocket socket, DuoLiveSession live, Wire wire, JsonSerializerOptions json, SemaphoreSlim sending,
        CancellationToken ct)
    {
        byte[] buffer = [];
        float[] samples = [];
        int carry = 0;
        while (!ct.IsCancellationRequested && socket.State == WebSocketState.Open)
        {
            if (await WebSocketMessaging.ReadMessageAsync(socket, MaxMessageBytes, "A message", ct) is not { } message)
            {
                return;
            }
            if (message.Type == WebSocketMessageType.Binary)
            {
                int bytes = carry + message.Data.Length;
                if (buffer.Length < bytes)
                {
                    byte[] grown = new byte[bytes];
                    buffer.AsSpan(0, carry).CopyTo(grown);
                    buffer = grown;
                    samples = new float[bytes / 2];
                }
                message.Data.CopyTo(buffer, carry);
                (int whole, carry) = WebSocketMessaging.DecodePcm(buffer, bytes, wire.Pcm16, samples);
                live.PushUserAudio(samples.AsSpan(0, whole));
                continue;
            }
            string? kind = WebSocketMessaging.MessageType(message.Data, out JsonDocument? doc);
            using (doc)
            {
                switch (kind)
                {
                    case "close":
                        return;
                    case "end":
                        live.RequestEnd();
                        break;
                    case "turn_end":
                        live.EndTurn();
                        break;
                    case "video_frame":
                        live.NoteCameraFrame();
                        break;
                    case "text":
                        string? text = doc!.RootElement.TryGetProperty("text", out JsonElement t) && t.ValueKind == JsonValueKind.String ? t.GetString() : null;
                        try
                        {
                            live.PushText(text!);
                        }
                        catch (ArgumentException ex)
                        {
                            await sending.WaitAsync(ct);
                            try
                            {
                                await WebSocketMessaging.SendJsonAsync(socket, json,
                                    new { type = "warning", message = $"The typed turn was refused: {ex.Message}" }, CancellationToken.None);
                            }
                            finally
                            {
                                sending.Release();
                            }
                        }
                        break;
                    default:
                        // Unknown messages are ignored, so a client can send things a later server understands.
                        break;
                }
            }
        }
    }

    /// <summary>The paced outputs to the client: a header event and one binary message each, the statistics now and then, and the end.</summary>
    private static async Task SendAsync(WebSocket socket, DuoLiveSession live, Wire wire, JsonSerializerOptions json, SemaphoreSlim sending,
        CancellationToken ct)
    {
        long chunks = 0;
        await foreach (DuoLiveChunk item in live.ReadPacedAsync(ct))
        {
            // The send stage counts the frame encode and the client write.
            long started = Stopwatch.GetTimestamp();
            (object header, byte[] payload) = Encode(item, wire);
            await sending.WaitAsync(ct);
            // Never cancelled by `ct` (that would abort the socket mid-message); a client that stops reading is cut off by the timeout.
            using CancellationTokenSource write = new(SendTimeout);
            try
            {
                await socket.SendAsync(JsonSerializer.SerializeToUtf8Bytes(header, json), WebSocketMessageType.Text, true, write.Token);
                await socket.SendAsync(payload, WebSocketMessageType.Binary, true, write.Token);
                live.RecordSend(Stopwatch.GetElapsedTime(started));
                if (item.Chunk is not null && ++chunks % StatsEveryChunks == 0)
                {
                    await WebSocketMessaging.SendJsonAsync(socket, json, new { type = "stats", final = false, stats = live.Stats() }, write.Token);
                }
            }
            finally
            {
                sending.Release();
            }
        }
        await sending.WaitAsync(CancellationToken.None);
        try
        {
            await WebSocketMessaging.SendJsonAsync(socket, json, new { type = "ended", reason = live.Stats().EndReason }, CancellationToken.None);
        }
        finally
        {
            sending.Release();
        }
    }

    /// <summary>The header event and the binary payload (frames, then interleaved audio) of one output.</summary>
    private static (object Header, byte[] Payload) Encode(DuoLiveChunk item, Wire wire)
    {
        List<byte[]> frames = [];
        int width = 0, height = 0;
        foreach (DuoDecodedBlock block in item.Video)
        {
            int bytes = block.Width * block.Height * 3;
            (width, height) = (block.Width, block.Height);
            for (int f = 0; f < block.Frames; f++)
            {
                byte[] rgb = block.Rgb.AsSpan(f * bytes, bytes).ToArray();
                frames.Add(wire.Png ? PngEncoder.Encode(rgb, block.Width, block.Height) : rgb);
            }
        }
        byte[] audio = Interleave(item.Audio, wire.Pcm16);
        byte[] payload = new byte[frames.Sum(f => f.Length) + audio.Length];
        int at = 0;
        foreach (byte[] frame in frames)
        {
            frame.CopyTo(payload, at);
            at += frame.Length;
        }
        audio.CopyTo(payload, at);
        DuoConversationChunk? c = item.Chunk;
        object header = new
        {
            type = "chunk",
            seq = item.Sequence,
            final = item.IsEnd,
            index = c?.Index,
            speak = c?.Speak,
            text = c?.Text,
            userText = c?.UserText,
            decisionSource = c?.DecisionSource,
            interrupted = c?.Interrupted,
            replyComplete = c?.ReplyComplete,
            clock = item.Clock,
            timings = c is null ? null : new
            {
                recognitionMs = c.Timings.RecognitionMilliseconds, intentMs = c.Timings.IntentMilliseconds, denoiseMs = c.Timings.DenoiseMilliseconds,
                decodeMs = c.Timings.DecodeMilliseconds, pullMs = c.Timings.WallMilliseconds, endToEndMs = c.Timings.EndToEndMilliseconds,
                realTimeFactor = c.Timings.RealTimeFactor,
            },
            pacing = item.Pacing,
            width,
            height,
            imageFormat = wire.Png ? "png" : "rgb",
            frameBytes = frames.Select(f => f.Length).ToArray(),
            audioFormat = wire.Pcm16 ? "pcm16" : "f32",
            audioBytes = audio.Length,
        };
        return (header, payload);
    }

    /// <summary>Stereo samples interleaved L, R as little-endian 16-bit or float.</summary>
    private static byte[] Interleave(AudioBuffer? audio, bool pcm16)
    {
        if (audio is null || audio.Channels.Length == 0)
        {
            return [];
        }
        int n = audio.Channels[0].Length, channels = audio.Channels.Length, width = pcm16 ? 2 : 4;
        byte[] bytes = new byte[n * channels * width];
        for (int i = 0; i < n; i++)
        {
            for (int ch = 0; ch < channels; ch++)
            {
                float v = audio.Channels[ch][i];
                Span<byte> at = bytes.AsSpan(((i * channels) + ch) * width, width);
                if (pcm16)
                {
                    BinaryPrimitives.WriteInt16LittleEndian(at, (short)Math.Clamp((int)MathF.Round(v * 32767f), -32768, 32767));
                }
                else
                {
                    BinaryPrimitives.WriteSingleLittleEndian(at, v);
                }
            }
        }
        return bytes;
    }

    /// <summary>The live options and the wire formats of an open request.</summary>
    private sealed record Wire(DuoLiveOptions Options, bool Pcm16, bool Png)
    {
        /// <exception cref="ArgumentException">An option is out of range or unknown.</exception>
        public static Wire From(NativeDuoLiveOpenRequest open, HartsyInferenceServerOptions server)
        {
            if (open.Session is null)
            {
                throw new ArgumentException("The open request needs session: the body of POST /v1/native/duo/sessions.");
            }
            if (open.InputSampleRate != IDuoUserSpeechTranscriber.SampleRate)
            {
                throw new ArgumentException($"inputSampleRate must be {IDuoUserSpeechTranscriber.SampleRate}: Duo hears 16 kHz mono.");
            }
            bool pcm16 = (open.Format ?? "pcm16").ToLowerInvariant() switch
            {
                "pcm16" => true,
                "f32" => false,
                _ => throw new ArgumentException("format is pcm16 or f32."),
            };
            bool png = (open.ImageFormat ?? "png").ToLowerInvariant() switch
            {
                "png" => true,
                "rgb" => false,
                _ => throw new ArgumentException("imageFormat is png or rgb (the server has no JPEG encoder)."),
            };
            DuoLiveTurnMode turns = (open.Turns ?? "vad").ToLowerInvariant() switch
            {
                "vad" => DuoLiveTurnMode.Vad,
                "client" => DuoLiveTurnMode.Client,
                _ => throw new ArgumentException("turns is vad or client."),
            };
            // The client's options; the server's caps were checked at startup.
            DuoLiveOptions options = Caps(new DuoLiveOptions
            {
                LeadChunks = open.LeadChunks, MaxAheadChunks = open.MaxAheadChunks, Turns = turns, VadSilenceMs = open.VadSilenceMs,
            }, server);
            options.Validate();
            return new Wire(options, pcm16, png);
        }

        /// <summary><paramref name="options"/> with the server's input caps.</summary>
        public static DuoLiveOptions Caps(DuoLiveOptions options, HartsyInferenceServerOptions server) => options with
        {
            MaxPendingTurns = server.DuoLiveMaxPendingTurns, MaxPendingSeconds = server.DuoLiveMaxPendingSeconds,
            MicMarginSeconds = server.DuoLiveMicMarginSeconds, DroppedTurnLimit = server.DuoLiveDroppedTurnLimit,
        };
    }
}
