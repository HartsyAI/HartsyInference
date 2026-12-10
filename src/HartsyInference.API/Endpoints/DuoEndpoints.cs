using HartsyInference.Diffusion.Models.Duo;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Engine;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Features.DuoConversation;
using HartsyInference.Engine.Registry;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.ModelAssets.Gguf;
using Microsoft.Extensions.DependencyInjection;

namespace HartsyInference.API.Endpoints;

/// <summary>Native Duo conversation routes, the session shape of the world routes: open a conversation (which loads the Intent and leases the
/// Realization) through the long-running queue, push user turns, pull 0.708 s assistant chunks one request each, end it (the last block's video and
/// audio), close it. A pull holds a long-running slot while it runs; a client that disconnects cancels it between denoise steps, and the next pull
/// runs the same chunk's block again. Every path the request names lies under the models root (<see cref="DuoConversationGate"/>).</summary>
internal static class DuoEndpoints
{
    /// <summary>Largest spoken turn accepted, in encoded bytes.</summary>
    public const int MaxTurnAudioBytes = 128 << 20;

    /// <summary>The code a memory-plan refusal's message starts with.</summary>
    public const string MemoryRefusalCode = "duo.memory.does_not_fit";

    public static void MapDuoEndpoints(this WebApplication app)
    {
        app.MapPost("/v1/native/duo/sessions", async (NativeDuoOpenRequest req, IInferenceEngine engine, DuoSessionRegistry registry,
            [FromKeyedServices(QueueKeys.LongRunning)] InferenceQueue queue, CancellationToken ct) =>
        {
            if (DuoConversationGate.Confine(req) is IResult refused)
            {
                return refused;
            }
            if (!registry.TryBeginOpen())
            {
                return HartsyInferenceServiceExtensions.Problem(StatusCodes.Status429TooManyRequests,
                    $"{registry.MaxSessions} Duo conversation(s) are open, the most this server holds; close one first.", "rate_limit_error");
            }
            try
            {
                DuoConversationRequest request = ToRequest(req);
                DuoConversationSession session = await queue.EnqueueAsync(() => engine.DuoConversations.OpenAsync(request, ct), ct);
                return Results.Ok(new { sessionId = registry.Register(new DuoSessionEntry(session)), memoryPlan = session.MemoryPlan.Describe() });
            }
            catch (Exception ex)
            {
                return Map(ex);
            }
            finally
            {
                registry.EndOpen();
            }
        });

        app.MapPost("/v1/native/duo/sessions/{id}/turns", async (string id, NativeDuoTurnRequest req, DuoSessionRegistry registry,
            [FromKeyedServices(QueueKeys.LongRunning)] InferenceQueue queue, CancellationToken ct) =>
        {
            DuoUserTurn turn;
            try
            {
                turn = ToTurn(req);
            }
            catch (Exception ex) when (ex is ArgumentException or InvalidDataException or NotSupportedException)
            {
                return HartsyInferenceServiceExtensions.Problem(StatusCodes.Status400BadRequest, ex.Message, "invalid_request_error");
            }
            // A spoken turn runs the recogniser as it is pushed, so it takes a slot like a pull.
            (IResult result, _) = await WithSession(id, registry, async entry =>
            {
                await queue.EnqueueAsync(() => Task.Run(() =>
                {
                    entry.Session.Push(turn, ct);
                    return true;
                }, ct), ct);
                return Results.Ok(new { accepted = true, nextChunk = entry.Session.NextChunk });
            });
            return result;
        });

        app.MapPost("/v1/native/duo/sessions/{id}/next", async (string id, DuoSessionRegistry registry,
            [FromKeyedServices(QueueKeys.LongRunning)] InferenceQueue queue, CancellationToken ct) =>
        {
            (IResult result, _) = await WithSession(id, registry, async entry =>
            {
                DuoConversationChunk? chunk = await queue.EnqueueAsync(() => Task.Run(() => entry.Session.Next(cancel: ct), ct), ct);
                if (chunk is null)
                {
                    return entry.Session.EndReason is { } reason
                        ? HartsyInferenceServiceExtensions.Problem(StatusCodes.Status409Conflict,
                            $"The conversation can take no more chunks ({reason}); end it and open a new one.", "invalid_request_error")
                        : Results.NoContent();
                }
                entry.LastChunk = chunk.Index;
                DuoChunkTimings t = chunk.Timings;
                return Results.Ok(new
                {
                    chunk.Index, chunk.Speak, chunk.Text, chunk.UserText, chunk.DecisionSource, chunk.Interrupted, chunk.ReplyComplete,
                    timings = new
                    {
                        recognitionMs = t.RecognitionMilliseconds, intentMs = t.IntentMilliseconds, denoiseMs = t.DenoiseMilliseconds,
                        decodeMs = t.DecodeMilliseconds, wallMs = t.WallMilliseconds, endToEndMs = t.EndToEndMilliseconds,
                        realTimeFactor = t.RealTimeFactor,
                    },
                    video = Video(chunk.Video),
                    // Both decoders run one block late: chunk k carries block k - 1.
                    audio = Audio(chunk.Index - 1, chunk.Audio),
                });
            });
            return result;
        });

        app.MapPost("/v1/native/duo/sessions/{id}/end", async (string id, DuoSessionRegistry registry,
            [FromKeyedServices(QueueKeys.LongRunning)] InferenceQueue queue, CancellationToken ct) =>
        {
            (IResult result, bool accepted) = await WithSession(id, registry, async entry =>
            {
                DuoStreamOutput end = await queue.EnqueueAsync(() => Task.Run(() => entry.Session.End(ct), ct), ct);
                return Results.Ok(new { video = Video(end.Video), audio = Audio(entry.LastChunk, end.Audio) });
            });
            // Closed only when the end ran: an end refused while a pull runs must not release the session under that pull.
            if (accepted)
            {
                await registry.CloseAsync(id);
            }
            return result;
        });

        app.MapDelete("/v1/native/duo/sessions/{id}", async (string id, DuoSessionRegistry registry) =>
        {
            // Closing waits for a call in flight (DuoSessionEntry.Dispose); a second DELETE finds nothing.
            try
            {
                return await registry.CloseAsync(id) ? Results.Ok(new { closed = id }) : SessionNotFound(id);
            }
            catch (Exception ex) when (ex is ObjectDisposedException or InvalidOperationException)
            {
                return SessionNotFound(id);
            }
        });
    }

    /// <summary>The HTTP answer for a conversation failure: a memory plan that does not fit is a 422 whose message starts with
    /// <see cref="MemoryRefusalCode"/> and gives the figures; a recogniser whose files do not open is a 422 and one whose files are missing a 404;
    /// a call refused for the session's state (busy, ended, failed, context full) is a 409;
    /// the rest as every generation route maps them, so an internal fault is a 500.</summary>
    internal static IResult Map(Exception ex) => ex switch
    {
        DuoMemoryPlanException => HartsyInferenceServiceExtensions.Problem(StatusCodes.Status422UnprocessableEntity,
            $"{MemoryRefusalCode}: {ex.Message}", "invalid_request_error"),
        DuoConversationStateException => HartsyInferenceServiceExtensions.Problem(StatusCodes.Status409Conflict, ex.Message, "invalid_request_error"),
        DuoSpeechModelException => HartsyInferenceServiceExtensions.Problem(StatusCodes.Status422UnprocessableEntity, ex.Message, "invalid_request_error"),
        FileNotFoundException => HartsyInferenceServiceExtensions.Problem(StatusCodes.Status404NotFound, ex.Message, "invalid_request_error"),
        _ => GenerationErrors.Map(ex),
    };

    internal static DuoConversationRequest ToRequest(NativeDuoOpenRequest req)
    {
        ModelSpec spec = ModelResolver.Resolve(req.Model, req.ModelPath, Modality.Video);
        DuoConversationRequest request = new()
        {
            Model = spec, Portrait = ImageDataCodec.DecodeBase64(req.Portrait), Description = req.Description, Width = req.Width, Height = req.Height,
            Steps = req.Steps, Seed = req.Seed, IntentQuantCache = req.IntentQuantCache, IntentExtraDevices = req.IntentDevices ?? [],
            IntentStageLayers = req.IntentStageLayers, SpeechModel = req.SpeechModel, SpeechEngine = req.SpeechEngine,
            SpeechDevice = req.SpeechDevice, Voice = req.Voice,
            UserImage = req.UserImage is { } user ? ImageDataCodec.DecodeBase64(user) : null,
            IntentQuant = req.IntentQuant is { } q
                ? GgufQuantCache.ResolveQuant(q) ?? throw new ArgumentException($"Unknown block type '{q}'.")
                : null,
        };
        if (req.WindowFrames is int window)
        {
            request = request with { WindowFrames = window };
        }
        if (req.MaxNewTokens is int tokens)
        {
            request = request with { MaxNewTokens = tokens };
        }
        if (req.MaxIntentTokens is int context)
        {
            request = request with { MaxIntentTokens = context };
        }
        return request;
    }

    /// <summary>A pushed turn: typed (bounded by <see cref="DuoUserTurn.MaxTextCharacters"/> and <see cref="DuoUserTurn.MaxSeconds"/>) or spoken (at
    /// most <see cref="MaxTurnAudioBytes"/> encoded and <see cref="DuoUserTurn.MaxSeconds"/> long, mixed to 16 kHz mono).</summary>
    private static DuoUserTurn ToTurn(NativeDuoTurnRequest req)
    {
        if (string.IsNullOrWhiteSpace(req.Text) == (req.Audio is null))
        {
            throw new ArgumentException("A turn is typed (text) or spoken (audio), one of the two.");
        }
        if (req.Audio is not { } audio)
        {
            return DuoUserTurn.FromText(req.At, req.Text!, req.Seconds);
        }
        if (audio.Data.Length > MaxTurnAudioBytes)
        {
            throw new ArgumentException(
                $"A spoken turn is at most {MaxTurnAudioBytes >> 20} MiB of encoded audio; got {audio.Data.Length >> 20} MiB.");
        }
        return DuoUserTurn.FromSpeech(req.At, AudioClipCodec.DecodeMono(audio, IDuoUserSpeechTranscriber.SampleRate));
    }

    /// <summary>Runs <paramref name="call"/> on the open session <paramref name="id"/>, one call at a time; the second value is true when the call
    /// ran (not refused for a missing or busy session). The session is marked active when the call ends, so a long pull does not idle it
    /// out.</summary>
    private static async Task<(IResult Result, bool Accepted)> WithSession(string id, DuoSessionRegistry registry,
        Func<DuoSessionEntry, Task<IResult>> call)
    {
        if (registry.Get(id) is not { } entry)
        {
            return (SessionNotFound(id), false);
        }
        if (!await entry.Gate.WaitAsync(TimeSpan.Zero))
        {
            return (HartsyInferenceServiceExtensions.Problem(StatusCodes.Status409Conflict,
                $"Duo session '{id}' is busy with another call; a conversation takes one call at a time.", "invalid_request_error"), false);
        }
        try
        {
            return (await call(entry), true);
        }
        catch (OperationCanceledException)
        {
            // The client went away mid-pull; the session keeps the chunk's decision and the next pull runs its block again.
            return (Results.StatusCode(499), true);
        }
        catch (ObjectDisposedException)
        {
            return (SessionNotFound(id), true);
        }
        catch (Exception ex)
        {
            return (Map(ex), true);
        }
        finally
        {
            entry.Gate.Release();
            registry.Touch(id);
        }
    }

    private static object? Video(IReadOnlyList<DuoDecodedBlock> blocks)
    {
        if (blocks.Count == 0)
        {
            return null;
        }
        List<string> frames = [];
        foreach (DuoDecodedBlock block in blocks)
        {
            int bytes = block.Width * block.Height * 3;
            for (int f = 0; f < block.Frames; f++)
            {
                frames.Add(Convert.ToBase64String(PngEncoder.Encode(block.Rgb.AsSpan(f * bytes, bytes).ToArray(), block.Width, block.Height)));
            }
        }
        return new { blocks = blocks.Select(b => b.Block).ToArray(), width = blocks[0].Width, height = blocks[0].Height, fps = 24, frames };
    }

    /// <summary>Block <paramref name="block"/>'s audio cut to its span of the clock, as a 16-bit stereo WAV; null when nothing was
    /// published.</summary>
    private static object? Audio(int block, float[] decoded)
    {
        if (decoded.Length == 0 || block < 0)
        {
            return null;
        }
        AudioBuffer audio = DuoConversationSession.BlockAudio(block, decoded);
        return new { block, sampleRate = audio.SampleRate, channels = 2, wav = AudioClipCodec.EncodeWav(audio) };
    }

    private static IResult SessionNotFound(string id) => HartsyInferenceServiceExtensions.Problem(StatusCodes.Status404NotFound,
        $"Duo session '{id}' is not open (never existed, ended, closed, or idle-timed-out).", "invalid_request_error");
}
