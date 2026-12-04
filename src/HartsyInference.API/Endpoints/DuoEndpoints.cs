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
/// runs the same chunk's block again. A memory plan that does not fit is a 422 with the figures; a voice clip is a 400 (Duo v1 has no voice input).</summary>
internal static class DuoEndpoints
{
    /// <summary>The problem type of a conversation whose memory plan does not fit its devices.</summary>
    public const string MemoryProblemType = "duo.memory.does_not_fit";

    public static void MapDuoEndpoints(this WebApplication app)
    {
        app.MapPost("/v1/native/duo/sessions", async (NativeDuoOpenRequest req, IInferenceEngine engine, DuoSessionRegistry registry,
            [FromKeyedServices(QueueKeys.LongRunning)] InferenceQueue queue, CancellationToken ct) =>
        {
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
        });

        app.MapPost("/v1/native/duo/sessions/{id}/turns", async (string id, NativeDuoTurnRequest req, DuoSessionRegistry registry,
            [FromKeyedServices(QueueKeys.LongRunning)] InferenceQueue queue, CancellationToken ct) =>
        {
            DuoUserTurn turn;
            try
            {
                turn = ToTurn(req);
            }
            catch (ArgumentException ex)
            {
                return HartsyInferenceServiceExtensions.Problem(StatusCodes.Status400BadRequest, ex.Message, "invalid_request_error");
            }
            // A spoken turn runs the recogniser as it is pushed, so it takes a slot like a pull.
            return await WithSession(id, registry, async entry =>
            {
                await queue.EnqueueAsync(() => Task.Run(() =>
                {
                    entry.Session.Push(turn);
                    return true;
                }, ct), ct);
                return Results.Ok(new { accepted = true, nextChunk = entry.Session.NextChunk });
            });
        });

        app.MapPost("/v1/native/duo/sessions/{id}/next", async (string id, DuoSessionRegistry registry,
            [FromKeyedServices(QueueKeys.LongRunning)] InferenceQueue queue, CancellationToken ct) =>
            await WithSession(id, registry, async entry =>
            {
                DuoConversationChunk? chunk = await queue.EnqueueAsync(() => Task.Run(() => entry.Session.Next(cancel: ct), ct), ct);
                if (chunk is null)
                {
                    return entry.Session.EndReason is { } reason
                        ? HartsyInferenceServiceExtensions.Problem(StatusCodes.Status409Conflict,
                            $"The conversation can take no more chunks ({reason}); end it and open a new one.", "invalid_request_error")
                        : Results.NoContent();
                }
                return Results.Ok(new
                {
                    chunk.Index, chunk.Speak, chunk.Text, chunk.UserText, chunk.DecisionSource, chunk.Interrupted, chunk.ReplyComplete,
                    timings = new
                    {
                        recognitionMs = chunk.Timings.RecognitionMilliseconds, intentMs = chunk.Timings.IntentMilliseconds,
                        denoiseMs = chunk.Timings.DenoiseMilliseconds, decodeMs = chunk.Timings.DecodeMilliseconds, wallMs = chunk.Timings.WallMilliseconds,
                        endToEndMs = chunk.Timings.EndToEndMilliseconds, realTimeFactor = chunk.Timings.RealTimeFactor,
                    },
                    video = Video(chunk.Video),
                    audio = Audio(entry, chunk.Audio),
                });
            }));

        app.MapPost("/v1/native/duo/sessions/{id}/end", async (string id, DuoSessionRegistry registry,
            [FromKeyedServices(QueueKeys.LongRunning)] InferenceQueue queue, CancellationToken ct) =>
        {
            IResult result = await WithSession(id, registry, async entry =>
            {
                DuoStreamOutput end = await queue.EnqueueAsync(() => Task.Run(() => entry.Session.End(ct), ct), ct);
                return Results.Ok(new { video = Video(end.Video), audio = Audio(entry, end.Audio) });
            });
            await registry.CloseAsync(id);
            return result;
        });

        app.MapDelete("/v1/native/duo/sessions/{id}", async (string id, DuoSessionRegistry registry) =>
        {
            if (registry.Get(id) is not { } entry)
                return SessionNotFound(id);
            // A pull in flight finishes its block first; closing under it would free what it is using.
            await entry.Gate.WaitAsync();
            entry.Gate.Release();
            return await registry.CloseAsync(id) ? Results.Ok(new { closed = id }) : SessionNotFound(id);
        });
    }

    /// <summary>The HTTP answer for a conversation failure: a memory plan that does not fit is a 422 naming its figures, a session that failed or
    /// ended is a 409, the rest as every generation route maps them.</summary>
    internal static IResult Map(Exception ex) => ex switch
    {
        DuoMemoryPlanException => HartsyInferenceServiceExtensions.Problem(StatusCodes.Status422UnprocessableEntity, ex.Message, MemoryProblemType),
        InvalidOperationException => HartsyInferenceServiceExtensions.Problem(StatusCodes.Status409Conflict, ex.Message, "invalid_request_error"),
        _ => GenerationErrors.Map(ex),
    };

    internal static DuoConversationRequest ToRequest(NativeDuoOpenRequest req)
    {
        ModelSpec spec = ModelResolver.Resolve(req.Model, req.ModelPath, Modality.Video);
        DuoConversationRequest request = new()
        {
            Model = spec, Portrait = ImageDataCodec.DecodeBase64(req.Portrait), Description = req.Description, Width = req.Width, Height = req.Height,
            Steps = req.Steps, Seed = req.Seed, IntentQuantCache = req.IntentQuantCache, IntentExtraDevices = req.IntentDevices ?? [],
            IntentStageLayers = req.IntentStageLayers, SpeechModel = req.SpeechModel, Voice = req.Voice,
            UserImage = req.UserImage is { } user ? ImageDataCodec.DecodeBase64(user) : null,
            IntentQuant = req.IntentQuant is { } q ? GgufQuantCache.ResolveQuant(q) ?? throw new ArgumentException($"Unknown block type '{q}'.") : null,
        };
        if (req.WindowFrames is int window) request = request with { WindowFrames = window };
        if (req.MaxNewTokens is int tokens) request = request with { MaxNewTokens = tokens };
        if (req.MaxIntentTokens is int context) request = request with { MaxIntentTokens = context };
        return request;
    }

    private static DuoUserTurn ToTurn(NativeDuoTurnRequest req)
    {
        if (string.IsNullOrWhiteSpace(req.Text) == (req.Audio is null))
            throw new ArgumentException("A turn is typed (text) or spoken (audio), one of the two.");
        return req.Audio is { } audio
            ? DuoUserTurn.FromSpeech(req.At, AudioClipCodec.DecodeMono(audio, IDuoUserSpeechTranscriber.SampleRate))
            : DuoUserTurn.FromText(req.At, req.Text!, req.Seconds);
    }

    /// <summary>Runs <paramref name="call"/> on the open session <paramref name="id"/>, one call at a time.</summary>
    private static async Task<IResult> WithSession(string id, DuoSessionRegistry registry, Func<DuoSessionEntry, Task<IResult>> call)
    {
        if (registry.Get(id) is not { } entry)
            return SessionNotFound(id);
        if (!await entry.Gate.WaitAsync(TimeSpan.Zero))
            return HartsyInferenceServiceExtensions.Problem(StatusCodes.Status409Conflict,
                $"Duo session '{id}' is busy with another call; a conversation takes one call at a time.", "invalid_request_error");
        try
        {
            return await call(entry);
        }
        catch (OperationCanceledException)
        {
            // The client went away mid-pull; the session keeps the chunk's decision and the next pull runs its block again.
            return Results.StatusCode(499);
        }
        catch (ObjectDisposedException)
        {
            return SessionNotFound(id);
        }
        catch (Exception ex)
        {
            return Map(ex);
        }
        finally
        {
            entry.Gate.Release();
        }
    }

    private static object? Video(IReadOnlyList<DuoDecodedBlock> blocks)
    {
        if (blocks.Count == 0) return null;
        List<string> frames = [];
        foreach (DuoDecodedBlock block in blocks)
        {
            int bytes = block.Width * block.Height * 3;
            for (int f = 0; f < block.Frames; f++)
                frames.Add(Convert.ToBase64String(PngEncoder.Encode(block.Rgb.AsSpan(f * bytes, bytes).ToArray(), block.Width, block.Height)));
        }
        return new { blocks = blocks.Select(b => b.Block).ToArray(), width = blocks[0].Width, height = blocks[0].Height, fps = 24, frames };
    }

    /// <summary>The published block's audio cut to its span of the clock, as a 16-bit stereo WAV; null when nothing was published.</summary>
    private static object? Audio(DuoSessionEntry entry, float[] decoded)
    {
        if (decoded.Length == 0) return null;
        int block = entry.AudioBlocks++;
        AudioBuffer audio = DuoConversationSession.BlockAudio(block, decoded);
        return new { block, sampleRate = audio.SampleRate, channels = 2, wav = AudioClipCodec.EncodeWav(audio) };
    }

    private static IResult SessionNotFound(string id) => HartsyInferenceServiceExtensions.Problem(
        StatusCodes.Status404NotFound, $"Duo session '{id}' is not open (never existed, ended, closed, or idle-timed-out).", "invalid_request_error");
}
