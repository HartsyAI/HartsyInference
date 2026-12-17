using HartsyInference.Audio.Notation;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Logging;
using HartsyInference.Engine;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Registry;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using Microsoft.AspNetCore.OpenApi;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.OpenApi;

namespace HartsyInference.API.Endpoints;

/// <summary>Native audio routes: speech synthesis, music generation, transcription, voice conversion, and fx (stem separation / enhancement). Only music reports progress, over <c>/v1/native/music/stream</c>; the other routes are one-shot. <see cref="AudioResult"/>/<see cref="TranscriptResult"/>/<see cref="StemsResult"/> already carry encoded bytes (or plain text/timestamps) — no PNG-style re-encoding step needed, just pass the native result straight through as JSON.</summary>
public static class AudioEndpoints
{
    /// <summary>Maps <c>/v1/native/speech</c>, <c>/music</c> (with <c>/stream</c>, <c>/score</c> and <c>/budget</c>), <c>/transcribe</c>, <c>/voice-convert</c>, and <c>/fx/*</c>.</summary>
    public static void MapAudioEndpoints(this WebApplication app)
    {
        app.MapPost("/v1/native/speech", async (NativeSpeechRequest req, IInferenceEngine engine, InferenceQueue queue, CancellationToken ct) =>
        {
            ModelSpec spec = ModelResolver.Resolve(req.Model, req.ModelPath, Modality.Speech);
            try
            {
                AudioResult result = await queue.EnqueueAsync(() => engine.Speech.SynthesizeAsync(spec, req.Request, ct), ct);
                return Results.Ok(WithSavedPath(result, ArtifactPersistence.Save(req, result.Data, req.Request.Text, result.Format)));
            }
            catch (Exception ex)
            {
                return GenerationErrors.Map(ex);
            }
        });

        // A full-duplex model answers a recording of the user; a live conversation is a session, not a request (see ISpeechService.OpenDuplexAsync).
        app.MapPost("/v1/native/duplex/respond", async (NativeDuplexRespondRequest req, IInferenceEngine engine,
            [FromKeyedServices(QueueKeys.LongRunning)] InferenceQueue queue, CancellationToken ct) =>
        {
            ModelSpec spec = ModelResolver.Resolve(req.Model, req.ModelPath, Modality.Speech);
            try
            {
                DuplexResult result = await queue.EnqueueAsync(() => engine.Speech.RespondAsync(spec, req.Request, req.User, req.TailSeconds, ct), ct);
                byte[] wav = req.Stereo ? result.ToStereoWav() : result.ToModelWav();
                return Results.Ok(new
                {
                    Data = wav,
                    Format = "wav",
                    // Of one channel: the model's reply and, with Stereo, the user's recording beside it are the same length.
                    DurationSeconds = result.ModelAudio.Length / (double)result.SampleRate,
                    result.SampleRate,
                    result.Text,
                    result.Frames,
                    result.MedianFrameSeconds,
                    result.MaxFrameSeconds,
                    savedPath = ArtifactPersistence.Save(req, wav, "duplex", "wav"),
                });
            }
            catch (Exception ex)
            {
                return GenerationErrors.Map(ex);
            }
        });

        // Music had no native route until MiniMax Music 3 landed: every music model was reachable from the CLI
        // and the SwarmUI extension but not over HTTP.
        app.MapPost("/v1/native/music", async (NativeMusicRequest req, IInferenceEngine engine, [FromKeyedServices(QueueKeys.LongRunning)] InferenceQueue queue, CancellationToken ct) =>
        {
            ModelSpec spec = ModelResolver.Resolve(req.Model, req.ModelPath, Modality.Music);
            try
            {
                AudioResult result = await queue.EnqueueAsync(() => engine.Music.GenerateAsync(spec, req.Request, null, ct), ct);
                return Results.Ok(WithSavedPath(result, ArtifactPersistence.Save(req, result.Data, req.Request.Prompt, result.Format)));
            }
            catch (Exception ex)
            {
                return GenerationErrors.Map(ex);
            }
        });

        // The same run as /v1/native/music with its progress as events. A request the engine refuses before it loads anything gets the
        // status the plain route gives, because nothing has been written yet.
        app.MapPost("/v1/native/music/stream", async Task<IResult> (NativeMusicRequest req, IInferenceEngine engine,
            [FromKeyedServices(QueueKeys.LongRunning)] InferenceQueue queue, HttpContext ctx, CancellationToken ct) =>
        {
            // A LoRA request's checkpoint header is read before any stream opens, so a file that is not a checkpoint gets the plain route's status.
            // Requests without LoRAs skip the check, so a family that never reads its file here is not affected.
            ModelSpec spec;
            try
            {
                spec = ModelResolver.Resolve(req.Model, req.ModelPath, Modality.Music);
                if (req.Request.Loras is { Entries.Count: > 0 })
                    engine.Music.CheckCheckpoint(spec, req.Request);
            }
            catch (Exception ex) when (ex is not OperationCanceledException)
            {
                return GenerationErrors.Map(ex);
            }
            await SseHelpers.RunAsync(ctx, queue, async (writer, jsonOptions) =>
            {
                bool written = false;
                IProgress<StepPreview> progress = SseHelpers.InlineProgress<StepPreview>(p =>
                {
                    written = true;
                    writer.TryWrite(SseHelpers.Event("progress", StepPreviewPayload.Create(p), jsonOptions));
                });
                try
                {
                    AudioResult result = await engine.Music.GenerateAsync(spec, req.Request, progress, ct);
                    writer.TryWrite(SseHelpers.Event("complete",
                        WithSavedPath(result, ArtifactPersistence.Save(req, result.Data, req.Request.Prompt, result.Format)), jsonOptions));
                }
                catch (Exception ex) when (ex is not OperationCanceledException)
                {
                    // Loader and recipe messages can name host paths; the client gets none, the log keeps the whole error.
                    Logs.Error("[NativeMusic] Generation failed.", ex);
                    string message = NativeVideoPlanResponse.SanitizeError(ex.Message);
                    if (!written)
                        throw new PreStreamRefusalException(ex, message);
                    throw new HartsyInferenceException(message);
                }
            }, ct);
            return Results.Empty;
        })
            .Produces(StatusCodes.Status200OK, contentType: "text/event-stream")
            .AddOpenApiOperationTransformer(DocumentStreamResponseAsync);

        // The score is the editable half of a YuE2 song and costs seconds where the render costs minutes, so it
        // gets its own routes. They cannot ride /v1/native/music: that path rejects a result with no audio.
        app.MapPost("/v1/native/music/score", async (NativeMusicScoreRequest req, IInferenceEngine engine, [FromKeyedServices(QueueKeys.LongRunning)] InferenceQueue queue, CancellationToken ct) =>
        {
            ModelSpec spec = ModelResolver.Resolve(req.Model, req.ModelPath, Modality.Music);
            try
            {
                return Results.Ok(await queue.EnqueueAsync(() => engine.Music.PlanScoreAsync(spec, req.Request, ct), ct));
            }
            catch (Exception ex)
            {
                return GenerationErrors.Map(ex);
            }
        });

        app.MapPost("/v1/native/music/budget", async (NativeMusicScoreRequest req, IInferenceEngine engine, [FromKeyedServices(QueueKeys.LongRunning)] InferenceQueue queue, CancellationToken ct) =>
        {
            ModelSpec spec = ModelResolver.Resolve(req.Model, req.ModelPath, Modality.Music);
            try
            {
                return Results.Ok(await queue.EnqueueAsync(() => engine.Music.BudgetAsync(spec, req.Request, ct), ct));
            }
            catch (Exception ex)
            {
                return GenerationErrors.Map(ex);
            }
        });

        // The score tools are short CPU jobs that load no model, so they stay off the long-running queue.
        app.MapPost("/v1/native/music/score/validate", (NativeScoreValidateRequest req, IInferenceEngine engine) =>
        {
            try
            {
                return Results.Ok(engine.Score.Validate(req.Text));
            }
            catch (Exception ex)
            {
                return GenerationErrors.Map(ex);
            }
        });

        app.MapPost("/v1/native/music/score/transform", (NativeScoreTransformRequest req, IInferenceEngine engine) =>
        {
            try
            {
                switch (req.Operation)
                {
                    case "stripChords":
                        if (req.Overlap is not null) throw new ArgumentException("overlap does not apply to stripChords.");
                        if (req.DropChords) throw new ArgumentException("dropChords does not apply to stripChords.");
                        ScoreVoiceName? keep = null;
                        if (req.KeepVoice is not null)
                        {
                            if (!ScoreNames.TryVoice(req.KeepVoice, out ScoreVoiceName voice))
                                throw new ArgumentException("keepVoice must be vocal or ins.");
                            keep = voice;
                        }
                        return Results.Ok(new NativeScoreTransformResponse { Text = engine.Score.StripChords(req.Text, keep) });
                    case "instrumental":
                        if (req.KeepVoice is not null) throw new ArgumentException("keepVoice does not apply to instrumental.");
                        OverlapPolicy overlap = OverlapPolicy.Vocal;
                        if (req.Overlap is not null && !ScoreNames.TryOverlap(req.Overlap, out overlap))
                            throw new ArgumentException("overlap must be vocal or error.");
                        InstrumentalResult result = engine.Score.Instrumental(req.Text, overlap, !req.DropChords);
                        return Results.Ok(new NativeScoreTransformResponse
                        {
                            Text = result.Text,
                            Instrumental = new InstrumentalSummary(result.VocalNotes, result.InsNotes, result.UnalteredInsNotes, result.OutputInsNotes,
                                result.ChordsKept, result.Changed, result.DurationSeconds),
                        });
                    default:
                        throw new ArgumentException("operation must be stripChords or instrumental.");
                }
            }
            catch (Exception ex)
            {
                return GenerationErrors.Map(ex);
            }
        });

        app.MapPost("/v1/native/transcribe", async (NativeTranscribeRequest req, IInferenceEngine engine, InferenceQueue queue, CancellationToken ct) =>
        {
            ModelSpec spec = ModelResolver.Resolve(req.Model, req.ModelPath, Modality.Transcribe);
            try
            {
                TranscriptResult result = await queue.EnqueueAsync(() => engine.Transcribe.RunAsync(spec, req.Request, ct), ct);
                return Results.Ok(result);
            }
            catch (Exception ex)
            {
                return GenerationErrors.Map(ex);
            }
        });

        // The whole score of a recording, for reading and editing: both renderings, the seconds, the window count and whether it was cut. The model must write scores (sheetsage2).
        app.MapPost("/v1/native/transcribe/score", async (NativeTranscribeRequest req, IInferenceEngine engine, InferenceQueue queue, CancellationToken ct) =>
        {
            ModelSpec spec = ModelResolver.Resolve(req.Model, req.ModelPath, Modality.Transcribe);
            try
            {
                ScoreTranscriptResult result = await queue.EnqueueAsync(() => engine.Transcribe.RunScoreAsync(spec, req.Request, ct), ct);
                return Results.Ok(result);
            }
            catch (Exception ex)
            {
                return GenerationErrors.Map(ex);
            }
        });

        app.MapPost("/v1/native/voice-convert", async (NativeVoiceConvertRequest req, IInferenceEngine engine, InferenceQueue queue, CancellationToken ct) =>
        {
            ModelSpec spec = ModelResolver.Resolve(req.Model, req.ModelPath, Modality.VoiceConvert);
            try
            {
                AudioResult result = await queue.EnqueueAsync(() => engine.VoiceConversion.ConvertAsync(spec, req.Request, ct), ct);
                return Results.Ok(WithSavedPath(result, ArtifactPersistence.Save(req, result.Data, "voice-convert", result.Format)));
            }
            catch (Exception ex)
            {
                return GenerationErrors.Map(ex);
            }
        });

        app.MapPost("/v1/native/fx/separate", async (NativeFxSeparateRequest req, IInferenceEngine engine, InferenceQueue queue, CancellationToken ct) =>
        {
            ModelSpec spec = ModelResolver.Resolve(req.Model, req.ModelPath, Modality.Fx);
            try
            {
                StemsResult result = await queue.EnqueueAsync(() => engine.Fx.SeparateAsync(spec, req.Request, ct), ct);
                return Results.Ok(new { result.Stems, result.Format, result.SampleRate,
                    savedPath = ArtifactPersistence.SaveGroup(req, result.Stems, "separate", result.Format) });
            }
            catch (Exception ex)
            {
                return GenerationErrors.Map(ex);
            }
        });

        app.MapPost("/v1/native/fx/enhance", async (NativeFxEnhanceRequest req, IInferenceEngine engine, InferenceQueue queue, CancellationToken ct) =>
        {
            ModelSpec spec = ModelResolver.Resolve(req.Model, req.ModelPath, Modality.Fx);
            try
            {
                AudioResult result = await queue.EnqueueAsync(() => engine.Fx.EnhanceAsync(spec, req.Request, ct), ct);
                return Results.Ok(WithSavedPath(result, ArtifactPersistence.Save(req, result.Data, "enhance", result.Format)));
            }
            catch (Exception ex)
            {
                return GenerationErrors.Map(ex);
            }
        });
    }

    /// <summary>Re-emits the native audio fields plus where the file landed. Property names match <see cref="AudioResult"/> exactly, so this is additive for existing clients.</summary>
    private static NativeMusicCompleteEvent WithSavedPath(AudioResult result, string? savedPath) => new()
    {
        Data = result.Data,
        Format = result.Format,
        DurationSeconds = result.DurationSeconds,
        SampleRate = result.SampleRate,
        Turns = result.Turns,
        Meta = result.Meta,
        StageBundle = result.StageBundle,
        SavedPath = savedPath,
    };

    /// <summary>Documents the named SSE events of the music stream with the payload types it writes.</summary>
    private static async Task DocumentStreamResponseAsync(OpenApiOperation operation,
        OpenApiOperationTransformerContext context, CancellationToken cancel)
    {
        if (operation.Responses is null
            || !operation.Responses.TryGetValue(StatusCodes.Status200OK.ToString(), out IOpenApiResponse? response)
            || response is not OpenApiResponse documentedResponse || context.Document is not OpenApiDocument document)
        {
            return;
        }

        OpenApiSchema progress = await context.GetOrCreateSchemaAsync(typeof(StepPreviewPayload), null, cancel).ConfigureAwait(false);
        OpenApiSchema complete = await context.GetOrCreateSchemaAsync(typeof(NativeMusicCompleteEvent), null, cancel).ConfigureAwait(false);
        OpenApiSchema error = await context.GetOrCreateSchemaAsync(typeof(NativeSseErrorEvent), null, cancel).ConfigureAwait(false);
        document.AddComponent(nameof(StepPreviewPayload), progress);
        document.AddComponent(nameof(NativeMusicCompleteEvent), complete);
        document.AddComponent(nameof(NativeSseErrorEvent), error);

        documentedResponse.Content ??= new Dictionary<string, OpenApiMediaType>(StringComparer.OrdinalIgnoreCase);
        documentedResponse.Content["text/event-stream"] = new OpenApiMediaType
        {
            Schema = new OpenApiSchema
            {
                Description = "A sequence of Server-Sent Events. Each message uses `event: <name>` followed by a JSON `data:` payload. "
                    + "progress repeats with the stage, its step count and the overall fraction; complete is the terminal success event "
                    + "and carries the same JSON as /v1/native/music; error is terminal when generation fails after streaming begins. "
                    + "A request refused before any event is answered with an ordinary 4xx/5xx JSON error instead.",
                OneOf =
                [
                    VideoEndpoints.EventPayload("progress", "Stage, step and overall progress of the run.",
                        new OpenApiSchemaReference(nameof(StepPreviewPayload), document)),
                    VideoEndpoints.EventPayload("complete", "The finished audio, as /v1/native/music returns it.",
                        new OpenApiSchemaReference(nameof(NativeMusicCompleteEvent), document)),
                    VideoEndpoints.EventPayload("error", "Terminal generation failure after the SSE response has begun.",
                        new OpenApiSchemaReference(nameof(NativeSseErrorEvent), document)),
                ],
            },
        };
        operation.Responses[StatusCodes.Status200OK.ToString()] = documentedResponse;
    }
}
