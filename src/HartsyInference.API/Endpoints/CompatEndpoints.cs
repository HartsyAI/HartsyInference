using System.Buffers.Binary;
using System.Text;
using System.Text.Json;
using HartsyInference.Core.Exceptions;
using HartsyInference.Engine;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Registry;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.LLM.ChatTemplates;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.Quant;
// A bare ImageData means the API's own OpenAI DTO (the enclosing namespace wins over any using), so the native type gets another name.
using NativeImageData = HartsyInference.Engine.Requests.ImageData;

namespace HartsyInference.API.Endpoints;

/// <summary>OpenAI-shaped <c>/v1/chat/completions</c> and <c>/v1/images/generations</c> — thin DTO mappers that call the SAME native handlers <see cref="TextEndpoints"/>/<see cref="ImageEndpoints"/> use, not a parallel implementation. Deliberately narrow: composition-heavy requests (LoRA/ControlNet/regional prompting, JSON-schema response format) don't fit OpenAI's schema and belong on the native routes instead; tool definitions, <c>tool_calls</c> and <c>tool_call_id</c> map both ways.</summary>
public static class CompatEndpoints
{
    /// <summary>Largest decoded image one <c>image_url</c> part may carry. The server sets no request-body limit of its own for chat, and a host can raise Kestrel's.</summary>
    internal const int MaxImageBytes = 32 * 1024 * 1024;

    /// <summary>Largest total decoded image one chat request may carry across all its parts: four images' worth. A small PNG can declare a large canvas, so without a
    /// total a request could repeat one until it decoded to gigabytes.</summary>
    internal const long MaxRequestImageBytes = 4L * MaxImageBytes;

    /// <summary>Largest decoded video one <c>video_url</c> part may carry. The clip is decoded with ffmpeg on the server and only its sampled frames are kept.</summary>
    internal const int MaxVideoBytes = 128 * 1024 * 1024;

    /// <summary>Server-process start time, reused as every <see cref="ModelEntry.Created"/> value — see that field's doc comment for why this isn't a real per-model timestamp.</summary>
    private static readonly long s_processStartUnixSeconds = DateTimeOffset.UtcNow.ToUnixTimeSeconds();

    /// <summary>One <c>/v1/models</c> entry. Text models carry their capabilities; the other modalities do not.</summary>
    internal static ModelEntry ModelEntryFor(CatalogEntry entry) => new()
    {
        Id = entry.Id,
        Created = s_processStartUnixSeconds,
        Capabilities = entry.Modality == Modality.Text ? TextCapabilities(entry.Variants.Select(v => v.Flavor)) : null,
    };

    /// <summary>A text model's capabilities from its variants' flavors (a null flavor is GGUF). DSpark speculation is off for every format today: GGUF and MLX have no usable
    /// draft head, and the safetensors path has one that serving does not run yet. The reason names the case that applies, in the words <c>/admin/packages</c> uses.</summary>
    internal static CapabilitiesDto TextCapabilities(IEnumerable<QuantFlavor?> flavors)
    {
        List<QuantFlavor?> list = [.. flavors];
        string reason = list.Count == 0 ? TextPackageSpeculation.NoVariantReason
            : list.Any(f => f is not null && f != QuantFlavor.Mlx) ? TextPackageSpeculation.NotWiredReason
            : list.Any(f => f == QuantFlavor.Mlx) ? TextPackageSpeculation.MlxReason
            : TextPackageSpeculation.GgufReason;
        return new CapabilitiesDto { Speculation = false, SpeculationReason = reason };
    }

    /// <summary>Maps the OpenAI-compat routes.</summary>
    public static void MapCompatEndpoints(this WebApplication app)
    {
        app.MapGet("/v1/models", () => Results.Ok(new ModelListResponse
        {
            Data = [.. ModelCatalog.All.Select(ModelEntryFor)],
        }));

        app.MapGet("/v1/models/{model}", (string model) =>
        {
            CatalogEntry? entry = ModelCatalog.Find(model);
            return entry is null
                ? HartsyInferenceServiceExtensions.Problem(StatusCodes.Status404NotFound, $"'{model}' is not a known model.", "invalid_request_error")
                : Results.Ok(ModelEntryFor(entry));
        });

        app.MapPost("/v1/chat/completions", async (ChatCompletionRequest req, IInferenceEngine engine, InferenceQueue queue, HartsyInferenceServerOptions options,
            HttpContext ctx, CancellationToken ct) =>
        {
            if (req.Messages.Count == 0)
                return HartsyInferenceServiceExtensions.Problem(StatusCodes.Status400BadRequest, "Field 'messages' must be non-empty.", "invalid_request_error");
            if (req.Model is null)
                return HartsyInferenceServiceExtensions.Problem(StatusCodes.Status400BadRequest, "Field 'model' is required.", "invalid_request_error");
            if (req.ResponseFormat is { Type: not "text" })
            {
                // TextRequest (the native contract) has no JSON-mode/grammar-constraint field yet — rejecting
                // rather than silently generating unconstrained text for a client that asked for JSON.
                return HartsyInferenceServiceExtensions.Problem(StatusCodes.Status400BadRequest,
                    $"response_format.type '{req.ResponseFormat.Type}' is not supported yet — only the default 'text' is.", "invalid_request_error");
            }

            string model = req.Model; // captured into a definitely-non-null local for the streaming lambda below
            ModelSpec spec = ModelResolver.Resolve(model, modelPathArg: null, Modality.Text);
            TextRequest textRequest;
            try
            {
                textRequest = ToTextRequest(req);
            }
            catch (Exception ex) when (ex is HartsyInferenceException or ArgumentException)
            {
                return GenerationErrors.Map(ex);
            }
            string id = $"chatcmpl-{Guid.NewGuid():N}";
            long created = DateTimeOffset.UtcNow.ToUnixTimeSeconds();

            if (!req.Stream)
            {
                try
                {
                    TextResult result = await TextEndpoints.GenerateAsync(engine, queue, spec, textRequest, ct);
                    return Results.Ok(new ChatCompletionResponse
                    {
                        Id = id,
                        Created = created,
                        Model = model,
                        Choices = [new ChatCompletionChoice
                        {
                            Message = ToAssistantMessage(result),
                            FinishReason = ToFinishReason(result.Stop),
                        }],
                        Usage = ChatUsage.From(result.Usage),
                        Timings = ChatTimings.From(result.Usage),
                        HartsyReply = HartsyReplyDto.From(result.RawText, result.Removed),
                    });
                }
                catch (Exception ex)
                {
                    return GenerationErrors.Map(ex);
                }
            }

            ChatStreamTranslator translator = new(id, created, model, includeUsage: req.StreamOptions?.IncludeUsage == true);
            await SseHelpers.RunTextAsync(ctx, queue, async (writer, jsonOptions) =>
            {
                // The role frame waits for the engine's first chunk: a request it refuses before generating anything is then answered with the
                // status the non-streamed route gives, not a 200 stream that only carries the failure. A load or prefill that outlasts the deadline
                // commits the stream anyway, since a proxy or client gives up on a response whose headers never come.
                object gate = new();
                bool started = false;
                void Start()
                {
                    lock (gate)
                    {
                        if (started) return;
                        writer.TryWrite(RawDataFrame(translator.Start(), jsonOptions));
                        started = true;
                    }
                }
                using CancellationTokenSource deadline = new(options.ChatStreamCommitDelay);
                using CancellationTokenRegistration commitAtDeadline = deadline.Token.Register(Start);
                await foreach (TextChunk chunk in engine.Text.StreamAsync(spec, textRequest, ct))
                {
                    if (chunk is { Kind: TextChunkKind.StopReason, Stop: StopReason.Error })
                    {
                        Exception fault = chunk.Fault ?? new InvalidOperationException(chunk.Text ?? "Text generation failed.");
                        bool refuse;
                        lock (gate)
                        {
                            // Marked started, so the deadline cannot commit the stream after the refusal.
                            refuse = !started;
                            started = true;
                        }
                        if (refuse) throw new PreStreamRefusalException(fault);
                        // Headers are out, so the failure is an error frame, and the stream ends without a finish reason or [DONE].
                        writer.TryWrite(SseHelpers.DataErrorFrame(fault, jsonOptions));
                        return;
                    }
                    Start();
                    if (chunk.Kind == TextChunkKind.Status && chunk.Status is { } status)
                    {
                        // Queue position and prefill progress, as a named frame that OpenAI clients ignore.
                        writer.TryWrite(SseHelpers.Event("hartsy.status", HartsyStatusDto.From(status), jsonOptions));
                        continue;
                    }
                    if (chunk.Kind == TextChunkKind.Result && HartsyReplyDto.From(chunk.RawText, chunk.Removed) is { } reply)
                    {
                        // The reply as written and what cleaning removed, as a named frame that OpenAI clients ignore.
                        writer.TryWrite(SseHelpers.Event("hartsy.reply", reply, jsonOptions));
                    }
                    foreach (ChatCompletionChunk frame in translator.Handle(chunk))
                        writer.TryWrite(RawDataFrame(frame, jsonOptions));
                }
                Start();
                foreach (ChatCompletionChunk frame in translator.End())
                    writer.TryWrite(RawDataFrame(frame, jsonOptions));
                writer.TryWrite("data: [DONE]\n\n");
            }, ct);
            return Results.Empty;
        });

        app.MapPost("/v1/embeddings", async (EmbeddingsRequest req, IInferenceEngine engine, InferenceQueue queue, CancellationToken ct) =>
        {
            if (string.IsNullOrEmpty(req.Model))
                return HartsyInferenceServiceExtensions.Problem(StatusCodes.Status400BadRequest, "Field 'model' is required.", "invalid_request_error");
            if (!string.Equals(req.EncodingFormat, "float", StringComparison.OrdinalIgnoreCase))
            {
                return HartsyInferenceServiceExtensions.Problem(StatusCodes.Status400BadRequest,
                    $"encoding_format '{req.EncodingFormat}' is not supported yet — only 'float' is.", "invalid_request_error");
            }

            List<string> inputs;
            if (req.Input.ValueKind == JsonValueKind.String)
            {
                inputs = [req.Input.GetString() ?? ""];
            }
            else if (req.Input.ValueKind == JsonValueKind.Array)
            {
                inputs = [.. req.Input.EnumerateArray().Select(e => e.GetString() ?? "")];
            }
            else
            {
                return HartsyInferenceServiceExtensions.Problem(StatusCodes.Status400BadRequest, "Field 'input' must be a string or an array of strings.", "invalid_request_error");
            }
            if (inputs.Count == 0)
                return HartsyInferenceServiceExtensions.Problem(StatusCodes.Status400BadRequest, "Field 'input' must be non-empty.", "invalid_request_error");

            if (req.Hartsy?.CacheWeightCasts is not null)
                return HartsyInferenceServiceExtensions.Problem(StatusCodes.Status400BadRequest, "hartsy.cacheWeightCasts requires a chat request.", "invalid_request_error");
            ModelSpec spec = ModelResolver.Resolve(req.Model, modelPathArg: null, Modality.Embedding);
            EmbeddingRequest embeddingRequest = new EmbeddingRequest { Input = inputs, Memory = req.Hartsy?.Memory };
            try
            {
                EmbeddingResult result = await queue.EnqueueAsync(() => engine.Embeddings.GenerateAsync(spec, embeddingRequest, ct), ct);
                if (req.Dimensions is { } dims && dims != result.Dimensions)
                {
                    return HartsyInferenceServiceExtensions.Problem(StatusCodes.Status400BadRequest,
                        $"dimensions {dims} was requested but the model produces {result.Dimensions}-wide vectors — truncation isn't supported.", "invalid_request_error");
                }
                return Results.Ok(new EmbeddingsResponse
                {
                    Model = req.Model,
                    Data = [.. result.Vectors.Select((v, i) => new EmbeddingDataDto { Embedding = v, Index = i })],
                    Usage = new EmbeddingsUsage { PromptTokens = result.TotalTokens, TotalTokens = result.TotalTokens },
                });
            }
            catch (Exception ex)
            {
                return GenerationErrors.Map(ex);
            }
        });

        app.MapPost("/v1/audio/speech", async (SpeechGenerationRequest req, IInferenceEngine engine, InferenceQueue queue, CancellationToken ct) =>
        {
            if (string.IsNullOrEmpty(req.Model))
                return HartsyInferenceServiceExtensions.Problem(StatusCodes.Status400BadRequest, "Field 'model' is required.", "invalid_request_error");
            if (string.IsNullOrEmpty(req.Input))
                return HartsyInferenceServiceExtensions.Problem(StatusCodes.Status400BadRequest, "Field 'input' is required.", "invalid_request_error");
            if (!string.Equals(req.ResponseFormat, "wav", StringComparison.OrdinalIgnoreCase))
            {
                return HartsyInferenceServiceExtensions.Problem(StatusCodes.Status400BadRequest,
                    $"response_format '{req.ResponseFormat}' is not supported yet — only 'wav' is (the engine always produces a pre-encoded WAV container).", "invalid_request_error");
            }

            if (req.Hartsy?.CacheWeightCasts is not null)
                return HartsyInferenceServiceExtensions.Problem(StatusCodes.Status400BadRequest, "hartsy.cacheWeightCasts requires a chat request.", "invalid_request_error");
            ModelSpec spec = ModelResolver.Resolve(req.Model, modelPathArg: null, Modality.Speech);
            SpeechRequest speechRequest = new SpeechRequest { Text = req.Input, Voice = req.Voice, Speed = req.Speed, Memory = req.Hartsy?.Memory };
            try
            {
                AudioResult result = await queue.EnqueueAsync(() => engine.Speech.SynthesizeAsync(spec, speechRequest, ct), ct);
                // Raw binary, not a JSON envelope -- matches OpenAI's real behavior for this endpoint.
                return Results.Bytes(result.Data, "audio/wav");
            }
            catch (Exception ex)
            {
                return GenerationErrors.Map(ex);
            }
        });

        // First multipart/form-data route in this codebase (every other body is base64-in-JSON). Reads the form
        // via HttpRequest.ReadFormAsync() directly rather than an [FromForm]-bound DTO parameter -- the latter
        // requires either an antiforgery service registration or an explicit DisableAntiforgery() call on
        // every such route since .NET 8 (a browser-CSRF protection this machine API doesn't need); reading the
        // form manually bypasses that binding pipeline entirely, so neither is required.
        app.MapPost("/v1/audio/transcriptions", async (HttpRequest httpReq, IInferenceEngine engine, InferenceQueue queue, CancellationToken ct) =>
        {
            if (!httpReq.HasFormContentType)
                return HartsyInferenceServiceExtensions.Problem(StatusCodes.Status400BadRequest, "Expected multipart/form-data with a 'file' field.", "invalid_request_error");

            IFormCollection form = await httpReq.ReadFormAsync(ct);
            IFormFile? file = form.Files["file"];
            if (file is null || file.Length == 0)
                return HartsyInferenceServiceExtensions.Problem(StatusCodes.Status400BadRequest, "Field 'file' is required.", "invalid_request_error");

            string? model = form["model"];
            if (string.IsNullOrEmpty(model))
                return HartsyInferenceServiceExtensions.Problem(StatusCodes.Status400BadRequest, "Field 'model' is required.", "invalid_request_error");

            string responseFormat = form["response_format"].FirstOrDefault() ?? "json";
            if (responseFormat is not ("json" or "text"))
            {
                return HartsyInferenceServiceExtensions.Problem(StatusCodes.Status400BadRequest,
                    $"response_format '{responseFormat}' is not supported yet — only 'json' and 'text' are (srt/vtt/verbose_json need per-segment timestamp formatting this route doesn't build yet).", "invalid_request_error");
            }
            string language = form["language"].FirstOrDefault() ?? "en";

            byte[] audioBytes;
            using (MemoryStream ms = new MemoryStream())
            {
                await file.CopyToAsync(ms, ct);
                audioBytes = ms.ToArray();
            }

            ModelSpec spec = ModelResolver.Resolve(model, modelPathArg: null, Modality.Transcribe);
            // The Engine only decodes RIFF/WAVE PCM (no ffmpeg dependency) -- an mp3/m4a/webm upload fails
            // decode inside RunAsync and surfaces as a HartsyInferenceException, which GenerationErrors already
            // maps to 400 with a clear "WAV only" message, so no bespoke handling is needed here for that case.
            AudioRequest audioRequest = new AudioRequest { Audio = new AudioClip { Data = audioBytes, Format = "wav" }, Language = language };
            try
            {
                TranscriptResult result = await queue.EnqueueAsync(() => engine.Transcribe.RunAsync(spec, audioRequest, ct), ct);
                return responseFormat == "text" ? Results.Text(result.Text) : Results.Ok(new { text = result.Text });
            }
            catch (Exception ex)
            {
                return GenerationErrors.Map(ex);
            }
        });

        app.MapPost("/v1/images/generations", async (ImageGenerationRequest req, IInferenceEngine engine, InferenceQueue queue, CancellationToken ct) =>
        {
            if (req.Model is null)
                return HartsyInferenceServiceExtensions.Problem(StatusCodes.Status400BadRequest, "Field 'model' is required.", "invalid_request_error");

            ModelSpec spec = ModelResolver.Resolve(req.Model, modelPathArg: null, Modality.Image);
            ImageRequest imageRequest = ToImageRequest(req);
            try
            {
                List<ImageData> images = [];
                int n = Math.Max(1, req.N);
                for (int i = 0; i < n; i++)
                {
                    ImageResult result = await ImageEndpoints.GenerateAsync(engine, queue, spec, imageRequest, progress: null, ct);
                    // OpenAI's shape has one image per entry, so a layered result sends its composite only; /v1/native/image carries the layers.
                    byte[] png = PngEncoder.Encode(result.Rgb, result.Width, result.Height);
                    ArtifactPersistence.Save(png, imageRequest.Prompt, "png");
                    images.Add(new ImageData { B64Json = Convert.ToBase64String(png) });
                }
                return Results.Ok(new ImageGenerationResponse { Created = DateTimeOffset.UtcNow.ToUnixTimeSeconds(), Data = images });
            }
            catch (Exception ex)
            {
                return GenerationErrors.Map(ex);
            }
        });

        app.MapPost("/v1/images/generations/stream", async (ImageGenerationRequest req, IInferenceEngine engine, InferenceQueue queue, HttpContext ctx, CancellationToken ct) =>
        {
            if (req.Model is null)
            {
                await HartsyInferenceServiceExtensions.WriteErrorAsync(ctx, StatusCodes.Status400BadRequest, "Field 'model' is required.", "invalid_request_error");
                return;
            }

            ModelSpec spec = ModelResolver.Resolve(req.Model, modelPathArg: null, Modality.Image);
            ImageRequest imageRequest = ToImageRequest(req);
            await SseHelpers.RunAsync(ctx, queue, async (writer, jsonOptions) =>
            {
                Progress<StepPreview> progress = new Progress<StepPreview>(p =>
                    writer.TryWrite(SseHelpers.Event("progress", StepPreviewPayload.Create(p), jsonOptions)));
                // Runs inside the queue's held slot — call the service directly, not the GenerateAsync helper.
                ImageResult result = await engine.Images.GenerateAsync(spec, imageRequest, progress, ct);
                byte[] pngBytes = PngEncoder.Encode(result.Rgb, result.Width, result.Height);
                ArtifactPersistence.Save(pngBytes, imageRequest.Prompt, "png");
                writer.TryWrite(SseHelpers.Event("complete", new { b64_json = Convert.ToBase64String(pngBytes) }, jsonOptions));
            }, ct);
        });
    }

    // Adapter: OpenAI image DTO → the engine's native ImageRequest (carries only the fields OpenAI's schema
    // expresses; LoRA/ControlNet/etc. are native-route-only, per this file's class doc).
    internal static ImageRequest ToImageRequest(ImageGenerationRequest req)
    {
        if (req.Hartsy?.CacheWeightCasts is not null)
            throw new Microsoft.AspNetCore.Http.BadHttpRequestException("hartsy.cacheWeightCasts requires a chat request.");
        (int? width, int? height) = ParseSize(req.Size);
        return new ImageRequest
        {
            Memory = req.Hartsy?.Memory,
            Prompt = req.Prompt,
            NegativePrompt = req.NegativePrompt,
            Width = width,
            Height = height,
            Steps = req.Steps,
            CfgScale = req.CfgScale,
            Seed = req.Seed,
            ClipSkip = req.ClipSkip,
        };
    }

    // A missing or unparseable "size" leaves both null so the model family's native resolution applies.
    private static (int? width, int? height) ParseSize(string? size)
    {
        if (string.IsNullOrWhiteSpace(size)) return (null, null);
        string[] parts = size.Split('x', 'X');
        if (parts.Length == 2 && int.TryParse(parts[0], out int w) && int.TryParse(parts[1], out int h))
            return (w, h);
        return (null, null);
    }

    /// <summary>OpenAI <c>tool_choice</c>. <c>none</c> offers no tools at all (no tools block in the prompt, no calls parsed); unset and <c>auto</c> leave the model to decide; a named
    /// function forces that tool through the engine's force directive in the system turn, and the result reports only that tool's calls (a stream can still carry others). <c>required</c> would need the engine to constrain decoding
    /// to a call, which neither the Qwen4 reference encoder nor the engine can do, so it is refused rather than run as <c>auto</c>.</summary>
    /// <exception cref="ArgumentException">A value the engine cannot honour or does not know.</exception>
    internal static (bool Suppressed, string? ForcedTool) ParseToolChoice(JsonElement? choice)
    {
        switch (choice?.ValueKind)
        {
            case null or JsonValueKind.Null or JsonValueKind.Undefined:
                return (false, null);
            case JsonValueKind.String:
                return choice.Value.GetString() switch
                {
                    "none" => (true, null),
                    "auto" => (false, null),
                    "required" => throw new ArgumentException("tool_choice \"required\" is not supported: the engine cannot force the model to call some tool. Use \"auto\", \"none\", or name the function."),
                    string other => throw new ArgumentException($"tool_choice '{other}' is not one of none, auto or a named function."),
                    _ => throw new ArgumentException("tool_choice must be a string or a function object."),
                };
            case JsonValueKind.Object:
                string? type = choice.Value.TryGetProperty("type", out JsonElement t) ? t.GetString() : null;
                if (type != "function" || !choice.Value.TryGetProperty("function", out JsonElement fn)
                    || !fn.TryGetProperty("name", out JsonElement name) || name.ValueKind != JsonValueKind.String || string.IsNullOrEmpty(name.GetString()))
                {
                    throw new ArgumentException("tool_choice as an object must be {\"type\":\"function\",\"function\":{\"name\":...}}.");
                }
                return (false, name.GetString());
            default:
                throw new ArgumentException("tool_choice must be a string or a function object.");
        }
    }

    /// <summary>OpenAI chat request → native <see cref="TextRequest"/>: messages with their <c>tool_calls</c>/<c>tool_call_id</c>/<c>name</c>, sampling knobs, tools and tool choice.</summary>
    internal static TextRequest ToTextRequest(ChatCompletionRequest req)
    {
        (bool toolsSuppressed, string? forceToolId) = ParseToolChoice(req.ToolChoice);

        RefuseUnsupported(req);
        ImageBudget imageBudget = new();
        TextRequest request = new TextRequest
        {
            Memory = req.Hartsy?.Memory,
            CacheWeightCasts = req.Hartsy?.CacheWeightCasts,
            Messages = [.. req.Messages.Select(m => ToTextMessage(m, imageBudget))],
            Temperature = req.Temperature,
            TopP = req.TopP,
            TopK = req.TopK,
            MinP = req.MinP,
            RepetitionPenalty = req.RepetitionPenalty,
            PresencePenalty = req.PresencePenalty,
            FrequencyPenalty = req.FrequencyPenalty,
            PenaltyLastN = req.RepeatLastN,
            StopSequences = ParseStop(req.Stop),
            Seed = req.Seed.HasValue ? (long)req.Seed.Value : -1,
            ReasoningEffort = ParseReasoningEffort(req.ReasoningEffort),
            Loops = ParseLoops(req.Loops),
            EnableThinking = ResolveThinking(req.Thinking, req.ChatTemplateKwargs),
            User = req.User,
            Priority = ParsePriority(req.Priority),
            Greedy = req.Temperature is 0f,
            Tools = (!toolsSuppressed && req.Tools is { Count: > 0 })
                ? [.. req.Tools.Select(t => new ToolDefinition
                    {
                        Name = t.Function.Name,
                        Description = t.Function.Description,
                        JsonSchema = t.Function.Parameters.ValueKind == JsonValueKind.Undefined ? "{}"
                            : t.Function.Parameters.GetRawText(),
                    })]
                : null,
            ForceToolId = toolsSuppressed ? null : forceToolId,
        };
        // A limit the caller did not set stays unset, so a model with its own default (an image-to-SVG page) can fill it in.
        return (req.MaxTokens ?? req.MaxCompletionTokens) is int limit ? request with { MaxTokens = limit } : request;
    }

    /// <summary>OpenAI <c>stop</c>: a string or up to four strings; null or an empty value is no stop string.</summary>
    /// <exception cref="ArgumentException">The value is another type, has more than four strings, or an item is not a string.</exception>
    internal static IReadOnlyList<string>? ParseStop(JsonElement? stop)
    {
        switch (stop?.ValueKind)
        {
            case null or JsonValueKind.Null or JsonValueKind.Undefined:
                return null;
            case JsonValueKind.String:
                return stop.Value.GetString() is { Length: > 0 } one ? [one] : null;
            case JsonValueKind.Array:
                // Counted before empty strings are dropped, so the limit is OpenAI's.
                int count = stop.Value.GetArrayLength();
                if (count > 4) throw new ArgumentException($"stop takes at most 4 strings; this request has {count}.");
                List<string> all = [];
                foreach (JsonElement item in stop.Value.EnumerateArray())
                {
                    if (item.ValueKind != JsonValueKind.String) throw new ArgumentException("stop must be a string or an array of up to 4 strings.");
                    if (item.GetString() is { Length: > 0 } s) all.Add(s);
                }
                return all.Count == 0 ? null : all;
            default:
                throw new ArgumentException("stop must be a string or an array of up to 4 strings.");
        }
    }

    /// <summary>Refuses, by name, the OpenAI fields the engine cannot honour and a client would otherwise see silently ignored: more than one choice, logit bias and log-probabilities.</summary>
    /// <exception cref="ArgumentException">The request sets one of them to a non-default value.</exception>
    internal static void RefuseUnsupported(ChatCompletionRequest req)
    {
        if (req.N is { } n && n != 1)
            throw new ArgumentException($"n={n} is not supported: the engine returns one choice per request.");
        if (req.LogitBias is { ValueKind: JsonValueKind.Object } bias && bias.EnumerateObject().Any())
            throw new ArgumentException("logit_bias is not supported yet. Remove 'logit_bias'.");
        if ((req.MaxTokens ?? req.MaxCompletionTokens) is int maxTokens && maxTokens < 1)
            throw new ArgumentException($"max_tokens must be at least 1; got {maxTokens}.");
        if (req.Logprobs == true)
            throw new ArgumentException("logprobs is not supported on the chat route yet; /v1/native/text returns token scores. Remove 'logprobs'.");
    }

    // A role the chat templates do not know is refused, not read as the user: its text would reach the model under the wrong author. "developer" is OpenAI's new name for the system role.
    private static TextRole ParseRole(string role) => role.ToLowerInvariant() switch
    {
        "system" or "developer" => TextRole.System,
        "user" => TextRole.User,
        "assistant" => TextRole.Assistant,
        "tool" => TextRole.Tool,
        _ => throw new ArgumentException($"Message role '{role}' is not supported; use system, user, assistant or tool."),
    };

    /// <summary>One OpenAI message → native <see cref="TextMessage"/>, carrying an assistant turn's <c>tool_calls</c> and a tool turn's <c>tool_call_id</c>/<c>name</c>.</summary>
    /// <remarks>Array content keeps the order of its text parts, joined into one string, and of its images, in a separate list. A native message holds one text and its
    /// images apart, so where an image sat between text parts is lost.</remarks>
    internal static TextMessage ToTextMessage(ChatMessageDto m, ImageBudget? budget = null)
    {
        budget ??= new ImageBudget();
        List<NativeImageData> images = [];
        VideoClip? video = null;
        StringBuilder text = new();
        foreach (ChatContentPart part in m.Content?.Parts ?? Array.Empty<ChatContentPart>())
        {
            if (part.Type == "text")
                text.Append(part.Text ?? throw new HartsyInferenceException("A 'text' content part needs a string 'text'."));
            else if (part.Type == "image_url")
            {
                NativeImageData image = DecodeImageUrl(part.ImageUrl);
                budget.Take(image);
                images.Add(image);
            }
            else if (part.Type == "video_url")
            {
                if (video is not null)
                    throw new HartsyInferenceException("A message carries at most one 'video_url' part.");
                video = DecodeVideoUrl(part.VideoUrl);
            }
            else
                throw new HartsyInferenceException($"Content part type '{part.Type}' is not supported; use 'text', 'image_url' or 'video_url'.");
        }
        return new TextMessage
        {
            Role = ParseRole(m.Role),
            Content = m.Content?.Text ?? text.ToString(),
            Images = images.Count > 0 ? images : null,
            Video = video,
            ToolCalls = m.ToolCalls is { Count: > 0 } ? [.. m.ToolCalls.Select(ToNativeToolCall)] : null,
            ToolCallId = m.ToolCallId,
            Name = m.Name,
            ReasoningContent = m.ReasoningContent,
        };
    }

    /// <summary>Decodes a <c>data:</c> image URI's base64 payload. A remote URL is refused, since the server does not fetch images, and so is a payload that decodes
    /// to more than <see cref="MaxImageBytes"/>, or is a PNG whose header declares more decoded RGB than that.</summary>
    internal static NativeImageData DecodeImageUrl(string? url)
    {
        const string prefix = "data:";
        if (url is null || !url.StartsWith(prefix, StringComparison.OrdinalIgnoreCase))
            throw new HartsyInferenceException("Image URLs must be data: URIs; the server does not fetch remote images.");
        int comma = url.IndexOf(',');
        if (comma < 0 || !url[..comma].EndsWith(";base64", StringComparison.OrdinalIgnoreCase))
            throw new HartsyInferenceException("Image data URIs must be base64-encoded: data:<type>;base64,<data>.");
        // Every 4 base64 characters carry 3 bytes, so the size is known before anything is decoded. A line break in the payload makes this an over-estimate,
        // so only a payload right at the limit is refused early.
        long decodedBytes = (long)(url.Length - comma - 1) / 4 * 3;
        if (decodedBytes > MaxImageBytes)
            throw new HartsyInferenceException($"Image data decodes to about {decodedBytes} bytes, over the {MaxImageBytes}-byte (32 MiB) limit.");
        byte[] png;
        try
        {
            png = Convert.FromBase64String(url[(comma + 1)..].Trim());
        }
        catch (FormatException ex)
        {
            throw new HartsyInferenceException("Image data is not valid base64.", ex);
        }
        RefuseOversizedPng(png);
        try
        {
            return ImageDataCodec.DecodeUprightWithAlpha(png);
        }
        catch (Exception ex) when (ex is ArgumentException or NotSupportedException or InvalidDataException)
        {
            // The codec's refusals (not a PNG, a corrupt PNG) are the caller's to fix, so they are a 400.
            throw new HartsyInferenceException($"Image data could not be decoded: {ex.Message}", ex);
        }
    }

    /// <summary>Decodes a <c>data:video/&lt;type&gt;;base64,</c> URI into a clip for the engine's video path. A remote URL is refused, since the server
    /// does not fetch media, and so is a payload over <see cref="MaxVideoBytes"/>. The container type comes from the MIME subtype
    /// (<c>video/mp4</c> → <c>mp4</c>); ffmpeg probes the bytes, so it is only a hint.</summary>
    internal static VideoClip DecodeVideoUrl(string? url)
    {
        const string prefix = "data:";
        if (url is null || !url.StartsWith(prefix, StringComparison.OrdinalIgnoreCase))
            throw new HartsyInferenceException("Video URLs must be data: URIs; the server does not fetch remote videos.");
        int comma = url.IndexOf(',');
        if (comma < 0 || !url[..comma].EndsWith(";base64", StringComparison.OrdinalIgnoreCase))
            throw new HartsyInferenceException("Video data URIs must be base64-encoded: data:video/<type>;base64,<data>.");
        string mime = url[prefix.Length..comma][..^";base64".Length];
        if (!mime.StartsWith("video/", StringComparison.OrdinalIgnoreCase) || mime.Length == "video/".Length)
            throw new HartsyInferenceException($"A video_url must be a data:video/<type>;base64 URI; got '{(mime.Length == 0 ? "no media type" : mime)}'.");
        string format = mime["video/".Length..];
        long decodedBytes = (long)(url.Length - comma - 1) / 4 * 3;
        if (decodedBytes > MaxVideoBytes)
            throw new HartsyInferenceException($"Video data decodes to about {decodedBytes} bytes, over the {MaxVideoBytes}-byte (128 MiB) limit.");
        try
        {
            // Decoded straight from the URI's characters: a substring of the payload would be a second ~170 MB string at the limit.
            byte[] buffer = GC.AllocateUninitializedArray<byte>((int)Math.Min(decodedBytes + 3, int.MaxValue));
            if (!Convert.TryFromBase64Chars(url.AsSpan(comma + 1), buffer, out int written))
                throw new FormatException("The payload is not valid base64.");
            return new VideoClip { Data = written == buffer.Length ? buffer : buffer.AsSpan(0, written).ToArray(), Format = format };
        }
        catch (FormatException ex)
        {
            throw new HartsyInferenceException("Video data is not valid base64.", ex);
        }
    }

    /// <summary>Refuses a PNG whose header declares more than <see cref="MaxImageBytes"/> of decoded RGB (3 bytes a pixel), before the decoder allocates it: a small
    /// compressed file can declare a canvas far larger than its size. Bytes without a PNG header are left to the codec, which names the format it reads.</summary>
    internal static void RefuseOversizedPng(ReadOnlySpan<byte> png)
    {
        if (png.Length < 24 || !png[..8].SequenceEqual(PngSignature) || !png.Slice(12, 4).SequenceEqual("IHDR"u8))
            return;
        ulong width = BinaryPrimitives.ReadUInt32BigEndian(png[16..]);
        ulong height = BinaryPrimitives.ReadUInt32BigEndian(png[20..]);
        if (width * height > (ulong)MaxImageBytes / 3)
            throw new HartsyInferenceException($"Image is {width}x{height} pixels, which decodes to more than the {MaxImageBytes}-byte (32 MiB) limit. Send a smaller image.");
    }

    private static ReadOnlySpan<byte> PngSignature => [0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A];

    /// <summary>The decoded image bytes a chat request has taken so far. Each image is counted as it decodes, so a request decodes to at most the budget plus one image.</summary>
    internal sealed class ImageBudget
    {
        private long _taken;

        /// <summary>Counts <paramref name="image"/> against the request, or refuses it when the request's images would exceed <see cref="MaxRequestImageBytes"/>.</summary>
        public void Take(NativeImageData image)
        {
            _taken += image.Rgb.Length;
            if (_taken > MaxRequestImageBytes)
                throw new HartsyInferenceException($"The images in one request decode to more than {MaxRequestImageBytes / (1024 * 1024)} MiB together. Send fewer or smaller images.");
        }
    }

    /// <summary>The <c>loops</c> body field: null when absent, else a positive count (the model's own maximum is enforced at generation).</summary>
    internal static int? ParseLoops(int? loops) => loops switch
    {
        null => null,
        >= 1 => loops,
        _ => throw new ArgumentException("loops must be a positive integer (the recurrent-block pass count of a looped model)."),
    };

    /// <summary>OpenAI <c>reasoning_effort</c>: a name the engine defines (<c>low</c>, <c>high</c>, <c>max</c>) or an integer in [1, 100]. A string or a number is read
    /// by <see cref="EncodeOptions.ParseReasoningEffort"/>, the parser the CLI uses; anything else is the caller's error.</summary>
    internal static int? ParseReasoningEffort(JsonElement? value) => value?.ValueKind switch
    {
        null or JsonValueKind.Null => null,
        JsonValueKind.String => EncodeOptions.ParseReasoningEffort(value.Value.GetString()!),
        // The number as written: only plain digits are an integer effort, so 1.5 and 1e2 are refused.
        JsonValueKind.Number => EncodeOptions.ParseReasoningEffort(value.Value.GetRawText()),
        _ => throw new ArgumentException($"reasoning_effort must be a name (low, high, max) or an integer in [1, {EncodeOptions.MaxReasoningEffort}]."),
    };

    /// <summary>OpenAI <c>thinking</c>: <c>enabled</c> or <c>disabled</c>. Unset leaves the template's default.</summary>
    internal static bool? ParseThinking(ChatThinkingDto? thinking) => thinking?.Type switch
    {
        null => null,
        "enabled" => true,
        "disabled" => false,
        _ => throw new ArgumentException($"thinking.type must be 'enabled' or 'disabled', not '{thinking!.Type}'."),
    };

    /// <summary>The reasoning switch a request asks for: the OpenAI <c>thinking</c> field when it is set, otherwise the
    /// llama.cpp-style <c>chat_template_kwargs.enable_thinking</c>. Neither set leaves the template's default.</summary>
    internal static bool? ResolveThinking(ChatThinkingDto? thinking, ChatTemplateKwargsDto? kwargs) => ParseThinking(thinking) ?? kwargs?.EnableThinking;

    /// <summary>OpenAI-style <c>priority</c>: <c>low</c>, <c>normal</c> or <c>high</c>. Unset is normal.</summary>
    internal static RequestPriority? ParsePriority(string? priority) => priority switch
    {
        null => null,
        "low" => RequestPriority.Low,
        "normal" => RequestPriority.Normal,
        "high" => RequestPriority.High,
        _ => throw new ArgumentException($"priority must be 'low', 'normal' or 'high', not '{priority}'."),
    };

    internal static NativeToolCall ToNativeToolCall(ChatToolCallDto call) => new NativeToolCall
    {
        Id = call.Id,
        Name = call.Function.Name ?? "",
        Arguments = string.IsNullOrEmpty(call.Function.Arguments) ? "{}" : call.Function.Arguments,
    };

    internal static ChatToolCallDto ToToolCallDto(NativeToolCall call, int? index = null) => new ChatToolCallDto
    {
        Id = string.IsNullOrEmpty(call.Id) ? $"call_{Guid.NewGuid():N}" : call.Id,
        Index = index,
        Function = new ChatToolCallFunctionDto { Name = call.Name, Arguments = call.Arguments },
    };

    /// <summary>The assistant turn a non-streaming completion returns: the answer in <c>content</c>, any reasoning the model wrote first in
    /// <c>reasoning_content</c>, and any tool calls.</summary>
    internal static ChatMessageDto ToAssistantMessage(TextResult result) => new ChatMessageDto
    {
        Role = "assistant",
        // OpenAI sets content null (not "") when a tool call is present; a call cut by the token limit is the end of the content, so it is kept.
        Content = result.ToolCall is null || result.ToolCallTruncated ? result.Text : null,
        ReasoningContent = string.IsNullOrEmpty(result.Reasoning) ? null : result.Reasoning,
        ToolCalls = result.ToolCalls is { Count: > 0 } calls ? [.. calls.Select(c => ToToolCallDto(c))] : null,
    };

    // OpenAI's finish_reason vocabulary has no slot for Cancelled/Error — both collapse to "stop" (best-effort
    // compat) rather than inventing a non-standard value a client SDK won't recognize.
    internal static string ToFinishReason(StopReason stop) => stop switch
    {
        StopReason.Length => "length",
        StopReason.ToolCall => "tool_calls",
        _ => "stop",
    };

    // OpenAI's real wire format has no "event:" line, just "data: {...}\n\n" — unlike SseHelpers.Event's named
    // frames (a HartsyInference-native convenience for the /v1/native/* routes), so this stays a plain data frame.
    private static string RawDataFrame(object data, JsonSerializerOptions options) =>
        $"data: {JsonSerializer.Serialize(data, options)}\n\n";
}
