using System.Diagnostics;
using System.Globalization;
using System.Text;
using HartsyInference.Audio.Io;
using HartsyInference.Cli.Commands;
using HartsyInference.Cli.Infra;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Diagnostics;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Numerics;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Recipes.Image;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.Engine.Services;
using HartsyInference.Engine.Worlds;
using HartsyInference.LLM.ChatTemplates;
using HartsyInference.ThreeD.Io;
using HartsyInference.Vision.Codec;
using HartsyInference.WorldViewer;
using HartsyInference.WorldViewer.Avalonia;
using HartsyInference.Core.Memory.Vram;
using Spectre.Console;

namespace HartsyInference.Cli.Dispatch;

/// <summary>Maps the CLI's flag bag onto typed per-modality services and adapts each result into a <see cref="GeneratedArtifact"/>.</summary>
/// <remarks>This is the CLI's only generation entry point: one <c>switch</c> over <see cref="Modality"/>, one typed request built
/// per branch.</remarks>
public static class GenerationDispatch
{

    /// <summary>Checks the request the run will build, before the model is fetched: a modality whose service can refuse a request without a
    /// model throws here, so a refusal costs no download. The other modalities have no pre-check and return.</summary>
    public static void Validate(IInferenceEngine engine, ModelSpec spec, string prompt, ParamState parameters) =>
        Validate(engine, spec, prompt, parameters, out _);

    /// <summary>Keep the validated reference recordings and turn files for this one dispatch.</summary>
    internal static void Validate(IInferenceEngine engine, ModelSpec spec, string prompt, ParamState parameters, out SpeechRequest? speech)
    {
        ArgumentNullException.ThrowIfNull(engine);
        ArgumentNullException.ThrowIfNull(spec);
        ArgumentNullException.ThrowIfNull(parameters);
        speech = null;
        if (spec.Modality == Modality.Music)
        {
            engine.Music.Validate(spec, BuildMusicRequest(prompt, parameters), parameters.GetBool("score-only", false));
        }
        if (spec.Modality == Modality.LiveMusic)
        {
            engine.LiveMusic.Validate(spec, LiveMusicDispatch.Request(prompt, parameters));
        }
        if (spec.Modality == Modality.Speech && !parameters.GetBool("duplex", false))
        {
            speech = BuildSpeechRequest(prompt, parameters);
            engine.Speech.Validate(spec, speech);
        }
        bool chained = spec.Modality == Modality.Video && parameters.GetStringOrNull("restore") is not null;
        if ((spec.Modality == Modality.Restore || chained) && engine.Restore is RestoreService restore)
            restore.ValidateMemory(BuildRestoreRequest(parameters, chained));
    }

    /// <summary>Runs one generation for <paramref name="spec"/>.</summary>
    /// <remarks><paramref name="prompt"/> is the text prompt for the generative modalities and an input file path for
    /// transcribe / vision / 3d / world. Frame sequences (video, world) are written under <paramref name="outputDir"/>
    /// as they have no single-file artifact.</remarks>
    public static Task<GeneratedArtifact> RunAsync(
        IInferenceEngine engine,
        ModelSpec spec,
        string prompt,
        ParamState parameters,
        string? outputDir,
        bool quiet,
        CancellationToken cancel) => RunAsync(engine, spec, prompt, parameters, outputDir, quiet, null, cancel);

    /// <summary>Run with any speech request prepared before model acquisition.</summary>
    internal static async Task<GeneratedArtifact> RunAsync(IInferenceEngine engine, ModelSpec spec, string prompt,
        ParamState parameters, string? outputDir, bool quiet, SpeechRequest? speech, CancellationToken cancel)
    {
        ArgumentNullException.ThrowIfNull(engine);
        ArgumentNullException.ThrowIfNull(spec);
        ArgumentNullException.ThrowIfNull(parameters);
        return spec.Modality switch
        {
            Modality.Image => await ImageAsync(engine, spec, prompt, parameters, quiet, cancel).ConfigureAwait(false),
            Modality.Text => await TextAsync(engine, spec, prompt, parameters, quiet, cancel).ConfigureAwait(false),
            Modality.Speech => await SpeechAsync(engine, spec, prompt, parameters, speech, cancel).ConfigureAwait(false),
            Modality.Music => await MusicAsync(engine, spec, prompt, parameters, quiet, cancel).ConfigureAwait(false),
            Modality.Transcribe => await TranscribeAsync(engine, spec, prompt, parameters, cancel).ConfigureAwait(false),
            Modality.Vision => await VisionAsync(engine, spec, prompt, parameters, outputDir, cancel).ConfigureAwait(false),
            Modality.Video => await VideoAsync(engine, spec, prompt, parameters, outputDir, quiet, cancel).ConfigureAwait(false),
            Modality.Mesh => await MeshAsync(engine, spec, prompt, parameters, quiet, cancel).ConfigureAwait(false),
            Modality.World => await WorldAsync(engine, spec, prompt, parameters, outputDir, quiet, cancel).ConfigureAwait(false),
            Modality.VoiceConvert => await VoiceConvertAsync(engine, spec, prompt, parameters, cancel).ConfigureAwait(false),
            Modality.Fx => await FxAsync(engine, spec, prompt, parameters, outputDir, cancel).ConfigureAwait(false),
            Modality.Restore => await RestoreAsync(engine, spec, prompt, parameters, outputDir, quiet, cancel).ConfigureAwait(false),
            Modality.Signal => await SignalAsync(engine, spec, prompt, parameters, quiet, cancel).ConfigureAwait(false),
            Modality.LiveMusic => await LiveMusicDispatch.RenderAsync(engine, spec, prompt, parameters, quiet, cancel).ConfigureAwait(false),
            _ => throw new NotSupportedException($"The '{Modalities.ToCliName(spec.Modality)}' modality has no CLI dispatch."),
        };
    }

    /// <summary>Encodes a <c>.npy</c> recording (channels x samples) through <see cref="ISignalService"/>; the tokens are saved as a <c>.npy</c> with the register tokens beside them.</summary>
    private static async Task<GeneratedArtifact> SignalAsync(
        IInferenceEngine engine, ModelSpec spec, string prompt, ParamState parameters, bool quiet, CancellationToken cancel)
    {
        string path = prompt.Trim().Trim('"');
        if (!File.Exists(path))
        {
            throw new FileNotFoundException($"Recording not found: {path}");
        }
        double[] samples = NpyFile.ReadFloat64(await File.ReadAllBytesAsync(path, cancel).ConfigureAwait(false), out int[] shape);
        if (shape.Length != 2)
        {
            throw new ArgumentException($"The recording must be a 2-D array (channels x samples); {path} has {shape.Length} dimension(s).");
        }
        double[][] channels = new double[shape[0]][];
        for (int c = 0; c < channels.Length; c++)
        {
            channels[c] = samples.AsSpan(c * shape[1], shape[1]).ToArray();
        }
        float[][]? positions = null;
        if (parameters.Get("positions") is { Length: > 0 } positionsPath)
        {
            double[] flat = NpyFile.ReadFloat64(await File.ReadAllBytesAsync(positionsPath, cancel).ConfigureAwait(false), out int[] positionShape);
            if (positionShape.Length != 2 || positionShape[1] != 3 || positionShape[0] != channels.Length)
            {
                throw new ArgumentException($"Positions must be {channels.Length} x 3 (MNI305 metres); {positionsPath} is {string.Join('x', positionShape)}.");
            }
            positions = new float[channels.Length][];
            for (int c = 0; c < positions.Length; c++)
            {
                positions[c] = [(float)flat[c * 3], (float)flat[c * 3 + 1], (float)flat[c * 3 + 2]];
            }
        }
        SignalEmbedRequest request = new SignalEmbedRequest
        {
            Device = parameters.Get("device") ?? "eeg",
            SampleRateHz = parameters.GetDoubleOrNull("sample-rate") ?? throw new ArgumentException("--sample-rate is required."),
            Channels = channels,
            Positions = positions,
            WindowSeconds = parameters.GetDoubleOrNull("window"),
            HopSeconds = parameters.GetDoubleOrNull("hop"),
            Preprocess = parameters.GetBool("preprocess", true),
        };
        ConsoleStepProgress? progress = quiet ? null : new ConsoleStepProgress("window");
        SignalEmbedResult result;
        try
        {
            result = await engine.Signals.EmbedAsync(spec, request, progress, cancel).ConfigureAwait(false);
        }
        finally
        {
            progress?.Finish();
        }

        GeneratedArtifact artifact = new GeneratedArtifact
        {
            Kind = ArtifactKind.Data,
            Extension = "npy",
            FileBytes = NpyFile.Float32(result.Tokens, [result.Windows, result.Channels, result.Patches, result.Width]),
            Companions = [("registers.npy", NpyFile.Float32(result.RegisterTokens, [result.Windows, result.Registers, result.Width]))],
            SlugHint = Path.GetFileNameWithoutExtension(path),
            Text = $"{result.Windows} window(s) x {result.Channels} channel(s) x {result.Patches} patches x {result.Width}. {result.Notice}",
        };
        artifact.Meta["tokens"] = $"{result.Windows}x{result.Channels}x{result.Patches}x{result.Width}";
        artifact.Meta["rate"] = result.SampleRateHz.ToString("R", CultureInfo.InvariantCulture);
        return artifact;
    }

    /// <summary>Text-to-image through <see cref="IImagesService"/>; the RGB result is PNG-encoded for saving and kept raw for preview.</summary>
    private static async Task<GeneratedArtifact> ImageAsync(
        IInferenceEngine engine, ModelSpec spec, string prompt, ParamState parameters, bool quiet, CancellationToken cancel)
    {
        // Every tunable the user did not set stays null so the engine fills it from the family's official defaults.
        ImageRequest request = new ImageRequest
        {
            Prompt = prompt,
            NegativePrompt = parameters.Get("negative"),
            Width = parameters.GetIntOrNull("width"),
            Height = parameters.GetIntOrNull("height"),
            Steps = parameters.GetIntOrNull("steps"),
            CfgScale = parameters.GetFloatOrNull("cfg"),
            FluxGuidance = parameters.GetFloatOrNull("flux-guidance"),
            TrueCfgScale = parameters.GetFloatOrNull("true-cfg"),
            Sampler = parameters.GetStringOrNull("sampler"),
            Loras = BuildLoraStack(parameters),
            Scheduler = parameters.GetStringOrNull("scheduler"),
            SigmaShift = parameters.GetDoubleOrNull("sigma-shift"),
            Vram = ParseVramOverrides(parameters),
            Seed = parameters.GetInt("seed", -1),
            InstructPix2PixCfg = parameters.GetDoubleOrNull("ip2p-cfg"),
            RemoveBackground = parameters.GetBool("remove-background", false) ? true : null,
            RemoveBackgroundModel = parameters.GetStringOrNull("remove-background-model"),
            // SwarmUI's own default is on (UserInput.Get(T2IParamTypes.ModelSpecificEnhancements, true)), so the
            // flag turns the extras OFF rather than on.
            ModelSpecificEnhancements = !parameters.GetBool("no-model-enhancements", false),
            Img2Img = BuildImg2Img(parameters, spec),
            Inpaint = BuildInpaint(parameters),
            IpAdapter = SplitPaths(parameters.GetStringOrNull("prompt-images")) is { Length: > 0 } promptPaths
                ? new IpAdapter { PromptImages = [.. promptPaths.Select(LoadImage)] } : null,
            ReferenceImages = SplitPaths(parameters.GetStringOrNull("reference-images")) is { Length: > 0 } refPaths
                ? [.. refPaths.Select(LoadImage)] : null,
            Components = BuildImageComponents(parameters, spec),
            Extra = BuildImageExtra(parameters),
        };

        ConsoleStepProgress? progress = quiet ? null
            : new ConsoleStepProgress("denoise", parameters.Get("preview-output"));
        ImageResult result;
        try
        {
            result = await engine.Images.GenerateAsync(spec, request, progress, cancel).ConfigureAwait(false);
        }
        finally
        {
            progress?.Finish();
        }

        GeneratedArtifact artifact = new GeneratedArtifact
        {
            Kind = ArtifactKind.Image,
            FileBytes = PngEncoder.Encode(result.Rgb, result.HasAlpha ? result.Alpha : null, result.Width, result.Height),
            Extension = "png",
            Text = $"{result.Width}x{result.Height} image (seed {result.Seed})"
                + (result.Layers is { Count: > 0 } layers ? $", {layers.Count} layers" : ""),
            PreviewRgb = result.Rgb,
            PreviewWidth = result.Width,
            PreviewHeight = result.Height,
            Companions = Companions(result),
        };
        artifact.Meta["size"] = $"{result.Width}x{result.Height}";
        artifact.Meta["seed"] = result.Seed.ToString(CultureInfo.InvariantCulture);
        // The step count reported is the one the pipeline actually ran (its own meta), since an unset --steps resolves
        // to the family's official default inside the engine.
        CopyMeta(result.Meta, artifact);
        return artifact;
    }

    /// <summary>A layered result's layers as RGBA PNG companions <c>layer-00.png</c> (bottom) onward, written next to the
    /// composite; empty for a single-layer result.</summary>
    /// <remarks>A result with depth beside its image (Iris-Z <c>rgbd</c>) adds <c>depth.png</c>, the colour-coded depth map.</remarks>
    internal static IReadOnlyList<(string Suffix, byte[] Bytes)> Companions(ImageResult result)
    {
        List<(string Suffix, byte[] Bytes)> companions = result.Layers is not { Count: > 0 } layers ? []
            : layers.Select(l => ($"layer-{l.Index:D2}.png", PngEncoder.Encode(l.Rgb, l.Alpha, l.Width, l.Height))).ToList();
        if (HartsyInference.Engine.Features.DepthImage.Companion(result) is { } depthRgb)
        {
            companions.Add(("depth.png", PngEncoder.Encode(depthRgb, null, result.Width, result.Height)));
        }
        return companions;
    }

    /// <summary>The token ids of a <c>--scores-out</c> TSV, in order (its <c>token_id</c> column).</summary>
    private static int[] ReadScoredTokenIds(string path)
    {
        string[] lines = File.ReadAllLines(path);
        if (lines.Length < 2 || lines[0].Split('\t') is not [_, "token_id", ..])
            throw new FormatException($"{path} is not a --scores-out TSV (header 'index\ttoken_id\t...').");
        return [.. lines.Skip(1).Where(l => l.Length > 0).Select(l => int.Parse(l.Split('\t')[1], CultureInfo.InvariantCulture))];
    }

    /// <summary>Writes one row per completion token; log-probabilities round-trip exactly ("R"), so two runs compare bit for bit.</summary>
    private static void WriteTokenScores(string path, IReadOnlyList<TokenLogProb> scores)
    {
        StringBuilder sb = new("index\ttoken_id\tlogprob\ttop_id\ttop_logprob\n");
        for (int i = 0; i < scores.Count; i++)
        {
            TokenLogProb s = scores[i];
            sb.Append(CultureInfo.InvariantCulture, $"{i}\t{s.TokenId}\t{s.LogProb.ToString("R", CultureInfo.InvariantCulture)}\t{s.TopTokenId}\t{s.TopLogProb.ToString("R", CultureInfo.InvariantCulture)}\n");
        }
        File.WriteAllText(path, sb.ToString());
    }

    /// <summary>The token limit the CLI sets on a text request, or null to leave it to the engine: the length of a forced reply, else the one the caller
    /// chose with <c>--max-tokens</c>, else 256, except for a model that writes long replies by nature, which fills in its own. The seeded 256 of the
    /// parameter table is not a choice.</summary>
    internal static int? RequestedLimit(ParamState parameters, int forcedCount, bool returnsSvg)
    {
        if (forcedCount > 0)
            return forcedCount;
        if (parameters.WasChosen("max-tokens") && parameters.GetIntOrNull("max-tokens") is int chosen)
            return chosen;
        return returnsSvg ? null : 256;
    }

    /// <summary>Turns a stream's failed end into the exception the one-shot path would have thrown, so the CLI reports it and exits non-zero:
    /// an error (a refusal included) as <see cref="InvalidOperationException"/> with the engine's message, a cancellation as <see cref="OperationCanceledException"/>.</summary>
    internal static void ThrowIfFailed(StopReason stop, string? message, Exception? fault = null)
    {
        // A reply the model wrote but the engine could not use keeps its type, so the caller can save the reply.
        if (stop == StopReason.Error && fault is UnusableReplyException unusable) throw unusable;
        if (stop == StopReason.Error) throw new InvalidOperationException(string.IsNullOrEmpty(message) ? "Text generation failed." : message);
        if (stop == StopReason.Cancelled) throw new OperationCanceledException();
    }

    /// <summary>Resolve the same conversation, images, template switches and completion budget for planning and generation.</summary>
    internal static TextRequest BuildTextRequest(ParamState parameters, string prompt, bool returnsSvg)
    {
        double? temperature = parameters.GetDoubleOrNull("temperature");
        List<ImageData> images = [];
        if (parameters.GetStringOrNull("image") is { Length: > 0 } imagePaths)
        {
            foreach (string path in imagePaths.Split('\n', StringSplitOptions.RemoveEmptyEntries))
                images.Add(LoadUprightImage(path));
        }
        IReadOnlyList<TextMessage>? conversation = null;
        IReadOnlyList<ToolDefinition>? conversationTools = null;
        if (parameters.GetStringOrNull("messages-file") is { Length: > 0 } messagesFile)
        {
            (conversation, conversationTools) = MessagesFile.Load(messagesFile, prompt);
            if (parameters.GetStringOrNull("system") is { Length: > 0 } && conversation[0].Role == TextRole.System)
                throw new ArgumentException("--system cannot be combined with a conversation that opens with its own system message.");
        }
        string? scoresOut = parameters.GetStringOrNull("scores-out");
        IReadOnlyList<int>? forced = parameters.GetStringOrNull("teacher-force") is { Length: > 0 } forcePath ? ReadScoredTokenIds(forcePath) : null;
        TextRequest request = new TextRequest
        {
            // "cuda:0" pins an ordinal; the composite "cuda:0+cuda:1" form requests the LLM layer split
            // (TextService.LoadSharded) — layers pooled across both cards by free VRAM.
            Device = parameters.GetStringOrNull("device"),
            Tools = conversationTools,
            Messages = conversation ??
            [
                new TextMessage
                {
                    Role = TextRole.User, Content = prompt, Images = images.Count > 0 ? images : null,
                    Video = parameters.GetStringOrNull("video") is { } videoPath
                        ? new VideoClip { Data = File.ReadAllBytes(videoPath), Format = Path.GetExtension(videoPath).TrimStart('.') }
                        : null,
                    VideoFrames = parameters.GetStringOrNull("frames-dir") is { } framesDir
                        ? FolderFrames(framesDir, parameters.GetDoubleOrNull("frame-fps") ?? 1.0)
                        : null,
                },
            ],
            VideoFps = parameters.GetDoubleOrNull("video-fps"),
            VideoMaxFrames = parameters.GetIntOrNull("video-max-frames"),
            SystemPrompt = parameters.GetStringOrNull("system"),
            ForcedTokenIds = forced,
            ReturnTokenScores = scoresOut is not null,
            Temperature = temperature,
            TopP = parameters.GetDoubleOrNull("top-p"),
            TopK = parameters.GetIntOrNull("top-k"),
            MinP = parameters.GetDoubleOrNull("min-p"),
            RepetitionPenalty = parameters.GetDoubleOrNull("repetition-penalty"),
            StopSequences = parameters.GetStringOrNull("stop") is { Length: > 0 } stopJson ? System.Text.Json.JsonSerializer.Deserialize<string[]>(stopJson) : null,
            PresencePenalty = parameters.GetDoubleOrNull("presence-penalty"),
            FrequencyPenalty = parameters.GetDoubleOrNull("frequency-penalty"),
            PenaltyLastN = parameters.GetIntOrNull("repeat-last-n"),
            Seed = parameters.GetInt("seed", -1),
            Greedy = temperature is <= 0,
            GraphDecode = parameters.GetBool("graph-decode", false) ? true : null,
            EnableThinking = parameters.GetStringOrNull("thinking") is { Length: > 0 } thinking ? bool.Parse(thinking) : null,
            ReasoningEffort = ParseReasoningEffort(parameters.GetStringOrNull("reasoning-effort")),
            Loops = parameters.GetIntOrNull("loops"),
            // TextService.LoadInto only checks LowVramQuant for non-empty (a bool-shaped toggle, not an actual
            // target quant selector), so any non-empty sentinel works here — see its doc comment.
            LowVramQuant = parameters.GetBool("low-vram-quant", false) ? "on" : null,
            WeightPrecision = parameters.GetStringOrNull("precision"),
            AlwaysFreeMemory = parameters.GetBool("always-free-memory", false) ? true : null,
            Placement = parameters.GetStringOrNull("placement"),
            CacheWeightCasts = parameters.GetBoolOrNull("cache-weight-casts"),
            Memory = parameters.Memory,
        };
        // A model that writes long replies by nature (image to SVG) fills in its own limit when none is given.
        int? requestedLimit = RequestedLimit(parameters, forced?.Count ?? 0, returnsSvg);
        if (requestedLimit is int limit)
            request = request with { MaxTokens = limit };
        return request;
    }

    /// <summary>Chat completion through <see cref="ITextService"/>; streams live unless <c>--quiet</c> takes the one-shot path. A streamed reply prints the
    /// model's reasoning dimmed under a <c>thinking</c> rule, then the answer under an <c>answer</c> rule; <c>--hide-thinking</c> prints the answer only.</summary>
    private static async Task<GeneratedArtifact> TextAsync(
        IInferenceEngine engine, ModelSpec spec, string prompt, ParamState parameters, bool quiet, CancellationToken cancel)
    {
        if (parameters.GetBool("realtime", false))
            return await RealtimeDispatch.RunAsync(engine, spec, prompt, parameters, quiet, cancel).ConfigureAwait(false);
        bool returnsSvg = TextService.ReturnsSvg(spec.LocalPath);
        TextRequest request = BuildTextRequest(parameters, prompt, returnsSvg);
        string? scoresOut = parameters.GetStringOrNull("scores-out");
        IReadOnlyList<string>? removed = null;
        string? rawText = null;
        StringBuilder text = new StringBuilder();
        StopReason stop = StopReason.Stop;
        TextUsage? usage = null;
        // A path that does not time its decode still gets a rate: streamed pieces after the first (the first carries the prefill).
        System.Diagnostics.Stopwatch decodeClock = new();
        int pieces = 0;
        if (quiet || scoresOut is not null)
        {
            // Scores ride the one-shot result, so a scored run takes this path even without --quiet.
            TextResult result = await engine.Text.GenerateAsync(spec, request, cancel).ConfigureAwait(false);
            text.Append(result.Text);
            removed = result.Removed;
            rawText = result.RawText;
            stop = result.Stop;
            usage = result.Usage;
            if (scoresOut is not null)
                WriteTokenScores(scoresOut, result.TokenScores ?? []);
        }
        else
        {
            // Piped output carries the answer only, so the reasoning never mixes into it.
            bool showThinking = !parameters.GetBool("hide-thinking", false) && !Console.IsOutputRedirected;
            bool inThinking = false;
            await foreach (TextChunk chunk in engine.Text.StreamAsync(spec, request, cancel).ConfigureAwait(false))
            {
                switch (chunk.Kind)
                {
                    case TextChunkKind.Reasoning when chunk.Text is { Length: > 0 } thought:
                        if (pieces++ == 0) decodeClock.Start();
                        if (!showThinking) break;
                        if (!inThinking) AnsiConsole.Write(new Rule("[grey]thinking[/]").LeftJustified().RuleStyle("grey"));
                        inThinking = true;
                        // Model text goes through Spectre escaped: a bracket in it is not markup.
                        AnsiConsole.Markup($"[dim]{Markup.Escape(thought)}[/]");
                        break;
                    case TextChunkKind.Chunk when chunk.Text is { Length: > 0 } piece:
                        if (inThinking)
                        {
                            Console.WriteLine();
                            AnsiConsole.Write(new Rule("[grey]answer[/]").LeftJustified().RuleStyle("grey"));
                            inThinking = false;
                        }
                        text.Append(piece);
                        Console.Write(piece);
                        if (pieces++ == 0) decodeClock.Start();
                        break;
                    case TextChunkKind.Result when chunk.Text is not null:
                        text.Clear();
                        text.Append(chunk.Text);
                        removed = chunk.Removed;
                        rawText = chunk.RawText;
                        break;
                    case TextChunkKind.StopReason when chunk.Stop is { } reason:
                        ThrowIfFailed(reason, chunk.Text, chunk.Fault);
                        stop = reason;
                        break;
                    case TextChunkKind.Usage when chunk.Usage is { } counted:
                        usage = counted;
                        break;
                    default:
                        break;
                }
            }
            // A stream that ends inside the reasoning leaves the line open.
            if (inThinking) Console.WriteLine();
        }

        GeneratedArtifact artifact = new GeneratedArtifact
        {
            Kind = ArtifactKind.Text,
            Text = text.ToString(),
            // Only an image-to-SVG model's reply is saved as a .svg file, and only when it is one well-formed document.
            Extension = returnsSvg && LLM.OutputParsing.SvgOutput.IsDocument(text.ToString()) ? "svg" : "txt",
            Streamed = !quiet,
            // The reply as the model wrote it goes beside a cleaned one, as <name>.raw.txt.
            Companions = rawText is null ? [] : [("raw.txt", new System.Text.UTF8Encoding(false).GetBytes(rawText))],
            SlugHint = parameters.GetStringOrNull("messages-file") is { Length: > 0 } && prompt.Length == 0 ? Path.GetFileNameWithoutExtension(parameters.Get("messages-file")) : null,
        };
        artifact.Meta["stopped_on"] = stop.ToString().ToLowerInvariant();
        if (removed is { Count: > 0 })
            artifact.Meta["svg_removed"] = string.Join("; ", removed);
        if (usage is { } u)
            AddUsageMeta(artifact.Meta, u);
        if (!artifact.Meta.ContainsKey("decode_tok_s") && pieces > 1 && decodeClock.Elapsed.TotalSeconds > 0)
            artifact.Meta["decode_tok_s"] = ((pieces - 1) / decodeClock.Elapsed.TotalSeconds).ToString("F1", CultureInfo.InvariantCulture);
        return artifact;
    }

    /// <summary>The lines a text run prints after its answer for <paramref name="u"/>: token counts, rates, and a reply cut inside a tool
    /// call.</summary>
    internal static void AddUsageMeta(Dictionary<string, string> meta, TextUsage u)
    {
        meta["prompt_tokens"] = u.PromptTokens.ToString(CultureInfo.InvariantCulture);
        meta["completion_tokens"] = u.CompletionTokens.ToString(CultureInfo.InvariantCulture);
        if (u.CachedPromptTokens > 0) meta["cached_prompt_tokens"] = u.CachedPromptTokens.ToString(CultureInfo.InvariantCulture);
        if (u.PrefillMilliseconds > 0)
        {
            // Time to first token on the model: templating, tokenizing and a queue wait are not in it.
            meta["ttft_ms"] = u.PrefillMilliseconds.ToString("F0", CultureInfo.InvariantCulture);
            meta["prompt_tok_s"] = u.PromptTokensPerSecond.ToString("F1", CultureInfo.InvariantCulture);
        }
        if (u.DecodeMilliseconds > 0) meta["decode_tok_s"] = u.DecodeTokensPerSecond.ToString("F1", CultureInfo.InvariantCulture);
        // The reply ended inside a tool call: its text is the end of the answer printed above, not a call.
        if (u.ToolCallTruncated) meta["tool_call_truncated"] = "true";
    }

    /// <summary>Text-to-speech through <see cref="ISpeechService"/>; cloning models read an optional <c>reference</c> path.</summary>
    /// <remarks>F5-style models also read <c>ref-text</c> alongside <c>reference</c>. Fish Audio Drama 3 reads <c>references</c> and
    /// <c>history</c> turn files (<see cref="SpeechTurnFile"/>) and writes the take's turns to <c>save-turns</c>.</remarks>
    private static async Task<GeneratedArtifact> SpeechAsync(
        IInferenceEngine engine, ModelSpec spec, string prompt, ParamState parameters, SpeechRequest? prepared, CancellationToken cancel)
    {
        if (parameters.GetBool("duplex", false))
            return await DuplexDispatch.RunAsync(engine, spec, parameters, cancel).ConfigureAwait(false);
        SpeechRequest request = prepared ?? BuildSpeechRequest(prompt, parameters);
        AudioResult result = await engine.Speech.SynthesizeAsync(spec, request, cancel).ConfigureAwait(false);
        GeneratedArtifact artifact = AudioArtifact(result, "speech");
        if (parameters.GetStringOrNull("save-turns") is { } turnsPath)
        {
            if (result.Turns is not { Count: > 0 } turns)
            {
                throw new InvalidOperationException("--save-turns needs a model that returns its turns (Fish Audio Drama 3).");
            }
            SpeechTurnFile.Save(turnsPath, turns);
            artifact.Meta["turns"] = turnsPath;
        }
        return artifact;
    }

    /// <summary>One speech request mapping for pre-download validation and synthesis.</summary>
    internal static SpeechRequest BuildSpeechRequest(string prompt, ParamState parameters)
    {
        double speed = parameters.GetFloat("speed", 1f);
        return new SpeechRequest
        {
            Memory = parameters.Memory,
            Vram = ParseVramOverrides(parameters),
            Text = prompt,
            Voice = parameters.Get("voice"),
            Speed = speed > 0d ? speed : null,
            Reference = LoadAudioClip(parameters.GetStringOrNull("reference")),
            RefText = parameters.Get("ref-text") ?? "",
            References = SpeechTurnFile.Load(parameters.GetStringOrNull("references")),
            History = SpeechTurnFile.Load(parameters.GetStringOrNull("history")),
            Exaggeration = parameters.GetDoubleOrNull("exaggeration"),
            NfeStep = parameters.GetIntOrNull("nfe-step"),
            CfgScale = parameters.GetDoubleOrNull("cfg-scale"),
            Instruction = parameters.GetStringOrNull("instruction"),
            DurationSeconds = parameters.GetDoubleOrNull("duration"),
            Emotion = ParseEmotionVector(parameters.GetStringOrNull("emotion")),
            EmotionReference = LoadAudioClip(parameters.GetStringOrNull("emotion-reference")),
            EmotionAlpha = parameters.GetDoubleOrNull("emotion-alpha"),
            EmotionText = parameters.GetStringOrNull("emotion-text"),
            EmotionFromText = parameters.GetBool("emotion-from-text", false),
            Seed = Math.Max(0, parameters.GetInt("seed", 0)),
            ChunkWords = parameters.GetIntOrNull("chunk-words"),
            Temperature = parameters.GetDoubleOrNull("temperature"),
            TopP = parameters.GetDoubleOrNull("top-p"),
            TopK = parameters.GetIntOrNull("top-k"),
            MaxTokens = parameters.GetIntOrNull("max-tokens"),
            NormalizeLoudness = parameters.GetBool("no-normalize", false) ? false : null,
        };
    }

    /// <summary>The <c>--reasoning-effort</c> value, read by <see cref="EncodeOptions.ParseReasoningEffort"/> as the chat API reads it: an integer in [1, 100], or a
    /// name the engine defines (<c>low</c>, <c>high</c>, <c>max</c>). Null when unset; <see cref="ArgumentException"/> for anything else.</summary>
    internal static int? ParseReasoningEffort(string? value) => value is { Length: > 0 } text ? EncodeOptions.ParseReasoningEffort(text) : null;

    /// <summary>Parses <c>--emotion</c>'s comma-separated weights; null when unset, <see cref="ArgumentException"/> unless exactly 8 numbers.</summary>
    internal static double[]? ParseEmotionVector(string? csv)
    {
        if (string.IsNullOrWhiteSpace(csv)) return null;
        string[] parts = csv.Split(',', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries);
        double[] values = new double[parts.Length];
        for (int i = 0; i < parts.Length; i++)
        {
            if (!double.TryParse(parts[i], NumberStyles.Float, CultureInfo.InvariantCulture, out values[i]))
                throw new ArgumentException($"--emotion value '{parts[i]}' is not a number.");
        }
        if (values.Length != 8)
            throw new ArgumentException($"--emotion needs exactly 8 comma-separated weights, got {values.Length}.");
        return values;
    }

    /// <summary>Voice conversion through <see cref="IVoiceConversionService"/>; the CLI's "prompt" is the source audio path.</summary>
    /// <remarks>An optional <c>target-path</c> tunable supplies the tone-color reference (OpenVoice); RVC ignores it.</remarks>
    private static async Task<GeneratedArtifact> VoiceConvertAsync(
        IInferenceEngine engine, ModelSpec spec, string prompt, ParamState parameters, CancellationToken cancel)
    {
        VoiceConversionRequest request = new VoiceConversionRequest
        {
            Source = LoadAudioClip(prompt) ?? throw new FileNotFoundException($"Source audio not found: {prompt}"),
            Target = LoadAudioClip(parameters.GetStringOrNull("target-path")),
            PitchShift = parameters.GetFloat("pitch-shift", 0f),
        };
        AudioResult result = await engine.VoiceConversion.ConvertAsync(spec, request, cancel).ConfigureAwait(false);
        return AudioArtifact(result, "converted");
    }

    /// <summary>Audio effects (Demucs / Resemble-Enhance) through <see cref="IFxService"/>; the CLI's "prompt" is the input audio path.</summary>
    /// <remarks>The <c>mode</c> tunable picks the operation. Separation yields multiple stems, written directly to a fresh
    /// subfolder since there is no single-file result.</remarks>
    private static async Task<GeneratedArtifact> FxAsync(
        IInferenceEngine engine, ModelSpec spec, string prompt, ParamState parameters, string? outputDir, CancellationToken cancel)
    {
        AudioClip audio = LoadAudioClip(prompt) ?? throw new FileNotFoundException($"Input audio not found: {prompt}");
        string mode = (parameters.Get("mode") ?? "separate").ToLowerInvariant();
        if (mode == "enhance")
        {
            FxEnhanceRequest request = new FxEnhanceRequest
            {
                Audio = audio,
                Lambd = parameters.GetDoubleOrNull("lambda"),
                Tau = parameters.GetDoubleOrNull("tau"),
                Seed = parameters.GetInt("seed", -1),
            };
            AudioResult result = await engine.Fx.EnhanceAsync(spec, request, cancel).ConfigureAwait(false);
            return AudioArtifact(result, "enhanced");
        }
        // Leave Model null so the service falls back to the selector's variant (parsed from "demucs:htdemucs_6s"
        // style catalog ids) rather than the raw requested token.
        FxSeparateRequest separateRequest = new FxSeparateRequest { Audio = audio };
        StemsResult stems = await engine.Fx.SeparateAsync(spec, separateRequest, cancel).ConfigureAwait(false);
        return StemsArtifact(stems, outputDir, Path.GetFileNameWithoutExtension(prompt.Trim().Trim('"')));
    }

    private static WavSampleFormat? ParseWavFormat(string? value)
        => MusicArtifact.TryParseWavFormat(value, out WavSampleFormat? format, out string? error)
            ? format
            : throw new ArgumentException(error);

    /// <summary>Text-to-music through <see cref="IMusicService"/>.</summary>
    private static async Task<GeneratedArtifact> MusicAsync(
        IInferenceEngine engine, ModelSpec spec, string prompt, ParamState parameters, bool quiet, CancellationToken cancel)
    {
        MusicRequest request = BuildMusicRequest(prompt, parameters);
        // The score is the editable half of the song and costs seconds against minutes for the render, so it is worth
        // asking for alone: write it out, edit it, feed it back with --abc.
        if (parameters.GetBool("score-only", false))
        {
            ConsoleStepProgress? scoreProgress = quiet ? null : new ConsoleStepProgress("score");
            ScorePlanResult plan;
            try
            {
                plan = await engine.Music.PlanScoreAsync(spec, request, cancel, scoreProgress).ConfigureAwait(false);
            }
            finally
            {
                scoreProgress?.Finish();
            }
            GeneratedArtifact score = new GeneratedArtifact
            {
                Kind = ArtifactKind.Text,
                Text = plan.Abc,
                Extension = "abc",
                Companions = plan.StageBundle is { } planBundle && parameters.GetStringOrNull("save-stages-file") is null ? [("stages.safetensors", planBundle)] : [],
            };
            if (SaveStagesFile(new AudioResult { Data = [], Format = "wav", StageBundle = plan.StageBundle }, parameters) is { } planStages)
            {
                score.Meta["stages"] = planStages;
            }
            score.Meta["score tokens"] = plan.ScoreTokens.ToString(CultureInfo.InvariantCulture);
            score.Meta["prefix tokens"] = plan.PrefixTokens.ToString(CultureInfo.InvariantCulture);
            score.Meta["audio budget"] = $"{plan.BudgetSeconds:0.0}s";
            if (plan.Truncated)
            {
                score.Meta["truncated"] = "the score hit its token ceiling";
            }
            return score;
        }
        ConsoleStepProgress? progress = quiet ? null : new ConsoleStepProgress("generate");
        AudioResult result;
        Stopwatch clock = Stopwatch.StartNew();
        try
        {
            result = await engine.Music.GenerateAsync(spec, request, progress, cancel).ConfigureAwait(false);
        }
        finally
        {
            progress?.Finish();
        }
        string? stagesFile = SaveStagesFile(result, parameters);
        GeneratedArtifact song = MusicArtifact.Build(stagesFile is null ? result : result with { StageBundle = null }, clock.Elapsed);
        if (stagesFile is not null) song.Meta["stages"] = stagesFile;
        return song;
    }

    /// <summary>Reads a stage bundle from <paramref name="path"/>; null when none was named. Read where the check runs, so a missing file stops the run before any model is fetched.</summary>
    internal static byte[]? LoadStageBundle(string? path)
    {
        if (string.IsNullOrWhiteSpace(path))
        {
            return null;
        }
        string trimmed = path.Trim().Trim('"');
        return File.Exists(trimmed) ? File.ReadAllBytes(trimmed) : throw new FileNotFoundException($"Stage bundle not found: {trimmed}");
    }

    /// <summary>Writes the bundle of a finished run to the file the user named, and returns where; null when none was named, in which case the artifact carries the bundle as a companion beside the WAV.</summary>
    private static string? SaveStagesFile(AudioResult result, ParamState parameters)
    {
        if (result.StageBundle is not { } bundle || parameters.GetStringOrNull("save-stages-file") is not { } file)
        {
            return null;
        }
        string target = Path.GetFullPath(file.Trim().Trim('"'));
        Directory.CreateDirectory(Path.GetDirectoryName(target)!);
        File.WriteAllBytes(target, bundle);
        return target;
    }

    /// <summary>The music request the flags describe; the check and the run both build it here. Everything past the first four is optional: a null means
    /// "the model applies its own default", so an unset flag must NOT be materialised into a value.</summary>
    internal static MusicRequest BuildMusicRequest(string prompt, ParamState parameters)
    {
        byte[]? resumeFrom = LoadStageBundle(parameters.GetStringOrNull("from-stages"));
        // A negative seed is the CLI's "none given": the request carries null, and the engine gives it the seed a resume's bundle was made with, or 0 for a new song.
        // Null, not 0, so a batch's shared defaults never stamp a seed onto a line that resumes a bundle.
        int given = parameters.GetInt("seed", -1);
        int? seed = given >= 0 ? given : null;
        return new MusicRequest
        {
            Vram = ParseVramOverrides(parameters),
            Memory = parameters.Memory,
            Prompt = prompt,
            Genre = parameters.Get("genre"),
            Duration = parameters.GetIntOrNull("duration"),
            Seed = seed,
            InferSteps = parameters.GetIntOrNull("steps"),
            CfgScale = parameters.GetDoubleOrNull("cfg-scale"),
            Temperature = parameters.GetDoubleOrNull("temperature"),
            TopK = parameters.GetIntOrNull("top-k"),
            TopP = parameters.GetDoubleOrNull("top-p"),
            RepetitionPenalty = parameters.GetDoubleOrNull("repetition-penalty"),
            Bpm = parameters.GetIntOrNull("bpm"),
            KeyScale = parameters.GetStringOrNull("key"),
            TimeSignature = parameters.GetStringOrNull("time-signature"),
            VocalLanguage = parameters.GetStringOrNull("language"),
            WholeSong = parameters.GetBool("whole-song", false),
            Cleanup = parameters.GetStringOrNull("cleanup"),
            Yue2Cot = parameters.Get("cot"),
            Yue2Abc = parameters.Get("abc"),
            Yue2AbcTemperature = parameters.GetDoubleOrNull("abc-temperature"),
            Yue2AbcTopP = parameters.GetDoubleOrNull("abc-top-p"),
            Yue2AbcTopK = parameters.GetIntOrNull("abc-top-k"),
            Yue2AbcRepetitionPenalty = parameters.GetDoubleOrNull("abc-repetition-penalty"),
            Yue2AbcMaxTokens = parameters.GetIntOrNull("abc-max-tokens"),
            Yue2PenaltyWindow = parameters.GetIntOrNull("penalty-window"),
            Yue2MinTokens = parameters.GetIntOrNull("min-tokens"),
            // Read here, where the check runs before any model is fetched: a recording that is not there stops the run first.
            Cover = LoadAudioClip(parameters.GetStringOrNull("cover")),
            KeepHarmony = parameters.GetBool("keep-harmony", false),
            Instrumental = parameters.GetBool("instrumental", false),
            WavFormat = ParseWavFormat(parameters.Get("wav-format")),
            Loras = BuildLoraStack(parameters),
            SaveStages = parameters.GetBool("save-stages", false),
            ResumeFrom = resumeFrom,
            ResumeStage = parameters.GetStringOrNull("stage"),
            Decoder = parameters.GetStringOrNull("vae"),
        };
    }

    /// <summary>Speech-to-text through <see cref="ITranscribeService"/>; "prompt" is the audio path, loaded into <see cref="AudioClip"/>.</summary>
    private static async Task<GeneratedArtifact> TranscribeAsync(
        IInferenceEngine engine, ModelSpec spec, string prompt, ParamState parameters, CancellationToken cancel)
    {
        string path = prompt.Trim().Trim('"');
        if (!File.Exists(path))
        {
            throw new FileNotFoundException($"Audio file not found: {path}");
        }
        AudioRequest request = new AudioRequest
        {
            Audio = new AudioClip
            {
                Data = await File.ReadAllBytesAsync(path, cancel).ConfigureAwait(false),
                Format = Path.GetExtension(path).TrimStart('.').ToLowerInvariant(),
            },
            Language = parameters.Get("language") is { Length: > 0 } language ? language : "en",
            Translate = parameters.GetBool("translate", false),
            WordTimestamps = parameters.GetBool("timestamps", false),
            AlignText = await KnownTextAsync(parameters.Get("align-text"), cancel).ConfigureAwait(false),
        };
        if (engine.Transcribe.WritesScore(spec))
        {
            return await TranscribeScoreAsync(engine, spec, request, path, parameters.GetBool("json", false), cancel).ConfigureAwait(false);
        }
        TranscriptResult result = await engine.Transcribe.RunAsync(spec, request, cancel).ConfigureAwait(false);

        GeneratedArtifact artifact = new GeneratedArtifact
        {
            Kind = ArtifactKind.Text,
            // Words is populated only when the request asked for word timestamps or diarization: one
            // "[start --> end]" line per word or segment then, the plain transcript otherwise.
            Text = result.Words is { Count: > 0 } timedWords ? FormatTimestamps(timedWords) : result.Text.Trim(),
            Extension = "txt",
        };
        artifact.Meta["audio"] = path;
        artifact.Meta["language"] = result.Language;
        if (result.Words is { Count: > 0 } words)
        {
            artifact.Meta["segments"] = words.Count.ToString(CultureInfo.InvariantCulture);
        }
        return artifact;
    }

    /// <summary>A score transcription: the score with its chords is the artifact (<c>name.abc</c>), the melody-only score its companion (<c>name.melody.abc</c>). The window
    /// count, the seconds and whether the transcription was cut go in the footer, and with <paramref name="json"/> the whole result is the printed text. Files take the
    /// next free number, so nothing already written is overwritten.</summary>
    internal static async Task<GeneratedArtifact> TranscribeScoreAsync(IInferenceEngine engine, ModelSpec spec, AudioRequest request, string path, bool json, CancellationToken cancel)
    {
        ScoreTranscriptResult score = await engine.Transcribe.RunScoreAsync(spec, request, cancel).ConfigureAwait(false);
        return ScoreArtifact(score, path, json);
    }

    /// <summary>The artifact of a finished score transcription of the recording at <paramref name="path"/>.</summary>
    internal static GeneratedArtifact ScoreArtifact(ScoreTranscriptResult score, string path, bool json)
    {
        UTF8Encoding utf8 = new(false);
        (string, byte[])[] scores = [("melody.abc", utf8.GetBytes(score.MelodyAbc))];
        GeneratedArtifact artifact = new GeneratedArtifact
        {
            Kind = ArtifactKind.Text,
            Text = json ? ScoreJson(score) : score.FullAbc,
            Extension = json ? "json" : "abc",
            SlugHint = Path.GetFileNameWithoutExtension(path),
            // The JSON run keeps both scores as files too: the full one is then a companion of the JSON.
            Companions = json ? [("abc", utf8.GetBytes(score.FullAbc)), .. scores] : scores,
            SavesWithoutOutputDir = true,
        };
        artifact.Meta["audio"] = path;
        artifact.Meta["windows"] = score.WindowCount.ToString(CultureInfo.InvariantCulture);
        artifact.Meta["truncated"] = score.Truncated ? "true" : "false";
        artifact.Meta["seconds"] = score.Duration.ToString("0.###", CultureInfo.InvariantCulture);
        if (score.Truncated)
        {
            artifact.Meta["warning"] = "the transcription was cut at the token limit, so the score stops before the recording does";
        }
        return artifact;
    }

    /// <summary>The whole score result as indented JSON.</summary>
    internal static string ScoreJson(ScoreTranscriptResult score) => System.Text.Json.JsonSerializer.Serialize(score,
        new System.Text.Json.JsonSerializerOptions { WriteIndented = true, PropertyNamingPolicy = System.Text.Json.JsonNamingPolicy.CamelCase });

    /// <summary>One <c>[start --> end]  text</c> line per word/segment, seconds to 3 decimals.</summary>
    internal static string FormatTimestamps(IReadOnlyList<WordSegment> words)
    {
        StringBuilder sb = new();
        foreach (WordSegment w in words)
        {
            string word = w.Word.Trim();
            if (word.Length == 0)
            {
                continue;
            }
            sb.Append('[').Append(w.Start.ToString("F3", CultureInfo.InvariantCulture)).Append("s --> ")
              .Append(w.End.ToString("F3", CultureInfo.InvariantCulture)).Append("s]  ").Append(word).Append('\n');
        }
        return sb.ToString().TrimEnd('\n');
    }

    /// <summary>The text of <c>--align-text</c>: the value itself, or the contents of the file when it starts with <c>@</c>; null when not given.</summary>
    private static async Task<string?> KnownTextAsync(string? value, CancellationToken cancel)
    {
        if (string.IsNullOrWhiteSpace(value))
        {
            return null;
        }
        if (!value.StartsWith('@'))
        {
            return value;
        }
        string path = value[1..];
        return File.Exists(path) ? await File.ReadAllTextAsync(path, cancel).ConfigureAwait(false)
            : throw new FileNotFoundException($"The --align-text file was not found: {path}");
    }

    /// <summary>Embed / detect / segment through <see cref="IVisionService"/>; the CLI's "prompt" is the image path.</summary>
    /// <remarks>Segment masks have no meaningful text form, so they self-write as PNGs under <paramref name="outputDir"/>
    /// (mirroring the video frame-sequence pattern) — otherwise the mask is invisible to inspection.</remarks>
    private static async Task<GeneratedArtifact> VisionAsync(
        IInferenceEngine engine, ModelSpec spec, string prompt, ParamState parameters, string? outputDir, CancellationToken cancel)
    {
        VisionMode visionMode = ParseVisionMode(parameters.Get("mode") ?? "embed");
        string inputPath = prompt.Trim().Trim('"');
        if (Directory.Exists(inputPath))
        {
            return await VisionBatchAsync(engine, spec, inputPath, visionMode, parameters, outputDir, cancel).ConfigureAwait(false);
        }
        if (parameters.Get("window") is not null || parameters.Get("overlap") is not null || parameters.Get("unbuffered") is not null)
            throw new ArgumentException("--window, --overlap and --unbuffered apply to a folder of video frames (with --fps), not a single image.");
        ImageData image = LoadImage(prompt);
        VisionRequest request = new VisionRequest
        {
            Image = image,
            Mode = visionMode,
            Memory = parameters.Memory,
            Prompt = parameters.Get("query"),
            Threshold = parameters.GetFloat("confidence", 0.25f),
            TargetWidth = parameters.GetIntOrNull("width"),
            TargetHeight = parameters.GetIntOrNull("height"),
            FocalLengthPx = parameters.GetDoubleOrNull("focal-px"),
            Seed = parameters.GetIntOrNull("seed"),
        };
        VisionRequestValidator.Validate(request);
        VisionResult result = await engine.Vision.RunAsync(spec, request, cancel).ConfigureAwait(false);

        if (result.HasStructuredOutput())
        {
            return StructuredVisionArtifact(result, outputDir, inputPath);
        }

        if (visionMode == VisionMode.Instance && result.Masks is { Count: 0 })
        {
            return new GeneratedArtifact { Kind = ArtifactKind.Data, Extension = "txt", Text = $"No instance of '{request.Prompt}' found." };
        }

        if (result.Masks is { Count: > 0 } masks)
        {
            byte[][] pixels = new byte[masks.Count][];
            for (int i = 0; i < masks.Count; i++)
            {
                pixels[i] = masks[i].Rgb;
            }
            string dir = FrameWriter.WriteFrames(pixels, masks[0].Width, masks[0].Height, outputDir ?? RepoPaths.OutputRoot(), prompt);
            GeneratedArtifact maskArtifact = new GeneratedArtifact
            {
                Kind = ArtifactKind.Data,
                Extension = "png",
                Text = $"{masks.Count} mask(s) at {masks[0].Width}x{masks[0].Height} → {dir}",
                PreviewRgb = masks[0].Rgb,
                PreviewWidth = masks[0].Width,
                PreviewHeight = masks[0].Height,
                SelfWritten = true,
            };
            maskArtifact.Meta["masks"] = masks.Count.ToString(CultureInfo.InvariantCulture);
            if (result.Detections is { Count: > 0 } labelled && labelled.Count == masks.Count)
                maskArtifact.Meta["labels"] = string.Join(",", labelled.Select(d => d.Label).Distinct());
            return maskArtifact;
        }

        if (result.Image is { } single)
        {
            GeneratedArtifact imageArtifact = new GeneratedArtifact
            {
                Kind = ArtifactKind.Image,
                // Alpha-aware: a background-removal result writes an RGBA PNG, everything else stays RGB.
                FileBytes = PngEncoder.Encode(single),
                Extension = "png",
                Text = $"{single.Width}x{single.Height} image{(single.HasAlpha ? " with alpha" : "")}",
                PreviewRgb = single.Rgb,
                PreviewWidth = single.Width,
                PreviewHeight = single.Height,
            };
            imageArtifact.Meta["size"] = $"{single.Width}x{single.Height}";
            return imageArtifact;
        }

        GeneratedArtifact artifact = new GeneratedArtifact
        {
            Kind = ArtifactKind.Data,
            Extension = "txt",
            Text = Describe(result),
        };
        if (result.Embedding is { Length: > 0 } embedding)
        {
            artifact.Meta["dim"] = embedding.Length.ToString(CultureInfo.InvariantCulture);
        }
        if (result.Detections is not null)
        {
            artifact.Meta["detections"] = result.Detections.Count.ToString(CultureInfo.InvariantCulture);
        }
        return artifact;
    }

    /// <summary>The CLI's <c>--mode</c> names for each <see cref="VisionMode"/>.</summary>
    internal static VisionMode ParseVisionMode(string mode) => mode.ToLowerInvariant() switch
    {
        "detect" => VisionMode.Detect,
        "segment" => VisionMode.Segment,
        "embed" => VisionMode.Embed,
        "depth" => VisionMode.Depth,
        "edge" => VisionMode.Edge,
        "lineart" => VisionMode.Lineart,
        "normal" => VisionMode.Normal,
        "segmap" => VisionMode.SegMap,
        "removebg" => VisionMode.BackgroundRemoval,
        "upscale" => VisionMode.Upscale,
        "metric-depth" => VisionMode.MetricDepth,
        "geometry" => VisionMode.Geometry,
        "pose" => VisionMode.Pose,
        "matting" => VisionMode.Matting,
        "face" => VisionMode.Face,
        "intrinsic" => VisionMode.Intrinsic,
        "track" => VisionMode.Track,
        "interpolate" => VisionMode.Interpolate,
        "instance" => VisionMode.Instance,
        _ => throw new ArgumentException(
            $"Unknown vision mode '{mode}'. Use embed, detect, segment, instance, depth, edge, lineart, normal, segmap, removebg, upscale, "
            + "metric-depth, geometry, pose, matting, face, intrinsic, track, or interpolate."),
    };

    /// <summary>A folder input: its images (sorted by name) become the frames of a track, interpolate or video metric-depth run, or the
    /// views of a multi-view depth/geometry run. Frame runs need <c>--fps</c> (which is also what makes a metric-depth folder a video);
    /// interpolation needs <c>--factor</c> or <c>--target-fps</c>; tracking takes its text prompt from <c>--prompt</c> on the first frame.</summary>
    private static async Task<GeneratedArtifact> VisionBatchAsync(IInferenceEngine engine, ModelSpec spec, string folder,
        VisionMode mode, ParamState parameters, string? outputDir, CancellationToken cancel)
    {
        List<ImageData> images = VisionBatchInputs(folder).Select(LoadImage).ToList();
        bool frames = VisionRequestValidator.IsSequenceOnly(mode) || mode == VisionMode.MetricDepth && parameters.GetDoubleOrNull("fps") is not null;
        string? query = parameters.Get("query");
        VisionBatchRequest request = new VisionBatchRequest
        {
            Images = images,
            Mode = mode,
            Memory = parameters.Memory,
            Kind = frames ? VisionSequenceKind.Frames : VisionSequenceKind.Views,
            Fps = frames ? parameters.GetDoubleOrNull("fps") : null,
            InterpolationFactor = parameters.GetIntOrNull("factor"),
            TargetFps = parameters.GetDoubleOrNull("target-fps"),
            Prompts = mode == VisionMode.Track && !string.IsNullOrWhiteSpace(query)
                ? [new VisionFramePrompt { FrameIndex = 0, ObjectId = 1, Text = query }]
                : null,
            Threshold = parameters.GetFloat("confidence", 0.25f),
            FocalLengthPx = parameters.GetDoubleOrNull("focal-px"),
            FrameWindow = parameters.GetIntOrNull("window"),
            FrameOverlap = parameters.GetIntOrNull("overlap"),
            FrameBuffering = parameters.Get("unbuffered") == "true" ? VisionFrameBuffering.Unbuffered : null,
        };
        VisionRequestValidator.Validate(request);
        string dir = VisionOutputWriter.NewRunDirectory(outputDir ?? RepoPaths.OutputRoot(), folder);
        if (!frames)
        {
            VisionResult result = await engine.Vision.RunViewsAsync(spec, request, cancel).ConfigureAwait(false);
            IReadOnlyList<string> files = VisionOutputWriter.WriteResult(result, dir);
            return SelfWrittenVisionArtifact($"{images.Count} views → {files.Count} file(s) in {dir}", files.Count);
        }
        int written = await VisionOutputWriter.WriteFramesAsync(engine.Vision.RunFramesAsync(spec, request, cancel), dir, cancel)
            .ConfigureAwait(false);
        return SelfWrittenVisionArtifact($"{images.Count} input frames → {written} output frame(s) in {dir}", written);
    }

    /// <summary>A folder of PNG/BMP frames as a timed video: name order, frame <c>i</c> at <c>i / fps</c> seconds.</summary>
    internal static IReadOnlyList<TimedImage> FolderFrames(string folder, double fps) =>
        [.. VisionBatchInputs(folder).Select((path, i) => new TimedImage { Image = LoadImage(path), TimestampSeconds = i / fps })];

    /// <summary>The images a folder input contributes, sorted by name: the formats <see cref="ImageIo.DecodeFile"/> reads
    /// (.png, .bmp). Other files are skipped rather than failing the batch.</summary>
    internal static string[] VisionBatchInputs(string folder)
    {
        string[] paths = Directory.EnumerateFiles(folder)
            .Where(p => p.EndsWith(".png", StringComparison.OrdinalIgnoreCase) || p.EndsWith(".bmp", StringComparison.OrdinalIgnoreCase))
            .Order(StringComparer.Ordinal)
            .ToArray();
        return paths.Length > 0 ? paths : throw new ArgumentException($"No .png or .bmp images in '{folder}'.");
    }

    /// <summary>Writes a single-image structured result (depth, geometry, pose, faces, matting, intrinsics) to a fresh run
    /// folder and reports it.</summary>
    private static GeneratedArtifact StructuredVisionArtifact(VisionResult result, string? outputDir, string inputPath)
    {
        string dir = VisionOutputWriter.NewRunDirectory(outputDir ?? RepoPaths.OutputRoot(), inputPath);
        IReadOnlyList<string> files = VisionOutputWriter.WriteResult(result, dir);
        return SelfWrittenVisionArtifact($"{files.Count} file(s) in {dir}", files.Count);
    }

    private static GeneratedArtifact SelfWrittenVisionArtifact(string text, int count)
    {
        GeneratedArtifact artifact = new GeneratedArtifact { Kind = ArtifactKind.Data, Extension = "json", Text = text, SelfWritten = true };
        artifact.Meta["files"] = count.ToString(CultureInfo.InvariantCulture);
        return artifact;
    }

    /// <summary>Text-to-video through <see cref="IVideoService"/>; frames stream out and are written as a numbered PNG sequence.</summary>
    private static async Task<GeneratedArtifact> VideoAsync(
        IInferenceEngine engine, ModelSpec spec, string prompt, ParamState parameters, string? outputDir, bool quiet, CancellationToken cancel)
    {
        IReadOnlyDictionary<string, object> extra = BuildVideoExtra(parameters);
        VideoRequest request = new VideoRequest
        {
            Vram = ParseVramOverrides(parameters),
            Prompt = prompt,
            NegativePrompt = VideoNegativePrompt(parameters),
            Extra = extra,
            Width = parameters.GetIntOrNull("width"),
            Height = parameters.GetIntOrNull("height"),
            Steps = parameters.GetIntOrNull("steps"),
            CfgScale = parameters.GetFloatOrNull("cfg"),
            FlowShift = parameters.GetFloatOrNull("flow-shift"),
            AudioFlowShift = parameters.GetFloatOrNull("audio-flow-shift"),
            Sampler = parameters.GetStringOrNull("sampler"),
            Scheduler = parameters.GetStringOrNull("scheduler"),
            Frames = parameters.GetIntOrNull("frames"),
            ChainTotalFrames = ResolveChainTotalFrames(parameters, spec),
            ChainContextFrames = parameters.GetIntOrNull("chain-context-frames")
                ?? MiniMaxH3ChainPlanner.DefaultContextFrames,
            Fps = parameters.GetIntOrNull("fps"),
            Seed = parameters.GetInt("seed", -1),
            InitImage = parameters.GetStringOrNull("init-image") is { } initPath ? LoadImage(initPath) : null,
            VideoEndFrame = parameters.GetStringOrNull("end-frame") is { } endPath ? LoadImage(endPath) : null,
            DrivingVideo = parameters.GetStringOrNull("driving-video") is { } drivingPath ? LoadVideoClip(drivingPath) : null,
            VideoContinuation = parameters.GetStringOrNull("continue-video") is { } continuePath ? LoadVideoClip(continuePath) : null,
            DrivingPoseVideo = parameters.GetStringOrNull("pose-video") is { } posePath ? LoadVideoClip(posePath) : null,
            DrivingFaceVideo = parameters.GetStringOrNull("face-video") is { } facePath ? LoadVideoClip(facePath) : null,
            DrivingAutoPreprocess = !parameters.GetBool("no-auto-preprocess", false),
            VideoSwapModel = parameters.GetStringOrNull("swap-model"),
            VideoSwapPercent = parameters.GetDoubleOrNull("swap-percent"),
            ReferenceImages = SplitPaths(parameters.GetStringOrNull("ref-images"))?.Select(LoadImage).ToList(),
            ReferenceVideos = BuildReferenceVideos(parameters),
            Loras = BuildLoraStack(parameters),
            ReferenceAudios = SplitPaths(parameters.GetStringOrNull("ref-audios"))
                ?.Select(p => LoadAudioClip(p) ?? throw new FileNotFoundException($"Reference audio not found: {p}"))
                .ToList(),
            VideoAudioReference = parameters.GetStringOrNull("driving-audio") is string drivingAudio
                ? LoadAudioClip(drivingAudio)
                    ?? throw new FileNotFoundException($"Driving audio not found: {drivingAudio}")
                : null,
            SeparateDrivingVocals = parameters.GetBool("separate-vocals", false),
            Speakers = BuildSpeakers(parameters),
            Guides = VideoInputManifest.Guides(parameters),
            VideoDenoiseMask = VideoInputManifest.VideoMask(parameters),
            AudioDenoiseMask = VideoInputManifest.AudioMask(parameters),
            Controls = VideoInputManifest.Controls(parameters),
            SparseAttentionPolicy = ParseSparseAttentionPolicy(parameters.GetStringOrNull("sparse-attention")),
            Components = BuildVideoComponents(parameters),
        };

        if (parameters.GetStringOrNull("preset") is { } preset)
        {
            return VideoPresetGate.IsOrbit(preset)
                ? await H3SplatOrbitAsync(engine, spec, request, parameters, outputDir, quiet, cancel).ConfigureAwait(false)
                : throw new ArgumentException($"Unknown preset '{preset}'. Available: {H3SplatOrbit.PresetId}.");
        }

        ConsoleStepProgress? progress = quiet ? null
            : new ConsoleStepProgress("denoise", parameters.Get("preview-output"));
        VideoGenerationResult generated;
        try
        {
            generated = await engine.Video.GenerateAsync(spec, request, progress, cancel).ConfigureAwait(false);
        }
        finally
        {
            progress?.Finish();
        }
        List<VideoFrame> frames = [.. generated.Frames];
        AudioBuffer? soundtrack = generated.Audio;

        // Optional --restore chain: feed the generated frames straight into SeedVR2 (no encode round-trip),
        // reusing the loaded engine. Generate small, restore up.
        if (parameters.GetStringOrNull("restore") is { } restoreModel && frames.Count > 0)
        {
            ModelSpec restoreSpec = ModelResolver.Resolve(restoreModel, null, Modality.Restore);
            RestoreRequest restoreRequest = BuildRestoreRequest(parameters, chained: true) with
            {
                Frames = frames.Select(f => new ImageData { Rgb = f.Rgb, Width = f.Width, Height = f.Height }).ToList(),
            };
            ConsoleStepProgress? restoreProgress = quiet ? null : new ConsoleStepProgress("restore");
            List<VideoFrame> restored = new List<VideoFrame>();
            try
            {
                await foreach (VideoFrame frame in engine.Restore.RestoreAsync(restoreSpec, restoreRequest, restoreProgress, cancel).ConfigureAwait(false))
                {
                    restored.Add(frame);
                }
            }
            finally
            {
                restoreProgress?.Finish();
            }
            frames = restored;
        }
        GeneratedArtifact artifact = await FrameArtifactAsync(frames, outputDir, prompt, "video", soundtrack, generated.Fps ?? 24, cancel).ConfigureAwait(false);
        if (generated.Execution is { } execution)
        {
            artifact.Meta["model_profile"] = execution.ProfileId;
            artifact.Meta["task"] = execution.Task.ToString();
            artifact.Meta["seed"] = execution.Seed.ToString(CultureInfo.InvariantCulture);
            artifact.Meta["steps"] = execution.Steps.ToString(CultureInfo.InvariantCulture);
            if (execution.FlowShift is float flowShift)
            {
                artifact.Meta["flow_shift"] = flowShift.ToString(CultureInfo.InvariantCulture);
            }
            if (execution.AudioFlowShift is float audioFlowShift)
            {
                artifact.Meta["audio_flow_shift"] = audioFlowShift.ToString(CultureInfo.InvariantCulture);
            }
            artifact.Meta["acceleration"] = execution.Acceleration.ToString();
            artifact.Meta["attention"] = execution.Attention.ToString();
            artifact.Meta["execution_path"] = execution.ExecutionPath;
        }
        return artifact;
    }

    /// <summary><c>hartsy video --preset h3-splat-orbit</c>: the H3 orbit of the subject still with a BiRefNet matte per frame
    /// (<see cref="H3SplatOrbit"/>). Writes the usual frame folder and video, then <c>still.png</c>, <c>rgba/</c> and
    /// <c>cameras.json</c> beside them.</summary>
    private static async Task<GeneratedArtifact> H3SplatOrbitAsync(IInferenceEngine engine, ModelSpec spec, VideoRequest request,
        ParamState parameters, string? outputDir, bool quiet, CancellationToken cancel)
    {
        ImageData input = request.InitImage
            ?? throw new ArgumentException($"--preset {H3SplatOrbit.PresetId} needs --init-image: the subject still.");
        using AcquiredModel matterFiles = ModelAcquisition.EnsurePresent(
            ModelResolver.Resolve(H3SplatOrbit.MattingModelId, null, Modality.Vision));
        ModelSpec matter = matterFiles.Spec;
        ConsoleStepProgress? progress = quiet ? null
            : new ConsoleStepProgress("denoise", parameters.Get("preview-output"));
        H3SplatOrbitResult result;
        try
        {
            result = await H3SplatOrbit.GenerateAsync(engine.VideoPlanning, engine.Video, spec, engine.Vision, matter, request, input,
                voidPrep: !parameters.GetBool("no-void-prep", false), engine.FreeMemory, progress, cancel).ConfigureAwait(false);
        }
        finally
        {
            progress?.Finish();
        }
        IReadOnlyList<VideoFrame> frames = result.Generated.Frames;
        if (frames.Count == 0)
        {
            throw new InvalidOperationException("The orbit produced no frames.");
        }
        // The RGB frames, the video and the orbit files go to disk before matting, so a matte failure keeps the orbit. The
        // soundtrack H3 generates with the frames is left out, as the upstream workflow leaves it out.
        VideoOutputWriter.Written written = await VideoOutputWriter.WriteAsync([.. frames.Select(f => f.Rgb)], frames[0].Width, frames[0].Height,
            outputDir ?? RepoPaths.OutputRoot(), H3SplatOrbit.PresetId, audio: null, result.Generated.Fps ?? H3SplatOrbit.Fps, cancel).ConfigureAwait(false);
        H3SplatOrbit.WriteOrbitFiles(result, written.Directory);
        ConsoleStepProgress? matteProgress = quiet ? null : new ConsoleStepProgress("matte");
        try
        {
            await H3SplatOrbit.MatteFramesAsync(engine.Vision, matter, frames, written.Directory, matteProgress, cancel).ConfigureAwait(false);
        }
        finally
        {
            matteProgress?.Finish();
        }
        GeneratedArtifact artifact = DescribeFrames(frames.Count, frames[0].Width, frames[0].Height, frames[0].Rgb, written, audio: null);
        artifact.Meta["orbit_files"] = "rgba/, still.png, cameras.json";
        artifact.Meta["preset"] = H3SplatOrbit.PresetId;
        artifact.Meta["matte_model"] = matter.Catalog?.Id ?? H3SplatOrbit.MattingModelId;
        if (result.Generated.Execution is { } execution)
        {
            artifact.Meta["model_profile"] = execution.ProfileId;
            artifact.Meta["seed"] = execution.Seed.ToString(CultureInfo.InvariantCulture);
            artifact.Meta["steps"] = execution.Steps.ToString(CultureInfo.InvariantCulture);
        }
        return artifact;
    }

    /// <summary>The family keys <c>hartsy video</c> adds to the request: the Duo run folder, made absolute, and its history window.</summary>
    internal static IReadOnlyDictionary<string, object> BuildVideoExtra(ParamState parameters)
    {
        Dictionary<string, object> extra = new(StringComparer.Ordinal);
        if (parameters.GetStringOrNull("duo-run-folder") is { } folder)
        {
            extra[DuoRecipePipeline.RunFolderKey] = Path.GetFullPath(folder);
        }
        if (parameters.GetIntOrNull("duo-window-frames") is { } window)
        {
            extra[DuoRecipePipeline.WindowFramesKey] = window;
        }
        return extra;
    }

    /// <summary>The negative prompt of a video run: the caller's, or null when none was typed (an empty <c>-n ""</c> included), so
    /// the recipe applies its family's upstream default. A Duo run reads no prompt, and a typed negative reaches its recipe, which
    /// refuses it by name.</summary>
    internal static string? VideoNegativePrompt(ParamState parameters) =>
        parameters.Get("negative") is { Length: > 0 } negative ? negative : null;

    /// <summary>The image component overrides from <c>--vae</c>, <c>--text-encoder</c> and <c>--vision-encoder</c>, or null.
    /// <c>--text-encoder</c> is the Ling encoder for a Ming-Image model only (the catalog entry, or a raw path whose header identifies
    /// it); every other family keeps the Qwen slot.</summary>
    internal static ComponentOverrides? BuildImageComponents(ParamState parameters, ModelSpec spec)
    {
        string? vae = parameters.GetStringOrNull("vae");
        string? textEncoder = parameters.GetStringOrNull("text-encoder");
        string? vision = parameters.GetStringOrNull("vision-encoder");
        if (vae is null && textEncoder is null && vision is null)
        {
            return null;
        }
        bool ming = string.Equals(spec.Catalog?.Id, "ming-image", StringComparison.Ordinal)
            || (textEncoder is not null && spec.LocalPath is not null && MingImagePackageResolver.IsMingImagePath(spec.LocalPath));
        return new ComponentOverrides
        {
            Vae = vae,
            Qwen = ming ? null : textEncoder,
            Ling = ming ? textEncoder : null,
            TextEncoderVision = vision,
        };
    }

    private static ComponentOverrides? BuildVideoComponents(ParamState parameters)
    {
        string? videoVae = parameters.GetStringOrNull("video-vae");
        string? audioVae = parameters.GetStringOrNull("audio-vae");
        return videoVae is null && audioVae is null
            ? null
            : new ComponentOverrides { VideoVae = videoVae, AudioVae = audioVae };
    }

    private static SparseAttentionPolicy ParseSparseAttentionPolicy(string? value)
    {
        if (string.IsNullOrWhiteSpace(value))
        {
            return SparseAttentionPolicy.Auto;
        }
        if (Enum.TryParse(value, true, out SparseAttentionPolicy policy))
        {
            return policy;
        }
        throw new ArgumentException($"Unknown sparse-attention policy '{value}'. Expected auto, require, or disable.");
    }

    private static string DescribePart(MeshPart part) =>
        $"part {part.Id}: {part.FaceCount} faces, box [{string.Join(", ", part.Box.Select(v => v.ToString("0.####", System.Globalization.CultureInfo.InvariantCulture)))}]";

    /// <summary>3D generation through <see cref="IMeshService"/>; the CLI's "prompt" is the input path: an image for image models, a scene mesh for cola3d, a mesh to rig for unirig.</summary>
    private static async Task<GeneratedArtifact> MeshAsync(
        IInferenceEngine engine, ModelSpec spec, string prompt, ParamState parameters, bool quiet, CancellationToken cancel)
    {
        string meshId = (spec.Catalog?.Id ?? spec.Requested ?? string.Empty).ToLowerInvariant();
        bool paint = MeshModelIds.PaintMesh.Contains(meshId);
        bool scene = MeshModelIds.SceneMesh.Contains(meshId) || MeshModelIds.RigMesh.Contains(meshId) || MeshModelIds.PartMesh.Contains(meshId) || MeshModelIds.XPartMesh.Contains(meshId) || paint;
        string? imagePath = parameters.GetStringOrNull("image");
        RejectMaskForOtherModels(parameters.GetStringOrNull("mask"), meshId);
        if (paint && imagePath is null)
            throw new ArgumentException($"3D model '{meshId}' textures a mesh from a reference image; pass the image with --image.");
        // The paint models take their texture size as the request's grid; --texture-size names it for them when --grid is not given.
        int grid = parameters.GetInt("grid", 0);
        int textureSize = parameters.GetInt("texture-size", 0);
        if (paint && textureSize != 0)
        {
            if (grid != 0 && grid != textureSize)
                throw new ArgumentException($"3D model '{meshId}' takes its texture size from --grid or --texture-size; pass one of them.");
            grid = textureSize;
            textureSize = 0;
        }
        MeshRequest request = new MeshRequest
        {
            Vram = ParseVramOverrides(parameters),
            Image = paint ? LoadMeshImage(imagePath!) : scene ? null : WithMask(LoadMeshImage(prompt), parameters.GetStringOrNull("mask"), meshId),
            Views = LoadMeshViews(parameters.GetStringOrNull("view")),
            SceneMesh = scene ? LoadSceneMesh(prompt) : null,
            Control = LoadMeshControl(parameters),
            ScenePrompt = LoadScenePrompt(parameters),
            Steps = parameters.GetInt("steps", 0),
            GridResolution = grid,
            Seed = parameters.GetInt("seed", -1),
            FieldOfViewRadians = parameters.GetDoubleOrNull("fov"),
            Guidance = parameters.GetDoubleOrNull("guidance"),
            TokenBudget = parameters.GetDoubleOrNull("budget"),
            SplatCount = parameters.GetInt("splats", 0),
            Framing = ParseMeshFraming(parameters.GetStringOrNull("framing")),
            Samples = parameters.GetInt("samples", 1),
            Rigged = parameters.GetBool("rigged", false),
            Colors = parameters.GetBool("no-colors", false) ? false : null,
            Chains = parameters.GetBool("no-chains", false) ? false : null,
            Texture = parameters.GetBool("texture", false),
            Remesh = parameters.GetBoolOrNull("remesh"),
            TextureSize = textureSize,
            DecimationTarget = parameters.GetInt("decimation-target", 0),
            Mesh = parameters.GetBool("mesh", false),
            Quality = ParseMeshQuality(parameters.GetStringOrNull("quality")),
            Preprocess = ParseMeshPreprocess(parameters.GetStringOrNull("preprocess")),
        };

        ConsoleStepProgress? progress = quiet ? null : new ConsoleStepProgress("mesh");
        MeshResult result;
        try
        {
            result = await engine.Mesh.GenerateAsync(spec, request, progress, cancel).ConfigureAwait(false);
        }
        finally
        {
            progress?.Finish();
        }

        GeneratedArtifact artifact = new GeneratedArtifact
        {
            Kind = ArtifactKind.Mesh,
            FileBytes = result.Data,
            Extension = result.Format,
            Text = $"{result.Format.ToUpperInvariant()} mesh ({result.Data.Length / 1024} KB)" + (result.Parts is { } found ? $", {found.Count} parts" : string.Empty),
            SlugHint = spec.Catalog?.Id ?? "mesh",
        };
        artifact.Meta["format"] = result.Format;
        if (result.Parts is { } parts)
        {
            artifact.Meta["parts"] = string.Join("; ", parts.Select(DescribePart));
            if (!quiet)
            {
                foreach (MeshPart part in parts)
                    Console.WriteLine(DescribePart(part));
            }
        }
        if (result.Warnings.Count > 0)
        {
            artifact.Meta["warnings"] = string.Join("; ", result.Warnings);
            if (!quiet)
            {
                foreach (string warning in result.Warnings)
                    Console.WriteLine($"warning: {warning}");
            }
        }
        return artifact;
    }

    /// <summary>World rollout through <see cref="IWorldService"/>: queues one action per frame, then drains the session's frame stream.</summary>
    /// <remarks>Actions come from <c>--actions</c> (cycled to fill the count) or a model-specific default demo plan.
    /// Oasis batches the queued plan into a single one-shot rollout; DIAMOND runs one real denoise per queued action
    /// (see <see cref="DiamondWorldSession"/>). A model that takes an action-script camera (SANA-WM) reads <c>--actions</c> as
    /// that script instead, and is sent no per-frame actions.</remarks>
    private static async Task<GeneratedArtifact> WorldAsync(
        IInferenceEngine engine, ModelSpec spec, string prompt, ParamState parameters, string? outputDir, bool quiet, CancellationToken cancel)
    {
        bool scriptCamera = spec.Catalog?.World?.CameraModes.Contains(WorldCameraMode.ActionScript) == true;
        string? actions = parameters.GetStringOrNull("actions");
        bool view = parameters.GetBool("view", false);
        bool interactive = parameters.GetBool("interactive", false);
        WorldStageTimings.Reset();
        if (view && interactive)
        {
            throw new ArgumentException("--view and --interactive both steer the run; use the window or the terminal, not both.");
        }
        WorldRequestOptions options = new WorldRequestOptions
        {
            Prompt = parameters.GetStringOrNull("world-prompt"),
            Frames = parameters.GetIntOrNull("frames"),
            Fps = parameters.GetIntOrNull("fps"),
            Steps = parameters.GetIntOrNull("steps"),
            Guidance = parameters.GetDoubleOrNull("cfg-scale"),
            FlowShift = parameters.GetDoubleOrNull("flow-shift"),
            Seed = parameters.GetInt("seed", -1),
            CameraPath = parameters.GetStringOrNull("camera"),
            CameraScript = scriptCamera ? actions : null,
            Intrinsics = parameters.GetStringOrNull("intrinsics"),
            SequentialCfg = parameters.GetBool("sequential-cfg", false),
            Refiner = parameters.GetBool("refiner", false),
            // An unset --streaming leaves the mode to the model: a streaming-only model streams, a batch model does not.
            Streaming = parameters.GetBool("streaming", false) || spec.Catalog?.World?.Streaming is { Only: true } ? true : null,
            Unbounded = parameters.GetBool("unbounded", false),
        };
        WorldRequest request = options.ToRequest(LoadImage(prompt), ParseVramOverrides(parameters));
        WorldPlan plan = WorldPlanResolver.Resolve(spec, request, engine.BackendSelector);

        // A live window steers from the keyboard, so it queues no demo plan: a per-step model is driven one action per frame.
        IWorldControlScheme? scheme = spec.Catalog?.World?.LiveControls;
        bool liveSteering = view && scheme is not null;
        if (liveSteering && scheme is { Cadence: WorldControlCadence.PerStep } && actions is not null)
        {
            throw new ArgumentException($"--actions does not apply to '{spec.Catalog?.Id}' with --view; steer it with the keys.");
        }

        ConsoleStepProgress? progress = quiet ? null : new ConsoleStepProgress("rollout");
        string slug = Path.GetFileNameWithoutExtension(prompt.Trim().Trim('"'));
        // A streaming session writes each frame to disk as it arrives, so a long or unbounded run holds none of its pixels and keeps
        // what it generated if it stops early. A batch rollout hands over all its frames at once, and they are collected.
        // Disposed on every exit: a frame the writer has accepted is written before the process can end, even on a failure.
        using StreamingFrameWriter? spool = plan.Streaming ? new StreamingFrameWriter(outputDir ?? RepoPaths.OutputRoot(), slug) : null;
        List<VideoFrame> frames = new List<VideoFrame>();
        int received = 0;
        using IWorldSession session = engine.World.Open(spec, plan.Request);
        if (!scriptCamera && !(liveSteering && actions is null))
        {
            string[] actionPlan = ResolveActionPlan(actions, spec.Catalog?.Id);
            for (int i = 0; i < plan.ActionCount; i++)
            {
                session.SendAction(actionPlan[i % actionPlan.Length]);
            }
        }
        // A streaming session can be ended from the keyboard; what it generated up to then is still saved.
        using CancellationTokenSource userStop = CancellationTokenSource.CreateLinkedTokenSource(cancel);
        Task? keyboard = plan.Streaming && interactive && !Console.IsInputRedirected
            ? Task.Run(() => DriveWorldFromKeyboard(session, userStop), CancellationToken.None)
            : null;
        WorldSteering steering = new WorldSteering(session, scheme);
        WorldPlayback? playback = null;
        WorldViewerHost? viewer = null;
        WorldRunPump? pump = null;
        GeneratedArtifact artifact;
        try
        {
            IAsyncEnumerable<VideoFrame> stream;
            if (view)
            {
                // The window plays frames at the plan's rate from a buffer: a full buffer holds generation back. Its size is the control
                // lag, so a per-step stream gets a short one.
                playback = new WorldPlayback(plan.Fps, WorldPlayback.DefaultBufferFrames(plan.Fps, scheme?.Cadence));
                viewer = WorldViewerHost.Start(steering, playback, userStop);
                stream = new WorldFrameStream(session, steering, plan.Unbounded ? 0 : plan.Frames).StreamAsync(userStop.Token);
            }
            else
            {
                stream = session.StreamAsync(userStop.Token);
            }
            pump = new WorldRunPump(steering, playback, viewer);
            try
            {
                await pump.RunAsync(stream, frame =>
                {
                    if (spool is not null)
                    {
                        long spoolStart = WorldStageTimings.Start();
                        spool.Add(frame.Rgb, frame.Width, frame.Height);
                        WorldStageTimings.Record(WorldStage.FrameSpoolHandoff, spoolStart);
                    }
                    else
                    {
                        frames.Add(frame);
                    }
                    received++;
                    progress?.Report(new StepPreview { Step = received, TotalSteps = plan.Unbounded ? received : plan.Frames });
                }, userStop.Token).ConfigureAwait(false);
            }
            catch (OperationCanceledException) when (received > 0 && userStop.IsCancellationRequested
                && (!cancel.IsCancellationRequested || plan.Unbounded))
            {
                // The stream was ended on purpose, so what it generated up to then is kept: from the keyboard (q), or with Ctrl+C when the
                // run has no frame count to reach (--unbounded, which is stopped that way), or by closing the window.
            }
            catch when (spool is { Count: > 0 })
            {
                // A bounded run that is interrupted or fails part-way still has every frame it wrote on disk; say where. The writer is
                // drained first, so the frames it accepted are on disk before the count is reported.
                spool.Dispose();
                Logs.Warning($"[World] The stream ended after {spool.Count} frames; they are saved in {spool.OutputDirectory}.");
                throw;
            }
            finally
            {
                // Keys pressed after this change nothing, so the session is never steered once it is being torn down.
                userStop.Cancel();
                if (keyboard is not null)
                {
                    await keyboard.ConfigureAwait(false);
                }
                progress?.Finish();
            }
            if (spool is not null)
            {
                if (spool.Count == 0)
                {
                    throw new InvalidOperationException("The world pipeline produced no frames.");
                }
                long muxStart = WorldStageTimings.Start();
                VideoOutputWriter.Written written = await spool.CompleteAsync(null, plan.Fps, cancel).ConfigureAwait(false);
                WorldStageTimings.Record(WorldStage.Mux, muxStart);
                artifact = DescribeFrames(spool.Count, spool.Width, spool.Height, spool.FirstFrame!, written, null);
            }
            else
            {
                artifact = await FrameArtifactAsync(frames, outputDir, slug, "world", null, plan.Fps, cancel).ConfigureAwait(false);
            }
            // The files are written; a window still playing its buffer stays open until it is closed. A Ctrl+C here keeps the files
            // and closes the window rather than reporting the run as cancelled.
            await pump.WaitForCloseAsync(cancel).ConfigureAwait(false);
        }
        finally
        {
            // The window closes on every exit, and before userStop is disposed, since a window left open would cancel a disposed source.
            pump?.Dispose();
        }
        if (view || EngineKnobs.StageProfile.Value)
        {
            Logs.Info("[World] Where the time went:\n" + WorldStageTimings.Report());
        }
        artifact.Meta["fps"] = plan.Fps.ToString(CultureInfo.InvariantCulture);
        artifact.Meta["seed"] = plan.Seed.ToString(CultureInfo.InvariantCulture);
        // Planning adjustments (a truncated camera path, an expanded action script) are reported with the artifact.
        for (int i = 0; i < plan.Notes.Count; i++)
        {
            artifact.Meta[$"note{i + 1}"] = plan.Notes[i];
        }
        return artifact;
    }

    /// <summary>Steers a streaming world session from the keyboard until <paramref name="stop"/> is cancelled. A terminal reports
    /// key presses but not releases, so each of <c>wasdijkl</c> toggles its control (pressing one direction of an axis releases
    /// the opposite one), space or <c>x</c> releases everything, and <c>q</c> or Esc cancels <paramref name="stop"/>. Every change
    /// is sent as the key set now held, which the stream applies from its next chunk.</summary>
    private static void DriveWorldFromKeyboard(IWorldSession session, CancellationTokenSource stop)
    {
        const string Controls = "wasdijkl";
        const string Opposites = "sdwaklij";
        List<char> held = [];
        while (!stop.IsCancellationRequested)
        {
            if (!Console.KeyAvailable)
            {
                stop.Token.WaitHandle.WaitOne(20);
                continue;
            }
            ConsoleKeyInfo key = Console.ReadKey(intercept: true);
            char pressed = char.ToLowerInvariant(key.KeyChar);
            if (key.Key == ConsoleKey.Escape || pressed == 'q')
            {
                stop.Cancel();
                return;
            }
            int control = Controls.IndexOf(pressed);
            if (pressed == ' ' || pressed == 'x')
            {
                held.Clear();
            }
            else if (control >= 0)
            {
                if (!held.Remove(pressed))
                {
                    held.Remove(Opposites[control]);
                    held.Add(pressed);
                }
            }
            else
            {
                continue;
            }
            try
            {
                session.SendAction(held.Count == 0 ? "none" : new string(held.ToArray()));
            }
            catch (ObjectDisposedException)
            {
                return;
            }
        }
    }

    /// <summary>Resolves the action plan: an explicit comma-separated <paramref name="actionsOption"/>, else a per-model demo plan.</summary>
    /// <remarks>DIAMOND/Breakout fires then alternates left/right to show paddle response; everything else uses Oasis's canned
    /// forward walk.</remarks>
    private static string[] ResolveActionPlan(string? actionsOption, string? catalogId)
    {
        if (!string.IsNullOrWhiteSpace(actionsOption))
        {
            string[] actions = actionsOption.Split(',', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries);
            // A value like "," names nothing, and a rollout indexes the plan modulo its length.
            if (actions.Length == 0)
            {
                throw new ArgumentException($"--actions \"{actionsOption}\" names no action; give a comma-separated list such as \"w-24,d-24\".");
            }
            return actions;
        }
        return string.Equals(catalogId, "diamond", StringComparison.OrdinalIgnoreCase)
            ? ["fire", "right", "right", "right", "right", "left", "left", "left", "left"] : ["forward"];
    }

    /// <summary>Keep an omitted restore area unset. A chained restore never inherits generation dimensions or sampling controls.</summary>
    internal static RestoreRequest BuildRestoreRequest(ParamState parameters, bool chained)
    {
        RestoreRequest restore = new()
        {
            Memory = parameters.Memory,
            Vram = ParseVramOverrides(parameters),
            Device = parameters.GetStringOrNull("restore-device"),
            TargetWidth = parameters.GetIntOrNull(chained ? "restore-width" : "width"),
            TargetHeight = parameters.GetIntOrNull(chained ? "restore-height" : "height"),
        };
        return chained ? restore : restore with
        {
            ClipFrames = parameters.GetIntOrNull("clip-frames"),
            Overlap = parameters.GetIntOrNull("overlap"),
            Strength = parameters.GetFloatOrNull("strength"),
            Fps = parameters.GetDoubleOrNull("fps"),
            Seed = parameters.GetIntOrNull("seed") is int s and >= 0 ? s : null,
        };
    }

    /// <summary>Video/image restoration through <see cref="IRestoreService"/>; video inputs are decoded ONCE here (ffmpeg subprocess) so the source fps is known for the MP4 remux.</summary>
    private static async Task<GeneratedArtifact> RestoreAsync(
        IInferenceEngine engine, ModelSpec spec, string prompt, ParamState parameters, string? outputDir,
        bool quiet, CancellationToken cancel)
    {
        string inputPath = prompt.Trim().Trim('"');
        if (!File.Exists(inputPath))
        {
            throw new FileNotFoundException($"Restore input not found: {inputPath}");
        }
        bool isImage = Path.GetExtension(inputPath).ToLowerInvariant() is ".png" or ".bmp" or ".jpg" or ".jpeg";

        double sourceFps = 25.0;
        RestoreRequest request;
        RestoreRequest baseRequest = BuildRestoreRequest(parameters, chained: false);
        if (isImage)
        {
            request = baseRequest with { Image = LoadImage(inputPath) };
        }
        else
        {
            HartsyInference.Video.Encoding.FfmpegProcessDecoder decoder =
                await Engine.FfmpegRuntime.DecoderAsync(cancel).ConfigureAwait(false);
            HartsyInference.Video.Encoding.FfmpegProcessDecoder.Result decoded =
                await decoder.DecodeFileAsync(inputPath, cancel).ConfigureAwait(false);
            sourceFps = decoded.Fps;
            request = baseRequest with
            {
                Frames = decoded.Frames
                    .Select(f => new ImageData { Rgb = f, Width = decoded.Width, Height = decoded.Height })
                    .ToList(),
            };
        }

        ConsoleStepProgress? progress = quiet ? null : new ConsoleStepProgress("restore");
        List<VideoFrame> frames = new List<VideoFrame>();
        try
        {
            await foreach (VideoFrame frame in engine.Restore.RestoreAsync(spec, request, progress, cancel).ConfigureAwait(false))
            {
                frames.Add(frame);
            }
        }
        finally
        {
            progress?.Finish();
        }

        string slug = Path.GetFileNameWithoutExtension(inputPath);
        GeneratedArtifact artifact = await FrameArtifactAsync(frames, outputDir, slug, "restore", null,
            (int)Math.Round(request.Fps ?? sourceFps), cancel).ConfigureAwait(false);
        return artifact;
    }

    /// <summary>Writes a frame sequence to disk and describes it, previewing the first frame inline.</summary>
    private static async Task<GeneratedArtifact> FrameArtifactAsync(IReadOnlyList<VideoFrame> frames, string? outputDir, string slug, string label,
        AudioBuffer? audio, int fps, CancellationToken cancel)
    {
        if (frames.Count == 0)
        {
            throw new InvalidOperationException($"The {label} pipeline produced no frames.");
        }
        int width = frames[0].Width;
        int height = frames[0].Height;
        byte[][] pixels = new byte[frames.Count][];
        for (int i = 0; i < frames.Count; i++)
        {
            pixels[i] = frames[i].Rgb;
        }
        VideoOutputWriter.Written written = await VideoOutputWriter.WriteAsync(
            pixels, width, height, outputDir ?? RepoPaths.OutputRoot(), slug, audio, fps, cancel).ConfigureAwait(false);
        return DescribeFrames(frames.Count, width, height, frames[0].Rgb, written, audio);
    }

    /// <summary>Describes a frame sequence already on disk, previewing its first frame inline.</summary>
    private static GeneratedArtifact DescribeFrames(int count, int width, int height, byte[] firstFrame,
        VideoOutputWriter.Written written, AudioBuffer? audio)
    {
        GeneratedArtifact artifact = new GeneratedArtifact
        {
            Kind = ArtifactKind.Video,
            Extension = "png",
            Text = $"{count} frames ({width}x{height}) → {written.Directory}"
                + (written.AudioPath is null ? "" : $" + {audio!.Seconds:0.0}s audio.wav")
                + (written.Mp4Path is null ? "" : " + video.mp4"),
            PreviewRgb = firstFrame,
            PreviewWidth = width,
            PreviewHeight = height,
            SelfWritten = true,
        };
        artifact.Meta["frames"] = count.ToString(CultureInfo.InvariantCulture);
        artifact.Meta["size"] = $"{width}x{height}";
        if (written.Mp4Path is not null)
        {
            artifact.Meta["mp4"] = written.Mp4Path;
        }
        return artifact;
    }

    /// <summary>Reads an audio file into an <see cref="AudioClip"/>, or null when <paramref name="path"/> is null/empty.</summary>
    /// <remarks>Throws if a path was given but does not exist.</remarks>
    internal static AudioClip? LoadAudioClip(string? path)
    {
        if (string.IsNullOrWhiteSpace(path))
        {
            return null;
        }
        string trimmed = path.Trim().Trim('"');
        if (!File.Exists(trimmed))
        {
            throw new FileNotFoundException($"Audio file not found: {trimmed}");
        }
        return new AudioClip { Data = File.ReadAllBytes(trimmed), Format = Path.GetExtension(trimmed).TrimStart('.').ToLowerInvariant() };
    }

    /// <summary>Writes each named stem as its own WAV into a fresh subdirectory since a stem set has no single-file artifact.</summary>
    /// <remarks>Mirrors <see cref="FrameWriter"/>'s "one call, N files" shape.</remarks>
    private static GeneratedArtifact StemsArtifact(StemsResult stems, string? outputDir, string slug)
    {
        if (stems.Stems.Count == 0)
        {
            throw new InvalidOperationException("The separation model produced no stems.");
        }
        string baseDir = outputDir ?? RepoPaths.OutputRoot();
        Directory.CreateDirectory(baseDir);
        string stemSlug = Slug.Make(slug);
        string dir = ArtifactWriter.NextAvailablePath(baseDir, i => $"{stemSlug}-stems-{i:D3}", Directory.Exists, () => $"{stemSlug}-stems-{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        foreach (KeyValuePair<string, byte[]> stem in stems.Stems)
        {
            File.WriteAllBytes(Path.Combine(dir, $"{stem.Key}.{stems.Format}"), stem.Value);
        }
        return new GeneratedArtifact
        {
            Kind = ArtifactKind.Audio,
            Extension = stems.Format,
            Text = $"{stems.Stems.Count} stem(s) ({string.Join(", ", stems.Stems.Keys)}) @ {stems.SampleRate} Hz → {dir}",
            SelfWritten = true,
        };
    }

    /// <summary>Wraps an <see cref="AudioResult"/> as a saveable artifact with its duration/rate footer.</summary>
    private static GeneratedArtifact AudioArtifact(AudioResult result, string label)
    {
        GeneratedArtifact artifact = new GeneratedArtifact
        {
            Kind = ArtifactKind.Audio,
            FileBytes = result.Data,
            Extension = result.Format,
            Text = $"{result.DurationSeconds:F1}s of {label} ({result.SampleRate} Hz)",
        };
        artifact.Meta["seconds"] = result.DurationSeconds.ToString("F1", CultureInfo.InvariantCulture);
        artifact.Meta["sample_rate"] = result.SampleRate.ToString(CultureInfo.InvariantCulture);
        CopyMeta(result.Meta, artifact);
        return artifact;
    }

    /// <summary>Human-readable one-liner for a vision result, matching the mode that produced it.</summary>
    private static string Describe(VisionResult result)
    {
        if (result.Embedding is { Length: > 0 } embedding)
        {
            StringBuilder preview = new StringBuilder();
            int shown = Math.Min(8, embedding.Length);
            for (int i = 0; i < shown; i++)
            {
                preview.Append(i == 0 ? "" : ", ").Append(embedding[i].ToString("F4", CultureInfo.InvariantCulture));
            }
            return $"{embedding.Length}-dim embedding: [{preview}, …]";
        }
        if (result.Detections is { Count: > 0 } detections)
        {
            StringBuilder lines = new StringBuilder();
            foreach (Detection d in detections)
            {
                lines.Append(d.Label)
                    .Append(' ').Append(d.Score.ToString("F2", CultureInfo.InvariantCulture))
                    .Append("  (").Append(d.X).Append(',').Append(d.Y)
                    .Append(")-(").Append(d.X + d.Width).Append(',').Append(d.Y + d.Height).Append(")\n");
            }
            return lines.ToString().TrimEnd('\n');
        }
        if (result.Masks is { Count: > 0 } masks)
        {
            return $"{masks.Count} mask(s) at {masks[0].Width}x{masks[0].Height}";
        }
        return "(no results)";
    }

    /// <summary>Merges a service's free-form metadata into the artifact footer without clobbering CLI-set keys.</summary>
    private static void CopyMeta(IReadOnlyDictionary<string, string> meta, GeneratedArtifact artifact)
    {
        foreach (KeyValuePair<string, string> entry in meta)
        {
            artifact.Meta.TryAdd(entry.Key, entry.Value);
        }
    }

    /// <summary>The img2img init from <c>--init-image</c> / <c>--creativity</c> / <c>--init-image-mode</c>, or null for text-to-image.</summary>
    private static Img2Img? BuildImg2Img(ParamState parameters, ModelSpec spec)
    {
        string? initPath = parameters.GetStringOrNull("init-image");
        if (initPath is null)
        {
            return null;
        }
        Img2Img img2img = new Img2Img { InitImage = LoadImage(initPath) };
        double? creativity = parameters.GetDoubleOrNull("creativity");
        if (creativity is not null)
        {
            img2img = img2img with { Creativity = creativity.Value };
        }
        else if (parameters.GetStringOrNull("mask") is not null && Flux1Recipe.IsFillCatalogId(spec.Catalog?.Id))
        {
            // A Fill model conditions on the masked image and regenerates the masked area, so a mask starts it at full denoise.
            // Other models keep their own default: 0.6 keeps part of the masked content.
            img2img = img2img with { Creativity = 1.0 };
        }
        return parameters.GetStringOrNull("init-image-mode") switch
        {
            "denoise" => img2img with { Mode = Img2ImgMode.Denoise },
            "reference" => img2img with { Mode = Img2ImgMode.Reference },
            null or "auto" => img2img,
            string mode => throw new ArgumentException($"Unknown --init-image-mode '{mode}'; expected denoise, reference or auto."),
        };
    }

    /// <summary>The Redux Extra keys from <c>--style-model</c> and its strength knobs; empty when Redux is off.</summary>
    internal static IReadOnlyDictionary<string, object> BuildImageExtra(ParamState parameters)
    {
        Dictionary<string, object> extra = new Dictionary<string, object>(StringComparer.Ordinal);
        if (parameters.GetStringOrNull("style-model") is { Length: > 0 } styleModel)
        {
            extra[HartsyInference.Engine.Features.RequestExtras.ReduxStyleModel] = styleModel;
        }
        if (parameters.GetDoubleOrNull("redux-multiply") is { } reduxMultiply)
        {
            extra[HartsyInference.Engine.Features.RequestExtras.ReduxMultiply] = reduxMultiply;
        }
        if (parameters.GetDoubleOrNull("redux-merge") is { } reduxMerge)
        {
            extra[HartsyInference.Engine.Features.RequestExtras.ReduxMerge] = reduxMerge;
        }
        if (parameters.GetDoubleOrNull("redux-apply-start") is { } reduxApplyStart)
        {
            extra[HartsyInference.Engine.Features.RequestExtras.ReduxApplyStart] = reduxApplyStart;
        }
        (string Flag, string Key)[] layeredNumbers =
        [
            ("layers", HartsyInference.Engine.Features.RequestExtras.LayeredLayers),
            ("layer-resolution", HartsyInference.Engine.Features.RequestExtras.LayeredResolution),
        ];
        foreach ((string flag, string key) in layeredNumbers)
        {
            if (parameters.GetDoubleOrNull(flag) is { } value)
            {
                extra[key] = value;
            }
        }
        if (parameters.GetBool("no-layer-cfg-normalize", false))
        {
            extra[HartsyInference.Engine.Features.RequestExtras.LayeredCfgNormalize] = false;
        }
        (string Flag, string Key)[] slgLists =
        [
            ("slg-uncond-layers", HartsyInference.Engine.Features.RequestExtras.SlgUncondSkipLayers),
            ("slg-layers", HartsyInference.Engine.Features.RequestExtras.SlgLayers),
        ];
        foreach ((string flag, string key) in slgLists)
        {
            if (parameters.GetStringOrNull(flag) is { Length: > 0 } layers)
            {
                extra[key] = layers;
            }
        }
        (string Flag, string Key)[] slgNumbers =
        [
            ("slg-scale", HartsyInference.Engine.Features.RequestExtras.SlgScale),
            ("slg-start", HartsyInference.Engine.Features.RequestExtras.SlgStart),
            ("slg-stop", HartsyInference.Engine.Features.RequestExtras.SlgStop),
        ];
        foreach ((string flag, string key) in slgNumbers)
        {
            if (parameters.GetDoubleOrNull(flag) is { } value)
            {
                extra[key] = value;
            }
        }
        (string Flag, string Key)[] irisStrings =
        [
            ("iris-task", HartsyInference.Engine.Features.RequestExtras.IrisZTask),
            ("iris-depth-format", HartsyInference.Engine.Features.RequestExtras.IrisZDepthFormat),
            ("iris-input-depth-format", HartsyInference.Engine.Features.RequestExtras.IrisZInputDepthFormat),
            ("iris-joint-depth", HartsyInference.Engine.Features.RequestExtras.IrisZJointDepth),
        ];
        foreach ((string flag, string key) in irisStrings)
        {
            if (parameters.GetStringOrNull(flag) is { Length: > 0 } value)
            {
                extra[key] = value;
            }
        }
        (string Flag, string Key)[] irisInts =
        [
            ("iris-resolution", HartsyInference.Engine.Features.RequestExtras.IrisZResolution),
            ("iris-depth-steps", HartsyInference.Engine.Features.RequestExtras.IrisZDepthSteps),
            ("iris-depth-seeds", HartsyInference.Engine.Features.RequestExtras.IrisZDepthSeeds),
        ];
        foreach ((string flag, string key) in irisInts)
        {
            if (parameters.GetIntOrNull(flag) is { } value)
            {
                extra[key] = value;
            }
        }
        if (parameters.GetStringOrNull("prompt-upsampler") is { Length: > 0 } upsampler)
        {
            extra[HartsyInference.Engine.Features.RequestExtras.PromptUpsampler] = upsampler;
        }
        if (parameters.GetStringOrNull("prompt-upsampler-precision") is { Length: > 0 } upsamplerPrecision)
        {
            extra[HartsyInference.Engine.Features.RequestExtras.PromptUpsamplerPrecision] = upsamplerPrecision;
        }
        if (parameters.GetStringOrNull("snapback") is { Length: > 0 } snapback)
        {
            extra[HartsyInference.Engine.Features.RequestExtras.EditSnapback] = snapback;
        }
        if (parameters.GetStringOrNull("magic-prompt") is { Length: > 0 } magicPrompt)
        {
            extra[HartsyInference.Engine.Features.RequestExtras.MagicPromptAdapter] = Path.GetFullPath(magicPrompt);
        }
        if (parameters.GetStringOrNull("reference-kv-cache") is { Length: > 0 } kvCache)
        {
            extra[HartsyInference.Engine.Features.RequestExtras.ReferenceKvCache] = kvCache;
        }
        if (parameters.GetIntOrNull("reference-max-pixels") is { } maxPixels)
        {
            extra[HartsyInference.Engine.Features.RequestExtras.ReferenceMaxPixels] = maxPixels;
        }
        if (parameters.GetStringOrNull("reference-layout") is { Length: > 0 } layout)
        {
            extra[HartsyInference.Engine.Features.RequestExtras.ReferenceLayout] = layout;
        }
        if (parameters.GetIntOrNull("reference-scale") is { } refScale)
        {
            extra[HartsyInference.Engine.Features.RequestExtras.ReferenceScale] = refScale;
        }
        if (parameters.GetIntOrNull("reference-vision-pixels") is { } visionPixels)
        {
            extra[HartsyInference.Engine.Features.RequestExtras.ReferenceVisionPixels] = visionPixels;
        }
        if (parameters.GetStringOrNull("reference-adapter") is { } adapter)
        {
            extra[HartsyInference.Engine.Features.RequestExtras.ReferenceAdapter] = adapter;
        }
        if (parameters.GetFloatOrNull("reference-strength") is { } adapterStrength)
        {
            extra[HartsyInference.Engine.Features.RequestExtras.ReferenceStrength] = adapterStrength;
        }
        if (parameters.GetFloatOrNull("reference-guidance") is { } referenceGuidance)
        {
            extra[HartsyInference.Engine.Features.RequestExtras.ReferenceGuidance] = referenceGuidance;
        }
        if (parameters.GetStringOrNull("reference-correction") is { } correction)
        {
            extra[HartsyInference.Engine.Features.RequestExtras.ReferenceCorrection] = correction;
        }
        if (parameters.GetFloatOrNull("reference-rescale-phi") is { } phi)
        {
            extra[HartsyInference.Engine.Features.RequestExtras.ReferenceRescalePhi] = phi;
        }
        if (parameters.GetFloatOrNull("reference-start") is { } start)
        {
            extra[HartsyInference.Engine.Features.RequestExtras.ReferenceStart] = start;
        }
        if (parameters.GetFloatOrNull("reference-end") is { } end)
        {
            extra[HartsyInference.Engine.Features.RequestExtras.ReferenceEnd] = end;
        }
        if (parameters.GetStringOrNull("reference-outside") is { } outside)
        {
            extra[HartsyInference.Engine.Features.RequestExtras.ReferenceOutside] = outside;
        }
        return extra;
    }

    /// <summary>The inpaint mask from <c>--mask</c> and its grow/blur knobs, or null when no mask was given.</summary>
    private static Inpaint? BuildInpaint(ParamState parameters)
    {
        string? maskPath = parameters.GetStringOrNull("mask");
        if (maskPath is null)
        {
            return null;
        }
        Inpaint inpaint = new Inpaint { Mask = LoadImage(maskPath) };
        int? grow = parameters.GetIntOrNull("mask-grow");
        int? blur = parameters.GetIntOrNull("mask-blur");
        int? shrinkGrow = parameters.GetIntOrNull("mask-shrink-grow");
        if (grow is not null)
        {
            inpaint = inpaint with { Grow = grow.Value };
        }
        if (blur is not null)
        {
            inpaint = inpaint with { Blur = blur.Value };
        }
        return shrinkGrow is null ? inpaint : inpaint with { ShrinkGrow = shrinkGrow.Value };
    }

    /// <summary>The LoRA stack from the newline-joined --lora/--lora-weight pair; null when none were given.</summary>
    private static LoraStack? BuildLoraStack(ParamState parameters)
    {
        string[]? names = SplitPaths(parameters.GetStringOrNull("loras"));
        if (names is null || names.Length == 0)
        {
            return null;
        }
        string[]? weights = SplitPaths(parameters.GetStringOrNull("lora-weights"));
        List<LoraEntry> entries = [];
        for (int i = 0; i < names.Length; i++)
        {
            double weight = weights is not null && i < weights.Length
                && double.TryParse(weights[i], NumberStyles.Float, CultureInfo.InvariantCulture, out double w) ? w : 1.0;
            entries.Add(new LoraEntry { Model = names[i], Weight = weight });
        }
        return new LoraStack { Entries = entries };
    }

    /// <summary>Builds the reference clips, pairing each soundtrack to the same-position clip; a missing entry leaves that clip silent rather than shifting the pairing.</summary>
    /// <summary>Total chain frames from either the frame or the seconds flag; seconds convert at H3's native rate.</summary>
    private static int? ResolveChainTotalFrames(ParamState parameters, ModelSpec spec)
    {
        if (parameters.GetIntOrNull("chain-frames") is int frames)
        {
            return frames;
        }
        // Seconds convert at the family's native rate: LongCat-Video-Avatar generates at 25 fps, MiniMax-H3 at its own rate.
        bool longCatAvatar = spec.Catalog?.Id == "longcat-avatar" || spec.Requested.StartsWith("longcat-avatar", StringComparison.OrdinalIgnoreCase);
        int nativeFps = longCatAvatar ? LongCatAvatarRecipe.OutputFps : MiniMaxH3Geometry.Fps;
        return parameters.GetDoubleOrNull("chain-seconds") is double seconds
            ? (int)Math.Round(seconds * nativeFps)
            : null;
    }

    /// <summary>The two speakers of a multi-speaker video, or null when no speaker option was passed. What a family cannot run is refused by the
    /// engine's planning; only the option text is checked here.</summary>
    internal static VideoSpeakers? BuildSpeakers(ParamState parameters)
    {
        string? firstAudio = parameters.GetStringOrNull("speaker1-audio"), secondAudio = parameters.GetStringOrNull("speaker2-audio");
        string? firstBox = parameters.GetStringOrNull("speaker1-box"), secondBox = parameters.GetStringOrNull("speaker2-box");
        string? timing = parameters.GetStringOrNull("speaker-timing");
        string[]? silent = SplitPaths(parameters.GetStringOrNull("silent-boxes"));
        if (firstAudio is null && secondAudio is null && firstBox is null && secondBox is null && timing is null && silent is null)
        {
            return null;
        }
        return new VideoSpeakers
        {
            First = new VideoSpeaker { Audio = LoadAudioClip(firstAudio), Box = ParseSpeakerBox(firstBox, "--speaker1-box") },
            Second = new VideoSpeaker { Audio = LoadAudioClip(secondAudio), Box = ParseSpeakerBox(secondBox, "--speaker2-box") },
            Timing = timing?.Trim().ToLowerInvariant() switch
            {
                null or "parallel" or "para" => VideoSpeakerTiming.Parallel,
                "sequential" or "add" => VideoSpeakerTiming.Sequential,
                _ => throw new ArgumentException($"--speaker-timing is parallel or sequential, not '{timing}'."),
            },
            SilentBoxes = silent?.Select(box => ParseSpeakerBox(box, "--silent-box")!).ToList(),
        };
    }

    private static VideoSpeakerBox? ParseSpeakerBox(string? text, string option)
    {
        if (text is null)
        {
            return null;
        }
        string[] parts = text.Split(',', StringSplitOptions.TrimEntries);
        int[] values = new int[4];
        if (parts.Length != 4 || !parts.Select((part, i) => int.TryParse(part, NumberStyles.Integer, CultureInfo.InvariantCulture, out values[i]))
            .ToArray().All(static parsed => parsed))
        {
            throw new ArgumentException($"{option} takes four whole numbers y_min,x_min,y_max,x_max, not '{text}'.");
        }
        return new VideoSpeakerBox { YMin = values[0], XMin = values[1], YMax = values[2], XMax = values[3] };
    }

    private static List<ReferenceVideo>? BuildReferenceVideos(ParamState parameters)
    {
        string[]? paths = SplitPaths(parameters.GetStringOrNull("ref-videos"));
        if (paths is null)
        {
            return null;
        }
        string[] soundtracks = SplitPaths(parameters.GetStringOrNull("ref-video-audios")) ?? [];
        List<ReferenceVideo> videos = new List<ReferenceVideo>(paths.Length);
        for (int i = 0; i < paths.Length; i++)
        {
            videos.Add(new ReferenceVideo
            {
                Video = LoadVideoClip(paths[i]),
                Audio = i < soundtracks.Length ? LoadAudioClip(soundtracks[i]) : null,
            });
        }
        return videos;
    }

    /// <summary>Reads a video container off disk as the Engine's encoded-video payload.</summary>
    private static VideoClip LoadVideoClip(string clipPath)
    {
        string path = clipPath.Trim().Trim('"');
        if (!File.Exists(path))
        {
            throw new FileNotFoundException($"Video file not found: {path}");
        }
        string extension = Path.GetExtension(path).TrimStart('.');
        return new VideoClip
        {
            Data = File.ReadAllBytes(path),
            Format = extension.Length == 0 ? null : extension.ToLowerInvariant(),
        };
    }

    /// <summary>Splits a newline-joined repeatable option back into its paths; null when the option was absent.</summary>
    private static string[]? SplitPaths(string? joined) =>
        string.IsNullOrWhiteSpace(joined) ? null : joined.Split('\n', StringSplitOptions.RemoveEmptyEntries);

    /// <summary>Reads the cola3d scene prompt from <c>--prompt-mask</c> or <c>--prompt-point</c>; null when neither is given.</summary>
    private static SceneMeshPrompt? LoadScenePrompt(ParamState parameters)
    {
        string[]? maskPaths = SplitPaths(parameters.GetStringOrNull("prompt-mask"));
        string[]? pointTexts = SplitPaths(parameters.GetStringOrNull("prompt-point"));
        if (maskPaths is null && pointTexts is null)
        {
            return null;
        }
        if (maskPaths is not null && pointTexts is not null)
        {
            throw new ArgumentException("Give --prompt-mask or --prompt-point, not both.");
        }
        if (maskPaths is not null)
        {
            return new SceneMeshPrompt { Masks = maskPaths.Select(LoadPromptMask).ToList() };
        }
        return new SceneMeshPrompt { Points = pointTexts!.Select(ParseScenePoint).ToList() };
    }

    /// <summary>Reads one mask PNG; the red channel is the coverage.</summary>
    private static ScenePromptMask LoadPromptMask(string path)
    {
        ImageData image = LoadImage(path);
        byte[] coverage = new byte[image.Width * image.Height];
        for (int i = 0; i < coverage.Length; i++)
        {
            coverage[i] = image.Rgb[i * 3];
        }
        return new ScenePromptMask { Coverage = coverage, Width = image.Width, Height = image.Height };
    }

    /// <summary>Parses <c>x,y,z</c> in the scene mesh's units.</summary>
    private static ScenePoint ParseScenePoint(string text)
    {
        string[] parts = text.Split(',', StringSplitOptions.TrimEntries);
        if (parts.Length != 3 || !float.TryParse(parts[0], NumberStyles.Float, CultureInfo.InvariantCulture, out float x)
            || !float.TryParse(parts[1], NumberStyles.Float, CultureInfo.InvariantCulture, out float y)
            || !float.TryParse(parts[2], NumberStyles.Float, CultureInfo.InvariantCulture, out float z))
        {
            throw new ArgumentException($"Prompt point '{text}' must be three numbers as x,y,z.");
        }
        return new ScenePoint(x, y, z);
    }

    /// <summary>The Hunyuan3D-Omni control from <c>--control</c>, <c>--control-file</c> and <c>--control-values</c>, or null when none is given (the engine then rejects a model that needs one, and any other model that was given one).</summary>
    internal static MeshControl? LoadMeshControl(ParamState parameters)
    {
        string? kindText = parameters.GetStringOrNull("control"), file = parameters.GetStringOrNull("control-file"), values = parameters.GetStringOrNull("control-values");
        if (kindText is null)
        {
            if (file is not null || values is not null)
                throw new ArgumentException("--control-file and --control-values need --control point, voxel, bbox or pose.");
            return null;
        }
        MeshControlKind kind = kindText.Trim().ToLowerInvariant() switch
        {
            "point" => MeshControlKind.Point,
            "voxel" => MeshControlKind.Voxel,
            "bbox" or "box" => MeshControlKind.BoundingBox,
            "pose" => MeshControlKind.Pose,
            _ => throw new ArgumentException($"Unknown control '{kindText}'. Expected point, voxel, bbox or pose."),
        };
        if (kind is MeshControlKind.Point or MeshControlKind.Voxel)
        {
            if (file is null || values is not null)
                throw new ArgumentException($"A {kindText} control takes --control-file (not --control-values).");
            string path = file.Trim().Trim('"');
            if (!File.Exists(path))
                throw new FileNotFoundException($"Control file not found: {path}");
            string format = Path.GetExtension(path).TrimStart('.').ToLowerInvariant();
            return new MeshControl { Kind = kind, Geometry = new SceneMeshData { Data = File.ReadAllBytes(path), Format = format } };
        }
        if (kind == MeshControlKind.BoundingBox && file is not null)
            throw new ArgumentException("A bbox control takes --control-values (length,height,width), not a file.");
        if (file is not null && values is not null)
            throw new ArgumentException($"A {kindText} control takes --control-file or --control-values, not both.");
        string? posePath = file?.Trim().Trim('"');
        if (posePath is not null && !File.Exists(posePath))
            throw new FileNotFoundException($"Control file not found: {posePath}");
        string text = values ?? (posePath is not null ? File.ReadAllText(posePath) : throw new ArgumentException($"A {kindText} control takes --control-values" + (kind == MeshControlKind.Pose ? " or --control-file." : ".")));
        float[] numbers = [.. text.Split([',', ' ', '\t', '\r', '\n'], StringSplitOptions.RemoveEmptyEntries).Select(n =>
            float.TryParse(n, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out float v) ? v : throw new ArgumentException($"'{n}' is not a number in the control."))];
        return new MeshControl { Kind = kind, Values = numbers };
    }

    /// <summary>Reads a scene mesh (obj or glb) for the cola3d route; the format comes from its extension.</summary>
    private static SceneMeshData LoadSceneMesh(string promptPath)
    {
        string path = promptPath.Trim().Trim('"');
        if (!File.Exists(path))
        {
            throw new FileNotFoundException($"Input scene mesh not found: {path}");
        }
        return new SceneMeshData { Data = File.ReadAllBytes(path), Format = SceneMeshReader.FormatOf(path) };
    }

    /// <summary>The <see cref="MeshQuality"/> named by <c>--quality</c>; unset is <see cref="MeshQuality.Default"/>.</summary>
    private static MeshQuality ParseMeshQuality(string? text) =>
        text is null ? MeshQuality.Default
        : Enum.TryParse(text, ignoreCase: true, out MeshQuality quality) && Enum.IsDefined(quality) ? quality
        : throw new ArgumentException($"--quality must be default, high or max; got '{text}'.");

    /// <summary>The Idol framing named on the command line: <c>object</c> (the default) or <c>photo</c>.</summary>
    internal static MeshFraming ParseMeshFraming(string? text) => string.IsNullOrWhiteSpace(text) ? MeshFraming.Object
        : text.Trim().ToLowerInvariant() switch
        {
            "object" => MeshFraming.Object,
            "photo" => MeshFraming.Photo,
            _ => throw new ArgumentException($"--framing is object or photo; got '{text}'."),
        };

    /// <summary>The <c>--preprocess</c> value: none (the default) or auto.</summary>
    internal static MeshPreprocess ParseMeshPreprocess(string? text) => string.IsNullOrWhiteSpace(text) ? MeshPreprocess.None
        : !int.TryParse(text, out _) && Enum.TryParse(text, ignoreCase: true, out MeshPreprocess preprocess) && Enum.IsDefined(preprocess) ? preprocess
        : throw new ArgumentException($"--preprocess must be none or auto; got '{text}'.");

    /// <summary>The extra views from <c>--view side=path</c> (one per line), or null when none are given; the engine checks the sides are distinct and that the model takes views.</summary>
    internal static IReadOnlyList<MeshViewImage>? LoadMeshViews(string? text)
    {
        if (string.IsNullOrWhiteSpace(text))
            return null;
        List<MeshViewImage> views = [];
        foreach (string entry in text.Split('\n', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            int split = entry.IndexOf('=');
            string side = split < 0 ? "" : entry[..split].Trim();
            if (split < 0 || int.TryParse(side, out _) || !Enum.TryParse(side, ignoreCase: true, out MeshView view) || !Enum.IsDefined(view))
                throw new ArgumentException($"--view takes side=path with side left, back or right; got '{entry}'.");
            string path = entry[(split + 1)..].Trim().Trim('"');
            if (!File.Exists(path))
                throw new FileNotFoundException($"--view {side}: no file at '{path}'.", path);
            views.Add(new MeshViewImage { View = view, Image = LoadMeshImage(path) });
        }
        return views;
    }

    /// <summary>A mesh input image with its alpha plane and EXIF orientation applied; a non-PNG file goes through <see cref="LoadImage"/>.</summary>
    private static ImageData LoadMeshImage(string promptPath)
    {
        string path = promptPath.Trim().Trim('"');
        if (!path.EndsWith(".png", StringComparison.OrdinalIgnoreCase) || !File.Exists(path))
        {
            return LoadImage(promptPath);
        }

        DecodedPng png = PngDecoder.DecodeWithAlpha(File.ReadAllBytes(path));
        return new ImageData { Rgb = png.Rgb, Alpha = png.Alpha, Width = png.Width, Height = png.Height };
    }

    /// <summary>Fails when <c>--mask</c> is given for a model that does not read one, so it is never silently dropped (cola3d reads <c>--prompt-mask</c>, the paint models <c>--image</c>).</summary>
    internal static void RejectMaskForOtherModels(string? maskPath, string meshId)
    {
        if (!string.IsNullOrWhiteSpace(maskPath) && meshId != MeshModelIds.Sam3dObjects)
            throw new ArgumentException($"3D model '{meshId}' takes no --mask; the mask belongs to {MeshModelIds.Sam3dObjects}.");
    }

    /// <summary>
    /// The image with <paramref name="maskPath"/>'s red channel as its alpha plane (the object mask of sam3d-objects); the image itself when there is no mask file.
    /// </summary>
    /// <exception cref="ArgumentException">A mask for a model that does not read one, a missing file, or a size that is not the image's.</exception>
    internal static ImageData WithMask(ImageData image, string? maskPath, string meshId)
    {
        if (string.IsNullOrWhiteSpace(maskPath))
            return image;
        RejectMaskForOtherModels(maskPath, meshId);
        string path = maskPath.Trim().Trim('"');
        if (!path.EndsWith(".png", StringComparison.OrdinalIgnoreCase) || !File.Exists(path))
            throw new ArgumentException($"The mask must be an existing PNG file: {path}");
        DecodedPng mask = PngDecoder.DecodeWithAlpha(File.ReadAllBytes(path));
        if (mask.Width != image.Width || mask.Height != image.Height)
            throw new ArgumentException($"The mask is {mask.Width} x {mask.Height} but the image is {image.Width} x {image.Height}; they must match.");
        return image with { Alpha = Sam3dObjectsRequestMapper.AlphaFromMask(mask.Rgb, mask.Width, mask.Height) };
    }

    /// <summary>An image for a text request: a PNG is read with its alpha and EXIF orientation applied (the vision models' own loaders flatten and rotate
    /// their input), anything else as <see cref="LoadImage"/> reads it.</summary>
    private static ImageData LoadUprightImage(string promptPath)
    {
        string path = promptPath.Trim().Trim('"');
        if (!File.Exists(path))
            throw new FileNotFoundException($"Input image not found: {path}");
        byte[] bytes = File.ReadAllBytes(path);
        if (path.EndsWith(".bmp", StringComparison.OrdinalIgnoreCase) || JpegDecoder.IsJpeg(bytes))
            return LoadImage(promptPath);
        return ImageDataCodec.DecodeUprightWithAlpha(bytes);
    }

    /// <summary>Reads an image file (PNG or BMP) into the engine's RGB24 <see cref="ImageData"/> contract.</summary>
    private static ImageData LoadImage(string promptPath)
    {
        string path = promptPath.Trim().Trim('"');
        if (!File.Exists(path))
        {
            throw new FileNotFoundException($"Input image not found: {path}");
        }
        (byte[] rgb, int width, int height) = ImageIo.DecodeFile(path);
        return new ImageData { Rgb = rgb, Width = width, Height = height };
    }

    /// <summary>The per-run VRAM override from <c>--vram-mode</c>, or null when the caller did not ask for one.</summary>
    /// <remarks>Null rather than an explicit Auto: null means "follow the engine", which is a different statement
    /// from "pin Auto" once a host has configured a backend policy.</remarks>
    private static VramOverrides? ParseVramOverrides(ParamState parameters)
    {
        string? mode = parameters.GetStringOrNull("vram-mode");
        if (string.IsNullOrWhiteSpace(mode))
        {
            return null;
        }
        if (!Enum.TryParse(mode.Trim(), ignoreCase: true, out VramTier tier))
        {
            Logs.Warning($"[VRAM] --vram-mode '{mode}' is not recognized; ignoring it. "
                + "Valid: Performance, Auto, Balanced, Aggressive, Maximum.");
            return null;
        }
        return new VramOverrides { Tier = tier };
    }

}
