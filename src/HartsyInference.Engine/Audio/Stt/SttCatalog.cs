using HartsyInference.Audio.Cache;
using HartsyInference.Audio.Models.CohereAsr;
using HartsyInference.Audio.Models.Kyutai;
using HartsyInference.Audio.Pipelines;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Requests;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.Engine.Audio;

/// <summary>The speech-to-text model registry: catalog id → descriptor, plus the shared runner cache.</summary>
internal static class SttCatalog
{
    private static Dictionary<string, SttModelDescriptor>? _registry;

    // Built on first use, not in a static initializer: the descriptor properties below would still be null if the
    // map were materialized while this type's static initializers were still running.
    private static Dictionary<string, SttModelDescriptor> Registry => _registry ??= new(StringComparer.OrdinalIgnoreCase)
    {
        ["whisper"] = Whisper,
        ["distilwhisper"] = DistilWhisper,
        ["moonshine"] = Moonshine,
        ["moonshinestreaming"] = MoonshineStreaming,
        ["kyutaistt"] = Kyutai,
        ["whisperstreaming"] = WhisperStreaming,
        ["sheetsage2"] = SheetSage2,
        ["coheretranscribe"] = CohereTranscribe,
        ["cohere"] = CohereTranscribe,
        ["coheretranscribenano"] = CohereTranscribeNano,
    };

    /// <summary>Resolves a catalog id to its descriptor, or throws naming what is available.</summary>
    internal static SttModelDescriptor Resolve(string id)
    {
        if (Registry.TryGetValue(id ?? string.Empty, out SttModelDescriptor? descriptor))
        {
            return descriptor;
        }
        throw new NotSupportedException(
            $"No transcription model '{id}' is registered. Available: {string.Join(", ", Registry.Keys)} "
            + "(pass a variant as 'id:variant', e.g. 'whisper:large-v3').");
    }

    /// <summary>SheetSage2 — music, not speech. It writes a two-voice lead sheet rather than a sentence, so the
    /// plain transcribe path returns that score as text and the score path returns both of its renderings.
    ///
    /// <para>The weights ship inside the YuE2 repo and are cached under <c>"music"</c> alongside it, so a machine
    /// that already generates with YuE2 does not fetch a second copy.</para></summary>
    internal static SttModelDescriptor SheetSage2 { get; } = new SttModelDescriptor
    {
        InputSampleRate = SheetSage2Pipeline.SampleRate,
        ResolveRepo = variant =>
        {
            string id = (variant ?? string.Empty).Trim();
            return id.Contains('/', StringComparison.Ordinal) ? id : "Comfy-Org/YuE2";
        },
        WritesScore = true,
        CacheCategory = SheetSage2Pipeline.CacheCategory,
        ResolveFiles = (_, _) => Task.FromResult(SheetSage2Pipeline.ModelFiles),
        // The encoder attends over a fixed 7,500 tokens in every one of 24 layers. On the host that is not a slower
        // transcription, it is one that does not come back, so say so rather than start it.
        RequireBackend = RequireSheetSage2Device,
        LoadAsync = async (repo, cancel) =>
        {
            SheetSage2Pipeline pipeline = await SheetSage2Pipeline.LoadAsync(repo, cancel).ConfigureAwait(false);
            return new SttRunner(
                (backend, audio, _) => ScoreOn(pipeline, backend, audio, default, null).FullAbc, pipeline)
            {
                TranscribeCancellable = (backend, audio, _, token) => ScoreOn(pipeline, backend, audio, token, null).FullAbc,
                WeightSource = pipeline.EnumerateWeights,
                Scored = (backend, audio, _, token, progress) =>
                {
                    ScoreTranscription score = ScoreOn(pipeline, backend, audio, token, progress);
                    return new ScoreTranscriptResult
                    {
                        FullAbc = score.FullAbc,
                        MelodyAbc = score.MelodyAbc,
                        Duration = score.Duration,
                        WindowCount = score.WindowCount,
                        Truncated = score.Truncated,
                    };
                },
            };
        },
    };

    private static ScoreTranscription ScoreOn(SheetSage2Pipeline pipeline, IBackend backend, float[] audio, CancellationToken cancel, Action<int, int>? progress)
    {
        RequireSheetSage2Device(backend);
        return pipeline.Transcribe(backend, audio, cancel, progress);
    }

    private static void RequireSheetSage2Device(IBackend backend)
    {
        if (backend.Device.IsCpu)
        {
            throw new NotSupportedException(
                "SheetSage2 needs a GPU: its encoder attends over 7,500 tokens in each of 24 layers, "
                + "which the CPU backend cannot finish in a usable time. Transcribe with 'whisper' instead, "
                + "or run the engine on a CUDA device.");
        }
    }

    /// <summary>Cohere Transcribe 2 — a 48-layer Conformer encoder and an 8-layer decoder over 14 languages, Apache-2.0. <c>coheretranscribe</c> is the 2B model and
    /// <c>coheretranscribe:nano</c> the small one; a full repo id or a local folder passes through. The request's language is a code of the 14 the model was
    /// trained on, and an empty one (or <c>auto</c>) lets the model name the language itself. Clips past one 35-second window are split at their quietest
    /// points inside the model, not by the shared long-form planner, because that is how the reference splits them and the chunks must match it.</summary>
    internal static SttModelDescriptor CohereTranscribe { get; } = CohereDescriptor(forcedRepo: null);

    /// <summary>The nano checkpoint under its own catalog id, so it downloads on its own: <c>coheretranscribenano</c> (the same as <c>coheretranscribe:nano</c>).</summary>
    internal static SttModelDescriptor CohereTranscribeNano { get; } = CohereDescriptor(CohereAsrPipeline.NanoRepo);

    private static SttModelDescriptor CohereDescriptor(string? forcedRepo) => new()
    {
        ResolveRepo = variant => forcedRepo ?? ResolveCohereRepo(variant),
        ResolveFiles = (variant, _) =>
        {
            string repo = forcedRepo ?? ResolveCohereRepo(variant);
            return Task.FromResult<IReadOnlyList<AudioModelFile>>(CohereAsrPipeline.IsPinned(repo) ? CohereAsrPipeline.ModelFiles(repo) : []);
        },
        ResolveRevision = variant =>
        {
            string repo = forcedRepo ?? ResolveCohereRepo(variant);
            return CohereAsrPipeline.IsPinned(repo) ? CohereAsrPipeline.Revision(repo) : null;
        },
        LoadAsync = async (repo, cancel) =>
        {
            CohereAsrPipeline pipeline = Directory.Exists(repo)
                ? CohereAsrPipeline.FromFolder(repo)
                : await CohereAsrPipeline.LoadAsync(repo, cancel).ConfigureAwait(false);
            return new SttRunner((backend, audio, request) => RunCohere(pipeline, backend, audio, request, CancellationToken.None), pipeline)
            {
                TranscribeCancellable = (backend, audio, request, token) => RunCohere(pipeline, backend, audio, request, token),
                WeightSource = pipeline.EnumerateWeights,
                TimedWithText = (backend, audio, request, token) => TimedCohere(pipeline, backend, audio, request, token),
                Timed = (backend, audio, request) => TimedCohere(pipeline, backend, audio, request, CancellationToken.None).Segments,
            };
        },
    };

    /// <summary>The request checks both Cohere decodes share: the model only transcribes, and the audio must fit the request length limit.</summary>
    private static void CheckCohereRequest(float[] audio, AudioRequest request)
    {
        if (request.Translate)
        {
            throw new ArgumentException("Cohere Transcribe transcribes in the spoken language; it has no translate task.", nameof(request));
        }
        double seconds = audio.Length / (double)CohereAsrConfig.SampleRate;
        int limit = EngineKnobs.TranscribeMaxSeconds.Value;
        if (seconds > limit)
        {
            throw new ArgumentException($"The audio is {seconds:0} s; this model transcribes up to {limit} s per request (vram.transcribeMaxSeconds).", nameof(request));
        }
    }

    /// <summary>One Cohere decode. The model windows long audio itself (so the runner declares no window), which means the request length limit is
    /// checked here, and a request to translate is refused because the model only transcribes.</summary>
    private static string RunCohere(CohereAsrPipeline pipeline, IBackend backend, float[] audio, AudioRequest request, CancellationToken cancel)
    {
        CheckCohereRequest(audio, request);
        return pipeline.Transcribe(backend, audio, CohereLanguage(request.Language), cancel: cancel);
    }

    /// <summary>Cohere Transcribe's timed decode: one span per word from the two alignment heads (chunk by chunk for long audio), aligning the request's known
    /// text when it has one (only for a request for word timestamps: a diarization-only request decodes the audio). The words carry the separator the model chose
    /// before them (a space, none inside Chinese and Japanese chunks) and any punctuation of their own; the transcript text comes back beside them, because a word
    /// the alignment could not time has no span. Known text is taken to be in the audio: the heads lay it over the clip and cannot say that it is not there, so a
    /// text that is not spoken still comes back timed. Known text that cannot be laid over the audio at all (more labels than the clip has frames) is refused with
    /// the reason, as an <see cref="ArgumentException"/> (the caller's text and clip do not fit), not replaced by a fresh decode.</summary>
    private static (string Text, IReadOnlyList<SttSegment> Segments) TimedCohere(CohereAsrPipeline pipeline, IBackend backend, float[] audio, AudioRequest request,
        CancellationToken cancel)
    {
        CheckCohereRequest(audio, request);
        string? language = CohereLanguage(request.Language);
        string? known = request.WordTimestamps && !string.IsNullOrWhiteSpace(request.AlignText) ? request.AlignText.Trim() : null;
        return CohereTimedResult(pipeline.TranscribeWithWords(backend, audio, language, text: known, cancel: cancel), known is not null);
    }

    /// <summary>The engine's timed result for a Cohere transcript: one word span each, a word's text carrying the separator the model put before it, and known text
    /// that left words with no frames refused with the reason as an <see cref="ArgumentException"/> (400 at the API).</summary>
    internal static (string Text, IReadOnlyList<SttSegment> Segments) CohereTimedResult(CohereAsrTranscript transcript, bool knownText)
    {
        if (knownText && transcript.Unaligned.Count > 0)
        {
            throw new ArgumentException(
                $"The known text could not be aligned to the audio: {transcript.AlignmentError ?? $"{transcript.Unaligned.Count} words found no frames"}", "request");
        }
        List<SttSegment> segments = new(transcript.Words.Count);
        foreach (CohereAsrWord word in transcript.Words)
        {
            segments.Add(new SttSegment { Text = segments.Count > 0 ? word.Separator + word.Text : word.Text, Start = word.Start, End = word.End, IsWord = true });
        }
        if (transcript.AlignmentError is not null)
        {
            Logs.Warning($"[Audio][STT] Cohere Transcribe: {transcript.AlignmentError}");
        }
        return (transcript.Text, segments);
    }

    /// <summary>Cohere Transcribe variant → repo: the nano for <c>nano</c>, a full repo id or an existing folder as given, else the 2B model.</summary>
    private static string ResolveCohereRepo(string variant)
    {
        string id = (variant ?? string.Empty).Trim();
        if (Directory.Exists(id))
        {
            return id;
        }
        if (id.Contains('/', StringComparison.Ordinal) || id.Contains('\\', StringComparison.Ordinal))
        {
            return CohereAsrPipeline.IsPinned(id)
                ? id
                : throw new ArgumentException($"'{id}' is not a Cohere Transcribe checkpoint this engine pins "
                    + $"({CohereAsrPipeline.FullRepo}, {CohereAsrPipeline.NanoRepo}); pass an existing folder to use another copy.", nameof(variant));
        }
        return id.Contains("nano", StringComparison.OrdinalIgnoreCase) ? CohereAsrPipeline.NanoRepo : CohereAsrPipeline.FullRepo;
    }

    /// <summary>The request's language as the model's prompt wants it: a code, or null for detection (empty or <c>auto</c>).</summary>
    private static string? CohereLanguage(string? language) =>
        string.IsNullOrWhiteSpace(language) || language.Trim().Equals("auto", StringComparison.OrdinalIgnoreCase) ? null : language.Trim();

    /// <summary>OpenAI Whisper. Honors the request's language and translate task on the multilingual checkpoints; the English-only <c>*.en</c> releases (<c>whisper:small.en</c> etc.) have no slot for either and ignore them.</summary>
    internal static SttModelDescriptor Whisper { get; } = new SttModelDescriptor
    {
        ResolveRepo = ResolveWhisperRepo,
        ResolveFiles = (_, _) => Task.FromResult(WhisperPipeline.ModelFiles),
        LoadAsync = async (repo, cancel) =>
        {
            WhisperPipeline pipeline = await WhisperPipeline.LoadAsync(repo, ct: cancel).ConfigureAwait(false);
            return WhisperRunner(pipeline);
        },
    };

    /// <summary>distil-whisper — the same pipeline, but its model ids ("large-v3") do not contain "distil", so it needs its own resolver.</summary>
    internal static SttModelDescriptor DistilWhisper { get; } = new SttModelDescriptor
    {
        ResolveRepo = ResolveDistilWhisperRepo,
        ResolveFiles = (_, _) => Task.FromResult(WhisperPipeline.ModelFiles),
        LoadAsync = async (repo, cancel) =>
        {
            WhisperPipeline pipeline = await WhisperPipeline.LoadAsync(repo, ct: cancel).ConfigureAwait(false);
            return WhisperRunner(pipeline);
        },
    };

    /// <summary>Useful Sensors Moonshine (tiny/base). No language or task tokens.</summary>
    internal static SttModelDescriptor Moonshine { get; } = new SttModelDescriptor
    {
        TranscriptionOnlyName = "Moonshine",
        ResolveRepo = ResolveMoonshineRepo,
        ResolveFiles = (_, _) => Task.FromResult(MoonshinePipeline.ModelFiles),
        LoadAsync = async (repo, cancel) =>
        {
            MoonshinePipeline pipeline = await MoonshinePipeline.LoadAsync(repo, ct: cancel).ConfigureAwait(false);
            return new SttRunner((backend, audio, _) => pipeline.TranscribeAudio(backend, audio, 16_000), pipeline)
            {
                MaxInputSeconds = pipeline.MaxInputSeconds,
            };
        },
    };

    /// <summary>Useful Sensors 2nd-gen streaming Moonshine (tiny/small/medium) — a distinct architecture from the original (sliding-window encoder, untied LM head), driven full-utterance through the same greedy decode as <see cref="Moonshine"/>. No language or task tokens.</summary>
    internal static SttModelDescriptor MoonshineStreaming { get; } = new SttModelDescriptor
    {
        TranscriptionOnlyName = "Moonshine Streaming",
        ResolveRepo = ResolveMoonshineStreamingRepo,
        ResolveFiles = (_, _) => Task.FromResult(MoonshineStreamingPipeline.ModelFiles),
        LoadAsync = async (repo, cancel) =>
        {
            MoonshineStreamingPipeline pipeline = await MoonshineStreamingPipeline.LoadAsync(repo, ct: cancel).ConfigureAwait(false);
            return new SttRunner((backend, audio, _) => pipeline.TranscribeAudio(backend, audio, 16_000), pipeline)
            {
                MaxInputSeconds = pipeline.MaxInputSeconds,
            };
        },
    };

    /// <summary>Kyutai delayed-streams STT — Helium LM + Mimi codec → text token ids, decoded by the SentencePiece tokenizer. Input audio is 24 kHz; the architecture has no language/task tokens.</summary>
    internal static SttModelDescriptor Kyutai { get; } = new SttModelDescriptor
    {
        TranscriptionOnlyName = "Kyutai STT",
        InputSampleRate = 24_000,
        // The engine loader expects the HF Transformers ("-trfs") key layout.
        ResolveRepo = variant =>
        {
            string id = (variant ?? string.Empty).Trim();
            if (id.Contains('/', StringComparison.Ordinal))
            {
                return id;
            }
            return id.Contains("1b", StringComparison.OrdinalIgnoreCase) ? "kyutai/stt-1b-en_fr-trfs" : "kyutai/stt-2.6b-en-trfs";
        },
        ResolveFiles = async (variant, cancel) =>
        {
            string id = (variant ?? string.Empty).Trim();
            bool small = id.Contains("1b", StringComparison.OrdinalIgnoreCase);
            // Honor the same full-repo-id passthrough ResolveRepo allows, or the layout would be probed on one
            // repo while the weights came from another.
            string repo = id.Contains('/', StringComparison.Ordinal) ? id
                : small ? "kyutai/stt-1b-en_fr-trfs" : "kyutai/stt-2.6b-en-trfs";
            (string spmRepo, string spmFile) = small ? ("kyutai/stt-1b-en_fr", "tokenizer_en_fr_audio_8000.model")
                : ("kyutai/stt-2.6b-en", "tokenizer_en_audio_4000.model");
            // Tokenizer first, weights after, so the checkpoint is never the first thing on disk.
            List<AudioModelFile> files = [new AudioModelFile(spmFile, Repo: spmRepo)];
            files.AddRange(await AudioCheckpoints.ResolveCheckpointFilesAsync(repo, "stt", cancel).ConfigureAwait(false));
            return files;
        },
        LoadAsync = async (repo, cancel) =>
        {
            (IReadOnlyDictionary<string, Tensor> dict, IDisposable[] loaders) = await AudioCheckpoints.LoadAsync(repo, "stt", cancel).ConfigureAwait(false);
            bool small = repo.Contains("1b", StringComparison.OrdinalIgnoreCase);
            // The SentencePiece text model is not shipped in the -trfs repos — fetch it from the original repo.
            (string spmRepo, string spmFile) = small ? ("kyutai/stt-1b-en_fr", "tokenizer_en_fr_audio_8000.model")
                : ("kyutai/stt-2.6b-en", "tokenizer_en_audio_4000.model");
            string spm = await AudioModelCache.GetAsync(spmRepo, spmFile, category: "stt", ct: cancel).ConfigureAwait(false);
            KyutaiSttConfig config = small ? KyutaiSttConfig.Stt1B : KyutaiSttConfig.Stt2_6B;
            // The -trfs checkpoint namespaces the Mimi codec under "codec_model."; strip it so the engine keys match.
            Dictionary<string, Tensor> mimi = new Dictionary<string, Tensor>(StringComparer.Ordinal);
            foreach (KeyValuePair<string, Tensor> entry in dict)
            {
                if (entry.Key.StartsWith("codec_model.", StringComparison.Ordinal))
                {
                    mimi[entry.Key["codec_model.".Length..]] = entry.Value;
                }
            }
            KyutaiSttPipeline pipeline = new KyutaiSttPipeline(config);
            pipeline.LoadWeights(dict, mimi);
            KyutaiSttTokenizer tokenizer = new KyutaiSttTokenizer(spm);
            IDisposable?[] keep = [pipeline, tokenizer, .. loaders];
            return new SttRunner((backend, audio, _) => tokenizer.Decode(pipeline.Transcribe(backend, audio)), keep)
            {
                MaxInputSeconds = config.MaxInputSeconds,
            };
        },
    };

    /// <summary>Whisper Streaming — the same Whisper weights driven through the LocalAgreement-2 hypothesis buffer. For a request/response call the whole clip is pushed and flushed, so the result equals batch Whisper with the streaming stabilizer; the value is the live partial/confirmed API for future real-time callers.</summary>
    internal static SttModelDescriptor WhisperStreaming { get; } = new SttModelDescriptor
    {
        ResolveRepo = ResolveWhisperRepo,
        ResolveFiles = (_, _) => Task.FromResult(WhisperPipeline.ModelFiles),
        LoadAsync = async (repo, cancel) =>
        {
            WhisperPipeline pipeline = await WhisperPipeline.LoadAsync(repo, ct: cancel).ConfigureAwait(false);
            return new SttRunner((backend, audio, request) =>
            {
                using WhisperStreamingPipeline stream = new WhisperStreamingPipeline(pipeline, backend, ToWhisperOptions(request, pipeline.IsMultilingual));
                stream.PushAudio(audio, 16_000);
                return stream.Finish();
            }, pipeline)
            {
                MaxInputSeconds = WhisperPipeline.WindowSeconds,
                // The stabilizer carries no timing of its own, so timestamps come from the underlying batch decode —
                // which the streaming pipeline's own docs describe as the same result for a whole-clip call.
                Timed = (backend, audio, request) => TimedWhisper(pipeline, backend, audio, request),
            };
        },
    };

    /// <summary>The batch Whisper runner over <paramref name="pipeline"/>, which it owns: plain and timed decodes of one 30 s window.
    /// Whisper and distil-whisper load through it, whether from a repo or a local folder.</summary>
    internal static ISttRunner WhisperRunner(WhisperPipeline pipeline) => new SttRunner((backend, audio, request) =>
        pipeline.TranscribeAudio(backend, audio, 16_000, ToWhisperOptions(request, pipeline.IsMultilingual)), pipeline)
    {
        MaxInputSeconds = WhisperPipeline.WindowSeconds,
        LongFormChunkSeconds = WhisperLongFormChunkSeconds(pipeline.ModelName),
        Timed = (backend, audio, request) => TimedWhisper(pipeline, backend, audio, request),
        WeightSource = pipeline.EnumerateWeights,
    };

    /// <summary>Distil-Small.en recommends 15 s chunks for long audio while retaining a 30 s single-decode context.</summary>
    internal static double? WhisperLongFormChunkSeconds(string modelName)
        => modelName.Equals("distil-whisper/distil-small.en", StringComparison.OrdinalIgnoreCase) ? 15 : null;

    /// <summary>Whether <paramref name="id"/> is the Whisper or distil-whisper family, the one a Duo conversation can hear through its own Whisper loader
    /// (Cohere Transcribe also times words but loads another way).</summary>
    internal static bool IsWhisperFamily(string id) =>
        Registry.TryGetValue(id ?? string.Empty, out SttModelDescriptor? descriptor) && (descriptor == Whisper || descriptor == DistilWhisper);

    /// <summary>The Whisper family's timed decode: one span per word, aligned through cross-attention, when the
    /// request asks for word timestamps (aligning its known text when it has one); otherwise the model's native
    /// phrase spans.</summary>
    private static IReadOnlyList<SttSegment> TimedWhisper(WhisperPipeline pipeline, IBackend backend, float[] audio, AudioRequest request)
    {
        WhisperOptions options = ToWhisperOptions(request, pipeline.IsMultilingual);
        if (request.WordTimestamps)
        {
            return ToSegments(pipeline.AlignWords(backend, audio, 16_000, request.AlignText, options));
        }
        return ToSegments(pipeline.SegmentAudio(backend, audio, 16_000, options));
    }

    /// <summary>Projects Whisper's aligned words onto the engine-side segment type.</summary>
    private static IReadOnlyList<SttSegment> ToSegments(IReadOnlyList<WhisperWord> words)
    {
        List<SttSegment> result = new List<SttSegment>(words.Count);
        foreach (WhisperWord word in words)
        {
            result.Add(new SttSegment { Text = word.Text, Start = word.Start, End = word.End, IsWord = true });
        }
        return result;
    }

    /// <summary>Projects Whisper's native timestamp spans onto the engine-side segment type.</summary>
    private static IReadOnlyList<SttSegment> ToSegments(IReadOnlyList<WhisperSegment> segments)
    {
        List<SttSegment> result = new List<SttSegment>(segments.Count);
        foreach (WhisperSegment segment in segments)
        {
            result.Add(new SttSegment { Text = segment.Text, Start = segment.Start, End = segment.End });
        }
        return result;
    }

    /// <summary>Maps the typed request to the engine's Whisper decode options. An English-only checkpoint has no language or task slot in its prompt, so both are dropped for it; an empty language means "no language token" on a multilingual one.</summary>
    private static WhisperOptions ToWhisperOptions(AudioRequest request, bool multilingual) => new WhisperOptions
    {
        Language = multilingual && !string.IsNullOrEmpty(request.Language) ? request.Language : null,
        Translate = multilingual && request.Translate,
        PendingDecodeBytes = request.PendingDecodeBytes,
    };

    /// <summary>Whisper / distil-whisper variant → HF repo. Full repo ids pass through; otherwise a size token is matched (with the <c>.en</c> suffix selecting the English-only release: <c>tiny.en</c>, <c>base.en</c>, <c>small.en</c>, <c>medium.en</c>), else a sensible family default.</summary>
    private static string ResolveWhisperRepo(string variant)
    {
        string id = (variant ?? string.Empty).Trim();
        if (id.Contains('/', StringComparison.Ordinal))
        {
            return id;
        }
        string lower = id.ToLowerInvariant();
        if (lower.Contains("distil", StringComparison.Ordinal))
        {
            return ResolveDistilWhisperRepo(id);
        }
        // "turbo" is large-v3-turbo and has no "large" substring — match it first.
        if (lower.Contains("turbo", StringComparison.Ordinal))
        {
            return "openai/whisper-large-v3-turbo";
        }
        if (lower.Contains("large", StringComparison.Ordinal))
        {
            return lower.Contains("v2", StringComparison.Ordinal) ? "openai/whisper-large-v2" : "openai/whisper-large-v3";
        }
        // Only the four smaller sizes have an English-only release.
        string english = lower.EndsWith(".en", StringComparison.Ordinal) ? ".en" : string.Empty;
        if (lower.Contains("medium", StringComparison.Ordinal))
        {
            return "openai/whisper-medium" + english;
        }
        if (lower.Contains("small", StringComparison.Ordinal))
        {
            return "openai/whisper-small" + english;
        }
        if (lower.Contains("tiny", StringComparison.Ordinal))
        {
            return "openai/whisper-tiny" + english;
        }
        return "openai/whisper-base" + english;
    }

    /// <summary>distil-whisper variant → HF repo; unlike <see cref="ResolveWhisperRepo"/> this always resolves into the distil-whisper family because its ids are bare ("large-v3", "large-v3.5").</summary>
    private static string ResolveDistilWhisperRepo(string variant)
    {
        string id = (variant ?? string.Empty).Trim();
        if (id.Contains('/', StringComparison.Ordinal))
        {
            return id;
        }
        string lower = id.ToLowerInvariant();
        if (lower.Contains("v3.5", StringComparison.Ordinal))
        {
            return "distil-whisper/distil-large-v3.5";   // before v3 (v3.5 contains "v3")
        }
        if (lower.Contains("v2", StringComparison.Ordinal))
        {
            return "distil-whisper/distil-large-v2";
        }
        if (lower.Contains("medium", StringComparison.Ordinal))
        {
            return "distil-whisper/distil-medium.en";
        }
        if (lower.Contains("small", StringComparison.Ordinal))
        {
            return "distil-whisper/distil-small.en";
        }
        if (lower.Contains("v3", StringComparison.Ordinal))
        {
            return "distil-whisper/distil-large-v3";
        }
        return "distil-whisper/distil-large-v3.5";
    }

    /// <summary>Moonshine variant → HF repo (only tiny/base exist upstream).</summary>
    private static string ResolveMoonshineRepo(string variant)
    {
        string id = (variant ?? string.Empty).Trim();
        if (id.Contains('/', StringComparison.Ordinal))
        {
            return id;
        }
        return id.Contains("tiny", StringComparison.OrdinalIgnoreCase) ? "UsefulSensors/moonshine-tiny"
            : "UsefulSensors/moonshine-base";
    }

    /// <summary>Streaming-Moonshine variant → HF repo (tiny/small/medium exist upstream; defaults to tiny).</summary>
    private static string ResolveMoonshineStreamingRepo(string variant)
    {
        string id = (variant ?? string.Empty).Trim();
        if (id.Contains('/', StringComparison.Ordinal))
        {
            return id;
        }
        if (id.Contains("medium", StringComparison.OrdinalIgnoreCase))
        {
            return "UsefulSensors/moonshine-streaming-medium";
        }
        if (id.Contains("small", StringComparison.OrdinalIgnoreCase))
        {
            return "UsefulSensors/moonshine-streaming-small";
        }
        return "UsefulSensors/moonshine-streaming-tiny";
    }
}
