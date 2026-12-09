using HartsyInference.Audio.Preprocessing;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.Checkpoints;

namespace HartsyInference.Audio.Models.Qwen3Asr;

/// <summary>Qwen3-ASR speech recognition with Qwen3-ForcedAligner word times: upstream <c>Qwen3ASRModel.transcribe</c> for one
/// recording, the call Duo's <c>duo/preprocessing/speech.py</c> makes (no forced language, timestamps on).</summary>
/// <remarks>
/// <code>
///   audio (16 kHz mono)  -> range-normalised, split at quiet points into chunks of at most MaxChunkSeconds
///   per chunk:  Whisper log-mel (128 bins, own length) -> recogniser tower -> chat prompt -> greedy text
///               "language X&lt;asr_text&gt;words" -> repetition repair -> (language, text)
///               words -> aligner tower + word prompt -> timestamp class per &lt;timestamp&gt; x segment ms -> repair -> spans
///   result:     chunk texts joined, word spans shifted by each chunk's offset
/// </code>
/// The caller holds the device (and any lock around it) for the duration of <see cref="Transcribe"/>.
/// </remarks>
public sealed class Qwen3AsrRecognizer : IDisposable
{
    /// <summary>Upstream <c>MAX_FORCE_ALIGN_INPUT_SECONDS</c>: the chunk limit when word times are wanted.</summary>
    public const double MaxAlignedChunkSeconds = 180;

    /// <summary>Upstream <c>MAX_ASR_INPUT_SECONDS</c>: the chunk limit for text only.</summary>
    public const double MaxTextChunkSeconds = 1200;

    /// <summary>Sample rate the models take.</summary>
    public const int SampleRate = 16_000;

    private readonly Qwen3AsrThinker _recognizer;
    private readonly Qwen3AsrThinker? _aligner;
    private readonly IQwen3AsrPrompts _prompts;
    private readonly IDisposable? _tokenizer;
    private readonly MelSpectrogramExtractor _mel;
    private readonly IDisposable? _owned;
    private int _disposed;

    /// <summary>Wraps loaded models and the tokenizer, which this recognizer then owns, as it owns <paramref name="owned"/> (the
    /// sources of their weights, released after the models).</summary>
    public Qwen3AsrRecognizer(Qwen3AsrThinker recognizer, Qwen3AsrThinker? aligner, Qwen3AsrTokenizer tokenizer, IDisposable? owned = null)
        : this(recognizer, aligner, (IQwen3AsrPrompts)tokenizer, owned)
    {
    }

    /// <summary>Wraps loaded models with any prompt builder (tests use small token ids for tiny models).</summary>
    internal Qwen3AsrRecognizer(Qwen3AsrThinker recognizer, Qwen3AsrThinker? aligner, IQwen3AsrPrompts prompts, IDisposable? owned)
    {
        ArgumentNullException.ThrowIfNull(recognizer);
        ArgumentNullException.ThrowIfNull(prompts);
        if (recognizer.Config.IsForcedAligner) throw new ArgumentException("The recogniser checkpoint is a forced aligner.", nameof(recognizer));
        if (aligner is { Config.IsForcedAligner: false })
            throw new ArgumentException("The aligner checkpoint is not a forced aligner.", nameof(aligner));
        if (aligner is not null && aligner.Config.Audio.NumMelBins != recognizer.Config.Audio.NumMelBins)
            throw new ArgumentException("The recogniser and the aligner take different mel bins.", nameof(aligner));
        _recognizer = recognizer;
        _aligner = aligner;
        _prompts = prompts;
        _tokenizer = prompts as IDisposable;
        _owned = owned;
        _mel = new MelSpectrogramExtractor(MelSpectrogramExtractor.WhisperConfig(recognizer.Config.Audio.NumMelBins));
    }

    /// <summary>True when word times are available.</summary>
    public bool HasAligner => _aligner is not null;

    /// <summary>Loads the recogniser from <paramref name="recognizerDirectory"/> and, when given, the aligner from
    /// <paramref name="alignerDirectory"/> (each a Hugging Face folder: <c>config.json</c>, tokenizer files, safetensors). Both audio
    /// towers hold their matrices in <paramref name="towerMatrixDType"/> (F32, BF16 or F16; null: F32). A model marked in
    /// <paramref name="widenRecognizer"/> or <paramref name="widenAligner"/> is held wholly in F32 instead, for a CPU backend, which would
    /// otherwise widen each 16-bit weight at every Linear.</summary>
    public static Qwen3AsrRecognizer Open(string recognizerDirectory, string? alignerDirectory, DType? towerMatrixDType = null,
        bool widenRecognizer = false, bool widenAligner = false)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(recognizerDirectory);
        DType tower = towerMatrixDType ?? DType.F32;
        if (!Qwen3AsrAudioEncoder.IsMatrixDType(tower))
        {
            throw new ArgumentException($"The audio towers hold their matrices in F32, BF16 or F16, not {tower}.", nameof(towerMatrixDType));
        }
        List<IDisposable> sources = [];
        List<IDisposable> models = [];
        try
        {
            Qwen3AsrThinker recognizer = OpenThinker(recognizerDirectory, tower, widenRecognizer, sources, models);
            Qwen3AsrThinker? aligner = alignerDirectory is null ? null : OpenThinker(alignerDirectory, tower, widenAligner, sources, models);
            Qwen3AsrTokenizer tokenizer = alignerDirectory is null
                ? Qwen3AsrTokenizer.FromDirectories(recognizerDirectory)
                : Qwen3AsrTokenizer.FromDirectories(recognizerDirectory, alignerDirectory);
            models.Add(tokenizer);
            return new Qwen3AsrRecognizer(recognizer, aligner, tokenizer, new DisposeAll(sources));
        }
        catch
        {
            new DisposeAll(models).Dispose();
            new DisposeAll(sources).Dispose();
            throw;
        }
    }

    /// <summary>Every weight either model reads, for preloading around a call (<see cref="Qwen3AsrThinker.EnumerateWeights"/>).</summary>
    public IEnumerable<Tensor> EnumerateWeights(bool includeRedundantSplits = false) =>
        RecognizerWeights(includeRedundantSplits).Concat(AlignerWeights(includeRedundantSplits));

    /// <summary>The recogniser's weights, for placing it on its own device.</summary>
    public IEnumerable<Tensor> RecognizerWeights(bool includeRedundantSplits = false) => _recognizer.EnumerateWeights(includeRedundantSplits);

    /// <summary>The aligner's weights (none without it), for placing it on its own device.</summary>
    public IEnumerable<Tensor> AlignerWeights(bool includeRedundantSplits = false) =>
        _aligner?.EnumerateWeights(includeRedundantSplits) ?? [];

    /// <summary>Transcribes <paramref name="pcm16k"/> (mono, <see cref="SampleRate"/>); word times need the aligner and are
    /// skipped when <paramref name="options"/> turns them off. A chunk detected as a language the aligner cannot split into
    /// words (Japanese, Korean) keeps its text and gets no word times (<see cref="Qwen3AsrTranscription.AlignmentSkipped"/>).</summary>
    /// <exception cref="NotSupportedException">Word times are asked for a forced Japanese or Korean.</exception>
    public Qwen3AsrTranscription Transcribe(IBackend backend, ReadOnlySpan<float> pcm16k, Qwen3AsrOptions? options = null,
        CancellationToken cancel = default) => Transcribe(backend, backend, pcm16k, options, cancel);

    /// <summary><see cref="Transcribe(IBackend, ReadOnlySpan{float}, Qwen3AsrOptions?, CancellationToken)"/> with the recogniser on
    /// <paramref name="backend"/> and the aligner on <paramref name="alignerBackend"/>; the caller holds both devices.</summary>
    public Qwen3AsrTranscription Transcribe(IBackend backend, IBackend alignerBackend, ReadOnlySpan<float> pcm16k, Qwen3AsrOptions? options = null,
        CancellationToken cancel = default) => Transcribe(backend, alignerBackend, null, pcm16k, options, cancel);

    /// <summary>The two-backend transcription with each stage's device taken by <paramref name="hold"/> (the backend of the stage in, its slot
    /// out) only around that stage, so a recogniser's card is not held while the aligner runs elsewhere; null: the caller holds both.</summary>
    public Qwen3AsrTranscription Transcribe(IBackend backend, IBackend alignerBackend, Func<IBackend, IDisposable>? hold, ReadOnlySpan<float> pcm16k,
        Qwen3AsrOptions? options = null, CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(alignerBackend);
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        Qwen3AsrOptions opts = options ?? new Qwen3AsrOptions();
        bool timed = opts.WordTimes;
        if (timed && _aligner is null) throw new InvalidOperationException("Word times need the forced aligner, which was not loaded.");
        if (pcm16k.IsEmpty) throw new ArgumentException("The recording contains no audio samples.", nameof(pcm16k));
        string? forced = string.IsNullOrWhiteSpace(opts.Language) ? null : Qwen3AsrText.NormalizeLanguageName(opts.Language);
        if (timed && forced is not null && !Qwen3AsrText.CanSplitWords(forced))
            throw new NotSupportedException($"Word times for {forced} need upstream's word tokeniser, which is not ported.");

        float[] audio = Qwen3AsrText.NormalizeRange(pcm16k);
        double maxChunk = opts.MaxChunkSeconds ?? (timed ? MaxAlignedChunkSeconds : MaxTextChunkSeconds);
        IReadOnlyList<(float[] Samples, double OffsetSeconds)> chunks = Qwen3AsrText.SplitAudio(audio, SampleRate, maxChunk);
        List<string> languages = [];
        List<string> texts = [];
        List<Qwen3AsrWord> words = [];
        int generated = 0;
        bool truncated = false;
        bool skipped = false;
        foreach ((float[] samples, double offset) in chunks)
        {
            cancel.ThrowIfCancellationRequested();
            using Tensor mel = Mel(samples, out int frames);
            (string language, string text, int count, bool hitLimit) recognized;
            using (hold?.Invoke(backend))
            {
                recognized = Recognize(backend, mel, frames, forced, opts, cancel);
            }
            (string language, string text, int count, bool hitLimit) = recognized;
            generated += count;
            truncated |= hitLimit;
            languages.Add(language);
            texts.Add(text);
            if (timed && text.Trim().Length > 0 && !Qwen3AsrText.CanSplitWords(language))
            {
                skipped = true;
            }
            else if (timed && text.Trim().Length > 0)
            {
                List<Qwen3AsrWord> aligned;
                using (hold?.Invoke(alignerBackend))
                {
                    aligned = Align(alignerBackend, mel, frames, text, language, opts, cancel);
                }
                foreach (Qwen3AsrWord word in aligned)
                {
                    words.Add(word with
                    {
                        StartSeconds = Math.Round(word.StartSeconds + offset, 3, MidpointRounding.ToEven),
                        EndSeconds = Math.Round(word.EndSeconds + offset, 3, MidpointRounding.ToEven),
                    });
                }
            }
        }
        return new Qwen3AsrTranscription
        {
            Language = MergeLanguages(languages),
            Text = string.Concat(texts),
            Words = words,
            GeneratedTokens = generated,
            HitTokenLimit = truncated,
            AlignmentSkipped = skipped,
        };
    }

    /// <summary>Upstream <c>merge_languages</c>: the chunk languages in order, empty ones and consecutive repeats dropped.</summary>
    public static string MergeLanguages(IEnumerable<string> languages)
    {
        List<string> merged = [];
        foreach (string raw in languages)
        {
            string language = (raw ?? string.Empty).Trim();
            if (language.Length == 0 || (merged.Count > 0 && merged[^1] == language)) continue;
            merged.Add(language);
        }
        return string.Join(',', merged);
    }

    /// <summary>The log-mel of <paramref name="samples"/> at its own length, as the processor's <c>padding=True</c> gives one clip.</summary>
    private Tensor Mel(float[] samples, out int frames) => LogMel(_mel, _recognizer.Config.Audio.NumMelBins, samples, out frames);

    /// <summary>The Whisper log-mel <c>[bins, floor(samples / hop)]</c> of <paramref name="samples"/> at its own length.</summary>
    internal static unsafe Tensor LogMel(MelSpectrogramExtractor extractor, int bins, ReadOnlySpan<float> samples, out int frames)
    {
        frames = extractor.OutputFrames(samples.Length);
        if (frames < 1) throw new ArgumentException($"{samples.Length} samples are too short for one mel frame.");
        Tensor mel = new(new TensorShape(bins, frames), DType.F32);
        try
        {
            extractor.ComputeZeroPadded(samples, samples.Length, new Span<float>(mel.DataPointer, bins * frames));
            return mel;
        }
        catch
        {
            mel.Dispose();
            throw;
        }
    }

    private (string Language, string Text, int Tokens, bool HitLimit) Recognize(IBackend backend, Tensor mel, int frames, string? forced,
        Qwen3AsrOptions opts, CancellationToken cancel)
    {
        int audioTokens = _recognizer.Config.Audio.AudioTokens(frames);
        if (audioTokens < 1) throw new ArgumentException($"{frames} mel frames yield no audio token.");
        int[] prompt = _prompts.RecognizerPrompt(audioTokens, opts.Context, forced);
        using Tensor rows = _recognizer.EncodeAudio(backend, mel, frames, opts.AttentionSpan);
        int[] ids = _recognizer.Greedy(backend, prompt, rows, _prompts.StopIds, opts.MaxNewTokens, out bool hitLimit, cancel);
        (string language, string text) = Qwen3AsrText.ParseOutput(_prompts.Decode(ids), forced);
        return (language, text, ids.Length, hitLimit);
    }

    private List<Qwen3AsrWord> Align(IBackend backend, Tensor mel, int frames, string text, string language, Qwen3AsrOptions opts,
        CancellationToken cancel)
    {
        Qwen3AsrThinker aligner = _aligner!;
        IReadOnlyList<string> units = Qwen3AsrText.SplitWords(text, language);
        if (units.Count == 0) return [];
        int audioTokens = aligner.Config.Audio.AudioTokens(frames);
        int[] ids = _prompts.AlignerPrompt(audioTokens, units);
        using Tensor rows = aligner.EncodeAudio(backend, mel, frames, opts.AttentionSpan);
        float[] logits = aligner.Logits(backend, ids, rows, cancel);
        int classes = aligner.Config.Text.VocabSize;
        List<double> stamps = new(units.Count * 2);
        for (int t = 0; t < ids.Length; t++)
        {
            if (ids[t] == aligner.Config.TimestampTokenId)
                stamps.Add(Qwen3AsrThinker.ArgMax(logits.AsSpan(t * classes, classes)) * aligner.Config.TimestampSegmentMs);
        }
        if (stamps.Count != units.Count * 2)
            throw new InvalidOperationException($"The aligner prompt holds {stamps.Count} timestamp slots for {units.Count} words.");
        int[] ms = Qwen3AsrText.FixTimestamps([.. stamps]);
        List<Qwen3AsrWord> words = new(units.Count);
        for (int i = 0; i < units.Count; i++)
        {
            words.Add(new Qwen3AsrWord(units[i], Math.Round(ms[2 * i] / 1000.0, 3, MidpointRounding.ToEven),
                Math.Round(ms[2 * i + 1] / 1000.0, 3, MidpointRounding.ToEven)));
        }
        return words;
    }

    private static Qwen3AsrThinker OpenThinker(string directory, DType towerMatrixDType, bool widen, List<IDisposable> sources,
        List<IDisposable> models)
    {
        Qwen3AsrConfig config = Qwen3AsrConfig.FromJson(File.ReadAllText(Path.Combine(directory, "config.json")));
        string[] shards = Directory.GetFiles(directory, "*.safetensors");
        if (shards.Length == 0) throw new FileNotFoundException($"No safetensors in {directory}.");
        Array.Sort(shards, StringComparer.Ordinal);
        CheckpointSource source = CheckpointSource.OpenShards(shards);
        sources.Add(source);
        IReadOnlyDictionary<string, Tensor> weights = source.Weights;
        if (widen)
        {
            // Released after the model, like the source: the decoder keeps the tensors it is given.
            List<IDisposable> widened = [];
            sources.Add(new DisposeAll(widened));
            weights = Widen(weights, widened);
        }
        Qwen3AsrThinker thinker = new(config);
        models.Add(thinker);
        thinker.LoadWeights(weights, towerMatrixDType: widen ? DType.F32 : towerMatrixDType);
        return thinker;
    }

    /// <summary><paramref name="weights"/> with every 16-bit float tensor as an F32 copy, each added to <paramref name="owned"/>.</summary>
    private static Dictionary<string, Tensor> Widen(IReadOnlyDictionary<string, Tensor> weights, List<IDisposable> owned)
    {
        Dictionary<string, Tensor> wide = new(StringComparer.Ordinal);
        foreach ((string key, Tensor t) in weights)
        {
            if (t.DType == DType.BF16 || t.DType == DType.F16)
            {
                Tensor cast = t.CastTo(DType.F32);
                owned.Add(cast);
                wide[key] = cast;
            }
            else
            {
                wide[key] = t;
            }
        }
        return wide;
    }

    /// <summary>Releases both models and the tokenizer, then the weight sources.</summary>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        _recognizer.Dispose();
        _aligner?.Dispose();
        _tokenizer?.Dispose();
        _owned?.Dispose();
    }

    /// <summary>Disposes its members in reverse order of creation.</summary>
    private sealed class DisposeAll(List<IDisposable> items) : IDisposable
    {
        public void Dispose()
        {
            for (int i = items.Count - 1; i >= 0; i--) items[i].Dispose();
            items.Clear();
        }
    }
}
