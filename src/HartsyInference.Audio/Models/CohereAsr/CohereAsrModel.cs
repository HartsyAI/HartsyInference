using HartsyInference.Audio.Dsp.Windowing;
using HartsyInference.Audio.Text;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.Audio.Models.CohereAsr;

/// <summary>Cohere Transcribe 2 end to end: features, encoder, greedy decoder, tokenizer. One instance serves one model folder (the 2B model or the
/// nano) and is not safe for concurrent calls.
///
/// <para>Audio past one window is split the way the upstream extractor splits it (<see cref="EnergyChunkPlanner"/>: chunks up to 35 s, each cut at
/// the quietest stretch of its last 5 s) and the chunk texts are joined; <see cref="LongAudioThresholdSeconds"/> is where that starts.</para></summary>
public sealed class CohereAsrModel : IDisposable
{
    private const int EnergyWindowSamples = 1600;

    private readonly SafeTensorsLoader _loader;
    private readonly CohereAsrFeatureExtractor _features;
    private readonly CohereAsrEncoder _encoder;
    private readonly CohereAsrDecoder _decoder;
    private readonly CohereAsrAlignmentHead? _alignmentHead;
    private readonly string _folder;
    private CohereAsrAlignmentTokenizer? _alignmentTokenizer;
    private int _weightsWarned;
    private int _disposed;

    private CohereAsrModel(CohereAsrConfig config, SafeTensorsLoader loader, CohereAsrEncoder encoder, CohereAsrDecoder decoder,
        CohereAsrTokenizer tokenizer, CohereAsrAlignmentHead? alignmentHead, string folder)
    {
        _alignmentHead = alignmentHead;
        _folder = folder;
        Config = config;
        Tokenizer = tokenizer;
        _loader = loader;
        _features = new CohereAsrFeatureExtractor(config);
        _encoder = encoder;
        _decoder = decoder;
    }

    /// <summary>The checkpoint's geometry.</summary>
    public CohereAsrConfig Config { get; }

    /// <summary>The prompt builder and decoder of generated ids.</summary>
    public CohereAsrTokenizer Tokenizer { get; }

    /// <summary>Clips at most this long are decoded in one pass: the clip limit less the boundary stretch.</summary>
    public double LongAudioThresholdSeconds => Math.Max(0.0, Config.MaxAudioClipSeconds - Config.OverlapChunkSeconds);

    /// <summary>The longest clip, in seconds, that is one chunk and so can have a known text aligned to it: the clip limit the planner cuts at.</summary>
    public double KnownTextSeconds => Config.MaxAudioClipSeconds;

    /// <summary>The chunks the reference's processor cuts <paramref name="audio"/> into: one for a clip up to <see cref="CohereAsrConfig.MaxAudioClipSeconds"/>,
    /// else cut at the quietest point of the last <see cref="CohereAsrConfig.OverlapChunkSeconds"/> of each window.</summary>
    internal static IReadOnlyList<(int Start, int End)> PlanChunks(CohereAsrConfig config, ReadOnlySpan<float> audio) =>
        EnergyChunkPlanner.Plan(audio, (int)Math.Round(config.MaxAudioClipSeconds * CohereAsrConfig.SampleRate),
            (int)Math.Round(config.OverlapChunkSeconds * CohereAsrConfig.SampleRate), EnergyWindowSamples);

    /// <summary>The encoder, for tests and for the alignment heads that read its intermediate layers.</summary>
    internal CohereAsrEncoder Encoder => _encoder;

    /// <summary>The decoder, for tests.</summary>
    internal CohereAsrDecoder Decoder => _decoder;

    /// <summary>The word timestamp and word boundary heads, for tests; null for a checkpoint without them.</summary>
    internal CohereAsrAlignmentHead? AlignmentHead => _alignmentHead;

    /// <summary>The front end, for tests.</summary>
    internal CohereAsrFeatureExtractor Features => _features;

    /// <summary>Loads a model folder holding <c>config.json</c>, <c>model.safetensors</c> and <c>tokenizer.json</c> (and <c>processor_config.json</c> when
    /// the front end's constants should come from the repo).</summary>
    public static CohereAsrModel Load(string folder)
    {
        CohereAsrConfig config = CohereAsrConfig.FromFolder(folder);
        string weightsPath = Path.Combine(folder, "model.safetensors");
        string tokenizerPath = Path.Combine(folder, "tokenizer.json");
        foreach (string required in new[] { weightsPath, tokenizerPath })
        {
            if (!File.Exists(required))
            {
                throw new FileNotFoundException($"Cohere Transcribe needs '{Path.GetFileName(required)}' in '{folder}'.", required);
            }
        }

        SafeTensorsLoader loader = new();
        CohereAsrEncoder? encoder = null;
        CohereAsrDecoder? decoder = null;
        try
        {
            loader.Load(weightsPath);
            Dictionary<string, Tensor> weights = loader.GetAllTensors();
            encoder = new CohereAsrEncoder(config, weights);
            decoder = new CohereAsrDecoder(config, weights);
            CohereAsrTokenizer tokenizer = CohereAsrTokenizer.FromFile(tokenizerPath, config.DecoderStartTokenId);
            // The alignment heads are in the released checkpoints; a checkpoint without them (a trimmed test one) still transcribes.
            CohereAsrAlignmentHead? head = weights.ContainsKey($"aux_ctc.heads.{config.WordTimestampLayer}.net.1.weight")
                ? new CohereAsrAlignmentHead(config, weights) : null;
            return new CohereAsrModel(config, loader, encoder, decoder, tokenizer, head, folder);
        }
        catch
        {
            decoder?.Dispose();
            encoder?.Dispose();
            loader.Dispose();
            throw;
        }
    }

    /// <summary>Whether a transcription runs its GEMMs in exact float32 (no TF32), as the reference does. Public so a test can measure the other setting.</summary>
    public bool ExactGemms { get; set; } = true;

    /// <summary>Transcribes mono 16 kHz audio of any length.</summary>
    /// <param name="language">A language code, or null to let the model detect it.</param>
    /// <param name="verbatim">The verbatim style (as spoken, no normalization) rather than the clean one.</param>
    public string Transcribe(IBackend backend, ReadOnlySpan<float> audio, string? language = null, bool verbatim = true, CancellationToken cancel = default)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        ArgumentNullException.ThrowIfNull(backend);
        // The reference runs in float32 with the checkpoint's BF16 weights widened: without the exact scope CUDA multiplies in TF32/BF16 and a Japanese
        // clip's encoder drifts to a few percent, enough to drop a token (measured on the 3060, see the PR text).
        using ExactGemmScope exact = new(backend, ExactGemms);
        PreloadWeights(backend);
        int[] prompt = Tokenizer.Prompt(language, verbatim);
        if (audio.Length / (double)CohereAsrConfig.SampleRate <= LongAudioThresholdSeconds)
        {
            return TranscribeChunk(backend, audio, prompt, cancel);
        }

        IReadOnlyList<(int Start, int End)> chunks = PlanChunks(Config, audio);
        List<string> texts = new(chunks.Count);
        foreach ((int start, int end) in chunks)
        {
            ReadOnlySpan<float> chunk = audio[start..end];
            if (chunk.Length < 2 * CohereAsrConfig.HopLength)
            {
                continue;
            }
            cancel.ThrowIfCancellationRequested();
            Logs.Verbose($"[CohereAsr] chunk {texts.Count + 1} of {chunks.Count}: {(end - start) / (double)CohereAsrConfig.SampleRate:0.0} s");
            string text = TranscribeChunk(backend, chunk, prompt, cancel);
            if (text.Length > 0)
            {
                texts.Add(text);
            }
        }
        return TranscriptJoiner.Join(texts);
    }

    /// <summary>The text of one window, or of a longer clip, together with its words timed.</summary>
    /// <param name="text">Text to time instead of a transcript (lyrics, a script): the clip must fit one chunk (<see cref="KnownTextSeconds"/>), and nothing is decoded.
    /// The text is taken to be in the audio: a text that is not there is still laid over it, and nothing says so.</param>
    /// <param name="refineWithBoundaryHead">Move each word's start and end to where the word boundary head scores them highest (the default); false keeps the
    /// word timestamp head's frame-level times, which skips the boundary head's convolutions.</param>
    /// <exception cref="NotSupportedException">The checkpoint has no alignment heads.</exception>
    /// <exception cref="ArgumentException"><paramref name="text"/> is given for a clip that needs more than one chunk.</exception>
    public CohereAsrTranscript TranscribeWithWords(IBackend backend, ReadOnlySpan<float> audio, string? language = null, bool verbatim = true, string? text = null, bool refineWithBoundaryHead = true,
        CancellationToken cancel = default)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        ArgumentNullException.ThrowIfNull(backend);
        CohereAsrAlignmentHead head = _alignmentHead
            ?? throw new NotSupportedException("This Cohere Transcribe checkpoint has no word timestamp heads (aux_ctc.*).");
        IReadOnlyList<(int Start, int End)> chunks = PlanChunks(Config, audio);
        if (text is not null && chunks.Count > 1)
        {
            // The caller's request is at fault, not the model: a clip this long is windowed, and a known text belongs to one window.
            throw new ArgumentException($"Known text is aligned within one chunk of up to {KnownTextSeconds:0} seconds; the clip needs {chunks.Count}.", nameof(text));
        }

        CohereAsrAlignmentTokenizer words = _alignmentTokenizer ??= CohereAsrAlignmentTokenizer.FromFolder(_folder);
        using ExactGemmScope exact = new(backend, ExactGemms);
        PreloadWeights(backend, withAlignmentHeads: true);
        int[] prompt = Tokenizer.Prompt(language, verbatim);
        HashSet<int> taps = refineWithBoundaryHead ? [Config.WordTimestampLayer, Config.WordBoundaryLayer] : [Config.WordTimestampLayer];
        List<string> texts = [];
        List<CohereAsrWord> allWords = [];
        List<CohereAsrUnalignedWord> unaligned = [];
        List<string> errors = [];
        double offset = 0;
        foreach ((int start, int end) in chunks)
        {
            ReadOnlySpan<float> chunk = audio[start..end];
            if (chunk.Length < 2 * CohereAsrConfig.HopLength)
            {
                // Too short to decode, but it still takes its frames: the processor shifts each chunk's word times by the summed frame counts of the chunks
                // before it (attention-mask sums x 10 ms), so the times of the later chunks stay where the processor puts them.
                offset += CohereAsrFeatureExtractor.FrameCount(chunk.Length) * 0.01;
                continue;
            }
            cancel.ThrowIfCancellationRequested();
            using Tensor features = _features.Compute(chunk);
            Dictionary<int, Tensor> states = [];
            try
            {
                using Tensor encoded = _encoder.Forward(backend, features, (layer, tensor) =>
                {
                    Tensor copy = new(tensor.Shape, DType.F32);
                    tensor.AsReadOnlySpan<float>().CopyTo(copy.AsSpan<float>());
                    states[layer] = copy;
                }, taps);
                cancel.ThrowIfCancellationRequested();
                string chunkText = text ?? Tokenizer.Decode(Decode(backend, encoded, prompt, cancel));
                int frames = (int)features.Shape[0];
                if (chunkText.Length > 0)
                {
                    texts.Add(chunkText);
                    bool noSpace = language is not null ? WritingScripts.IsNoSpaceLanguage(language) : WritingScripts.IsChineseOrJapanese(chunkText);
                    float[] ctc = head.CtcLogProbabilities(backend, states[Config.WordTimestampLayer]);
                    float[]? boundary = refineWithBoundaryHead ? head.BoundaryScores(backend, states[Config.WordBoundaryLayer], features) : null;
                    CohereAsrAlignment aligned = CohereAsrWordAligner.Align(words.Words(chunkText, noSpace), ctc, (int)states[Config.WordTimestampLayer].Shape[0],
                        Config.AlignmentVocabSize, words.BlankId, frames, boundary, Config, noSpace ? string.Empty : " ");
                    int before = allWords.Count + unaligned.Count;
                    // Times are whole 10 ms frames: rounding only removes float noise.
                    // Each word says what stands before it in the text: nothing inside a Chinese or Japanese chunk, a space inside any other, and between chunks
                    // whatever the two texts' scripts call for (the same rule that joins the chunk texts).
                    string between = noSpace ? string.Empty : " ";
                    string chunkSeparator = allWords.Count > 0 && aligned.Words.Count > 0 && TranscriptJoiner.NeedsSpace(allWords[^1].Text, aligned.Words[0].Text) ? " " : string.Empty;
                    bool firstOfTranscript = allWords.Count == 0;
                    for (int i = 0; i < aligned.Words.Count; i++)
                    {
                        CohereAsrWord w = aligned.Words[i];
                        allWords.Add(new CohereAsrWord(w.Text, Math.Round(offset + w.Start, 2), Math.Round(offset + w.End, 2),
                            i == 0 ? (firstOfTranscript ? string.Empty : chunkSeparator) : between));
                    }
                    unaligned.AddRange(aligned.Unaligned.Select(w => new CohereAsrUnalignedWord(w.Text, before + w.Index)));
                    if (aligned.Error is not null)
                    {
                        errors.Add(aligned.Error);
                    }
                }
                // As the processor does: the next chunk starts after the frames of this one, not at its sample position.
                offset += frames * 0.01;
            }
            finally
            {
                foreach (Tensor state in states.Values)
                {
                    state.Dispose();
                }
            }
        }
        return new CohereAsrTranscript(TranscriptJoiner.Join(texts), allWords, unaligned, errors.Count == 0 ? null : string.Join(" ", errors));
    }

    /// <summary>One window of audio: features, encoder, then greedy decoding until the end token or the generation cap. Returns the text.</summary>
    internal string TranscribeChunk(IBackend backend, ReadOnlySpan<float> audio, int[] prompt, CancellationToken cancel = default)
    {
        List<int> generated = DecodeChunk(backend, audio, prompt, cancel);
        return Tokenizer.Decode(generated);
    }

    /// <summary>The generated ids of one window (end token excluded).</summary>
    internal List<int> DecodeChunk(IBackend backend, ReadOnlySpan<float> audio, int[] prompt, CancellationToken cancel = default)
    {
        cancel.ThrowIfCancellationRequested();
        using Tensor features = _features.Compute(audio);
        using Tensor encoded = _encoder.Forward(backend, features);
        cancel.ThrowIfCancellationRequested();
        return Decode(backend, encoded, prompt, cancel);
    }

    /// <summary>Greedy decoding over an encoder output.</summary>
    internal List<int> Decode(IBackend backend, Tensor encoded, int[] prompt, CancellationToken cancel = default)
    {
        using CohereAsrDecoder.State state = _decoder.Start(backend, encoded);
        int budget = Config.MaxLength - prompt.Length;
        List<int> generated = new(budget);
        Tensor logits = _decoder.Step(backend, prompt, state);
        try
        {
            Span<int> one = stackalloc int[1];
            for (int step = 0; step < budget; step++)
            {
                cancel.ThrowIfCancellationRequested();
                int next = ArgMax(logits);
                if (next == Config.EosTokenId)
                {
                    break;
                }
                generated.Add(next);
                if (step == budget - 1)
                {
                    // The cap ends the text here: the step that would predict the next token is not run.
                    Logs.Warning($"[CohereAsr] a window hit the {Config.MaxLength}-token cap before the end token; its text may be cut short.");
                    break;
                }
                logits.Dispose();
                one[0] = next;
                logits = _decoder.Step(backend, one, state);
            }
        }
        finally
        {
            logits.Dispose();
        }
        return generated;
    }

    /// <summary>Keeps the weights resident on <paramref name="backend"/>; a card that cannot hold them streams them per use instead, with one warning.</summary>
    internal void PreloadWeights(IBackend backend, bool withAlignmentHeads = false)
    {
        Tensor[] encoder = [.. _encoder.EnumerateWeights()];
        Tensor[] decoder = [.. _decoder.EnumerateWeights()];
        Tensor[] heads = withAlignmentHeads ? [.. _alignmentHead?.EnumerateWeights() ?? []] : [];
        try
        {
            backend.PreloadWeights(encoder);
            backend.PreloadWeights(decoder);
            if (heads.Length > 0)
            {
                backend.PreloadWeights(heads);
            }
        }
        catch (OutOfVramException ex)
        {
            if (Interlocked.Exchange(ref _weightsWarned, 1) == 0)
            {
                Logs.Warning($"[CohereAsr] the weights do not fit in free VRAM ({ex.Message}); they stream per use instead.");
            }
        }
    }

    private static unsafe int ArgMax(Tensor logits)
    {
        int count = (int)logits.Shape[logits.Shape.Rank - 1];
        float* values = (float*)logits.DataPointer;
        int best = 0;
        float bestValue = float.NegativeInfinity;
        for (int i = 0; i < count; i++)
        {
            if (values[i] > bestValue)
            {
                bestValue = values[i];
                best = i;
            }
        }
        return best;
    }

    /// <summary>Frees the model's copies and the mapped checkpoint.</summary>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
        {
            return;
        }
        _encoder.Dispose();
        _decoder.Dispose();
        _alignmentHead?.Dispose();
        _loader.Dispose();
    }
}

/// <summary>A transcript with its words timed (seconds from the start of the audio), the words that could not be timed, and what went wrong, if anything.</summary>
public sealed record CohereAsrTranscript(string Text, IReadOnlyList<CohereAsrWord> Words, IReadOnlyList<CohereAsrUnalignedWord> Unaligned, string? AlignmentError);
