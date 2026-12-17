using HartsyInference.Audio.Text;
using HartsyInference.Audio.Dsp.Windowing;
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
    private int _weightsWarned;
    private int _disposed;

    private CohereAsrModel(CohereAsrConfig config, SafeTensorsLoader loader, CohereAsrEncoder encoder, CohereAsrDecoder decoder,
        CohereAsrTokenizer tokenizer)
    {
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

    /// <summary>The encoder, for tests and for the alignment heads that read its intermediate layers.</summary>
    internal CohereAsrEncoder Encoder => _encoder;

    /// <summary>The decoder, for tests.</summary>
    internal CohereAsrDecoder Decoder => _decoder;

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
            return new CohereAsrModel(config, loader, encoder, decoder, tokenizer);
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

        int chunkSamples = (int)Math.Round(Config.MaxAudioClipSeconds * CohereAsrConfig.SampleRate);
        int contextSamples = (int)Math.Round(Config.OverlapChunkSeconds * CohereAsrConfig.SampleRate);
        IReadOnlyList<(int Start, int End)> chunks = EnergyChunkPlanner.Plan(audio, chunkSamples, contextSamples, EnergyWindowSamples);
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
    internal void PreloadWeights(IBackend backend)
    {
        Tensor[] encoder = [.. _encoder.EnumerateWeights()];
        Tensor[] decoder = [.. _decoder.EnumerateWeights()];
        try
        {
            backend.PreloadWeights(encoder);
            backend.PreloadWeights(decoder);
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
        _loader.Dispose();
    }
}
