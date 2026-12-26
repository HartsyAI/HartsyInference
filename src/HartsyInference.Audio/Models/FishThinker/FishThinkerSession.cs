using System.Text.Json;
using HartsyInference.Audio.Models.QwenOmni;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Ssm;

namespace HartsyInference.Audio.Models.FishThinker;

/// <summary>One serial Realtime1-Mini Thinker session with a bounded text context and its own audio history.</summary>
/// <remarks>Supply tokenized chat roles and text separately. The session inserts the audio markers.
/// Validation errors and pre-cancelled calls preserve state. A failure during inference resets the entire session.</remarks>
public sealed class FishThinkerSession : IDisposable
{
    public const int AudioStart = 248070;
    public const int AudioEnd = 248071;
    public const int AudioPad = 248076;
    private readonly IBackend _backend;
    private readonly FishThinkerAudioEncoder _audio;
    private readonly Qwen35Model _language;
    private int _disposed;

    internal FishThinkerSession(IBackend backend, FishThinkerAudioEncoder audio, Qwen35Model language)
    {
        _backend = backend;
        _audio = audio;
        _language = language;
        Reset();
    }

    /// <summary>Number of text, marker and audio rows already in the language context.</summary>
    public int Position => _language.CurrentPosition;

    /// <summary>Unused positions available to the next input or sampled token.</summary>
    public int RemainingTokens => _language.ContextCapacity - Position;

    /// <summary>True between the first continuing block and the end of the utterance.</summary>
    public bool AudioOpen { get; private set; }

    /// <summary>Load the base Thinker, excluding the optional multi-token predictor. The caller owns
    /// the backend and checkpoint tensors, including any mapped shards, until the session is disposed.</summary>
    public static FishThinkerSession FromHuggingFace(IBackend backend, string configJson,
        IReadOnlyDictionary<string, Tensor> weights, int maxSequenceLength)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(weights);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(maxSequenceLength);
        using JsonDocument config = JsonDocument.Parse(configJson);
        JsonElement root = config.RootElement;
        if (!root.TryGetProperty("model_type", out JsonElement family) || family.GetString() != "fish_omni"
            || root.GetProperty("fish_schema_version").GetInt32() != 1
            || root.GetProperty("audio_pad_token_id").GetInt32() != AudioPad)
        {
            throw new InvalidDataException("Expected a Realtime1-Mini Thinker configuration.");
        }
        JsonElement textConfig = root.GetProperty("text_config");
        Qwen35HfConfig text = Qwen35HfConfig.FromTextConfig(textConfig);
        if (text.HiddenSize != 2048 || text.NumLayers != 40 || text.VocabSize != 252288 || text.TieWordEmbeddings
            || text.NumExperts != 256 || text.NumExpertsPerTok != 8
            || root.GetProperty("audio_encoder_config").GetProperty("output_dim").GetInt32() != text.HiddenSize)
        {
            throw new InvalidDataException("Unsupported Thinker tower or language dimensions.");
        }
        ArgumentOutOfRangeException.ThrowIfGreaterThan(maxSequenceLength, textConfig.GetProperty("max_position_embeddings").GetInt32());
        TensorShape table = new(text.VocabSize, text.HiddenSize);
        if (!weights.TryGetValue("model.language_model.embed_tokens.weight", out Tensor? embedding) || !table.Equals(embedding.Shape)
            || !weights.TryGetValue("lm_head.weight", out Tensor? head) || !table.Equals(head.Shape))
        {
            throw new InvalidDataException("Thinker requires full input embeddings and an untied output head.");
        }

        FishThinkerAudioEncoder audio = new(backend);
        Qwen35Model? language = null;
        try
        {
            audio.LoadWeights(weights, DType.BF16);
            language = Qwen35Model.FromHuggingFace(weights, text, maxSequenceLength);
            return new FishThinkerSession(backend, audio, language);
        }
        catch
        {
            language?.Dispose();
            audio.Dispose();
            throw;
        }
    }

    /// <summary>Consume text such as an encoded user-role prefix without computing vocabulary scores.</summary>
    public void PrefillText(ReadOnlySpan<int> tokens, CancellationToken cancellationToken = default)
        => ProcessText(tokens, false, cancellationToken);

    /// <summary>Consume one or more text tokens and return vocabulary logits at the final position.
    /// Use the assistant prefix after final audio, then feed the tokens selected by the caller.</summary>
    public float[] ForwardText(ReadOnlySpan<int> tokens, CancellationToken cancellationToken = default)
        => ProcessText(tokens, true, cancellationToken);

    private float[] ProcessText(ReadOnlySpan<int> tokens, bool project, CancellationToken cancellationToken)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        cancellationToken.ThrowIfCancellationRequested();
        if (AudioOpen) throw new InvalidOperationException("Finish the current audio segment before adding text.");
        if (tokens.IsEmpty) throw new ArgumentException("At least one text token is required.", nameof(tokens));
        RequireSpace(tokens.Length);
        int[] ids = tokens.ToArray();
        foreach (int id in ids)
        {
            if ((uint)id >= (uint)_language.VocabSize || id is AudioPad or AudioStart or AudioEnd)
            {
                throw new ArgumentException($"Invalid text token {id}. Supply audio through AppendPcm.", nameof(tokens));
            }
        }
        try
        {
            float[] logits = [];
            if (project)
            {
                logits = _language.ForwardLastLogits(_backend, ids);
            }
            else
            {
                using Tensor embeds = new(new TensorShape(1, ids.Length, _language.DModel), DType.F32);
                _language.EmbedLookup(embeds, ids);
                using Tensor hidden = _language.ForwardEmbedsHidden(_backend, embeds, ids.Length);
            }
            cancellationToken.ThrowIfCancellationRequested();
            return logits;
        }
        catch
        {
            Reset();
            throw;
        }
    }

    /// <summary>Append 16 kHz mono PCM with the overlap and final-block rules of
    /// <see cref="FishThinkerAudioEncoder.EncodePcm"/>. Returns the number of audio rows, excluding markers.
    /// The language context survives the last block so the next text tokens can start the response.</summary>
    public int AppendPcm(ReadOnlySpan<float> samples, bool isFinal, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        cancellationToken.ThrowIfCancellationRequested();
        int rows = _audio.CountRows(samples.Length, isFinal);
        int count = rows + (AudioOpen ? 0 : 1) + (isFinal ? 1 : 0);
        // A continuing block needs space for at least one final audio row and the closing marker.
        RequireSpace(isFinal ? count : count + 2);
        int[] ids = new int[count];
        Array.Fill(ids, AudioPad);
        if (!AudioOpen) ids[0] = AudioStart;
        if (isFinal) ids[^1] = AudioEnd;
        try
        {
            using Tensor encoded = _audio.EncodePcm(samples, isFinal, cancellationToken);
            _backend.Sync();
            cancellationToken.ThrowIfCancellationRequested();
            using Tensor embeds = new(new TensorShape(1, count, _language.DModel), DType.F32);
            _language.EmbedLookup(embeds, ids);
            QwenOmniProcessor.SpliceAudioRows(ids, AudioPad, embeds.AsSpan<float>(), encoded.AsReadOnlySpan<float>(), _language.DModel);
            using Tensor hidden = _language.ForwardEmbedsHidden(_backend, embeds, count);
            cancellationToken.ThrowIfCancellationRequested();
            AudioOpen = !isFinal;
            return rows;
        }
        catch
        {
            Reset();
            throw;
        }
    }

    private void RequireSpace(int count)
    {
        if (count > RemainingTokens)
        {
            throw new InvalidOperationException("Thinker context is full. Reset and prefill a shorter conversation.");
        }
    }

    /// <summary>Discard the conversation and all acoustic history.</summary>
    public void Reset()
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        _language.ResetState();
        _audio.Reset();
        AudioOpen = false;
    }

    /// <summary>Release the language model and audio encoder.</summary>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        _language.Dispose();
        _audio.Dispose();
    }
}
