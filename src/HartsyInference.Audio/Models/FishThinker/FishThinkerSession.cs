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
    private const int AudioStart = 248070;
    private const int AudioEnd = 248071;
    private const int AudioPad = 248076;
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
