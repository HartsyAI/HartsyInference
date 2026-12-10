using System.Text.Json;
using HartsyInference.LLM.Transformer;

namespace HartsyInference.Audio.Models.Qwen3Asr;

/// <summary>One Qwen3-ASR checkpoint's <c>config.json</c>: the recogniser (<c>Qwen/Qwen3-ASR-1.7B</c>, a vocabulary head) or
/// the forced aligner (<c>Qwen/Qwen3-ForcedAligner-0.6B</c>, a <c>classify_num</c>-way timestamp head), both an audio tower
/// whose rows replace the <c>&lt;|audio_pad|&gt;</c> placeholders of a Qwen3 text decoder.</summary>
/// <remarks>The text config's interleaved M-RoPE (<c>mrope_section</c>) is read but not applied: upstream's
/// <c>get_rope_index</c> gives all three axes the same position, so every section rotates by the token position and the
/// result is the decoder's plain 1D RoPE.</remarks>
public sealed record Qwen3AsrConfig
{
    /// <summary>The audio tower.</summary>
    public required Qwen3AsrAudioConfig Audio { get; init; }

    /// <summary>The text decoder, with <see cref="TransformerConfig.VocabSize"/> set to the head's rows.</summary>
    public required TransformerConfig Text { get; init; }

    /// <summary>Rows of the embedding table (<c>text_config.vocab_size</c>).</summary>
    public required int EmbeddingRows { get; init; }

    /// <summary>Id of <c>&lt;|audio_pad|&gt;</c>, replaced by the audio rows.</summary>
    public required int AudioTokenId { get; init; }

    /// <summary>Id of <c>&lt;|audio_start|&gt;</c>.</summary>
    public required int AudioStartTokenId { get; init; }

    /// <summary>Id of <c>&lt;|audio_end|&gt;</c>.</summary>
    public required int AudioEndTokenId { get; init; }

    /// <summary>True for the forced aligner, whose head classifies timestamps instead of predicting tokens.</summary>
    public bool IsForcedAligner { get; init; }

    /// <summary>Id of <c>&lt;timestamp&gt;</c>, the aligner positions whose class is read; 0 for the recogniser.</summary>
    public int TimestampTokenId { get; init; }

    /// <summary>Milliseconds per timestamp class (<c>timestamp_segment_time</c>).</summary>
    public double TimestampSegmentMs { get; init; }

    /// <summary>Reads a Qwen3-ASR <c>config.json</c> (<c>model_type</c> <c>qwen3_asr</c>).</summary>
    /// <exception cref="InvalidDataException">The file is not a Qwen3-ASR config or a field is missing or inconsistent.</exception>
    public static Qwen3AsrConfig FromJson(string json)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(json);
        using JsonDocument document = JsonDocument.Parse(json);
        JsonElement root = document.RootElement;
        if (String(root, "model_type") != "qwen3_asr")
            throw new InvalidDataException("Not a Qwen3-ASR config: model_type must be 'qwen3_asr'.");
        JsonElement thinker = Object(root, "thinker_config");
        JsonElement audio = Object(thinker, "audio_config");
        JsonElement text = Object(thinker, "text_config");
        bool aligner = String(thinker, "model_type") == "qwen3_forced_aligner";
        int vocab = Int(text, "vocab_size");
        TransformerConfig decoder = Qwen3HfConfigReader.FromHuggingFace(text);
        int headRows = aligner ? Int(thinker, "classify_num") : vocab;
        CheckRope(text, decoder.HeadDim);
        Qwen3AsrAudioConfig tower = new()
        {
            NumMelBins = Int(audio, "num_mel_bins"),
            DownsampleHiddenSize = Int(audio, "downsample_hidden_size"),
            DModel = Int(audio, "d_model"),
            Heads = Int(audio, "encoder_attention_heads"),
            FfnDim = Int(audio, "encoder_ffn_dim"),
            Layers = Int(audio, "encoder_layers"),
            NWindow = Int(audio, "n_window"),
            NWindowInfer = Int(audio, "n_window_infer"),
            OutputDim = Int(audio, "output_dim"),
            MaxSourcePositions = Int(audio, "max_source_positions"),
        };
        if (String(audio, "activation_function") is { } act && act != "gelu")
            throw new InvalidDataException($"Qwen3-ASR audio tower activation '{act}' is not supported (gelu only).");
        if (audio.TryGetProperty("scale_embedding", out JsonElement scale) && scale.ValueKind == JsonValueKind.True)
            throw new InvalidDataException("Qwen3-ASR audio tower scale_embedding=true is not supported.");
        Qwen3AsrConfig config = new()
        {
            Audio = tower,
            // The head is read from lm_head.weight even when the config ties it: the recogniser ships the tied rows.
            Text = decoder with { VocabSize = headRows, TieWordEmbeddings = false },
            EmbeddingRows = vocab,
            AudioTokenId = Int(thinker, "audio_token_id"),
            AudioStartTokenId = Int(thinker, "audio_start_token_id"),
            AudioEndTokenId = Int(thinker, "audio_end_token_id"),
            IsForcedAligner = aligner,
            TimestampTokenId = aligner ? Int(root, "timestamp_token_id") : 0,
            TimestampSegmentMs = aligner ? Number(root, "timestamp_segment_time") : 0d,
        };
        config.Validate();
        return config;
    }

    /// <summary>Throws when the two halves do not fit together.</summary>
    public void Validate()
    {
        Audio.Validate();
        if (Audio.OutputDim != Text.HiddenSize)
            throw new InvalidDataException($"Audio rows are {Audio.OutputDim} wide but the decoder is {Text.HiddenSize}.");
        if (EmbeddingRows < 1 || Text.VocabSize < 1)
            throw new InvalidDataException("The embedding table and the head need at least one row.");
        foreach (int id in (ReadOnlySpan<int>)[AudioTokenId, AudioStartTokenId, AudioEndTokenId])
        {
            if ((uint)id >= (uint)EmbeddingRows) throw new InvalidDataException($"Token id {id} is outside the {EmbeddingRows}-row embedding table.");
        }
        if (IsForcedAligner && ((uint)TimestampTokenId >= (uint)EmbeddingRows || !(TimestampSegmentMs > 0)))
            throw new InvalidDataException("The forced aligner needs a timestamp token inside the vocabulary and a positive segment time.");
    }

    private static void CheckRope(JsonElement text, int headDim)
    {
        if (!text.TryGetProperty("rope_scaling", out JsonElement rope) || rope.ValueKind != JsonValueKind.Object) return;
        if (String(rope, "rope_type") is { } type && type != "default")
            throw new InvalidDataException($"Qwen3-ASR rope_type '{type}' is not supported (default only).");
        if (rope.TryGetProperty("mrope_section", out JsonElement sections) && sections.ValueKind == JsonValueKind.Array)
        {
            int sum = 0;
            foreach (JsonElement s in sections.EnumerateArray()) sum += s.GetInt32();
            if (sum != headDim / 2)
                throw new InvalidDataException($"mrope_section sums to {sum}, not half the head width {headDim}.");
        }
    }

    private static JsonElement Object(JsonElement e, string name) =>
        e.TryGetProperty(name, out JsonElement v) && v.ValueKind == JsonValueKind.Object ? v
            : throw new InvalidDataException($"Qwen3-ASR config: '{name}' must be an object.");

    private static int Int(JsonElement e, string name) =>
        e.TryGetProperty(name, out JsonElement v) && v.ValueKind == JsonValueKind.Number && v.TryGetInt32(out int i) ? i
            : throw new InvalidDataException($"Qwen3-ASR config: '{name}' must be an integer.");

    private static double Number(JsonElement e, string name) =>
        e.TryGetProperty(name, out JsonElement v) && v.ValueKind == JsonValueKind.Number ? v.GetDouble()
            : throw new InvalidDataException($"Qwen3-ASR config: '{name}' must be a number.");

    private static string? String(JsonElement e, string name) =>
        e.TryGetProperty(name, out JsonElement v) && v.ValueKind == JsonValueKind.String ? v.GetString() : null;
}
