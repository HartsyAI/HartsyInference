using System.Text.Json;

namespace HartsyInference.Audio.Models.CohereAsr;

/// <summary>Geometry of a Cohere Transcribe 2 checkpoint (the 2B model and its nano sibling), read from the repo's <c>config.json</c> and
/// <c>processor_config.json</c> rather than hardcoded: the two sizes differ in width, depth and the tap the word-boundary head reads.</summary>
public sealed record CohereAsrConfig
{
    /// <summary>Input rate of the front end.</summary>
    public const int SampleRate = 16_000;

    /// <summary>Samples per spectrogram frame.</summary>
    public const int HopLength = 160;

    /// <summary>Encoder width.</summary>
    public required int EncoderDim { get; init; }

    /// <summary>Encoder Conformer layers.</summary>
    public required int EncoderLayers { get; init; }

    /// <summary>Encoder attention heads.</summary>
    public required int EncoderHeads { get; init; }

    /// <summary>Encoder feed-forward width.</summary>
    public required int EncoderIntermediate { get; init; }

    /// <summary>Depthwise kernel of the encoder convolution module.</summary>
    public required int ConvKernel { get; init; }

    /// <summary>Mel bins of the front end.</summary>
    public required int MelBins { get; init; }

    /// <summary>Channels of the subsampling convolutions.</summary>
    public required int SubsamplingChannels { get; init; }

    /// <summary>Frames per encoder token.</summary>
    public required int SubsamplingFactor { get; init; }

    /// <summary>Epsilon of every RMS norm (encoder and decoder).</summary>
    public required float NormEps { get; init; }

    /// <summary>Rotary base of the encoder.</summary>
    public required float EncoderRopeTheta { get; init; }

    /// <summary>Weight of each encoder feed-forward's residual contribution.</summary>
    public required float FeedForwardScale { get; init; }

    /// <summary>Decoder width.</summary>
    public required int DecoderDim { get; init; }

    /// <summary>Decoder layers.</summary>
    public required int DecoderLayers { get; init; }

    /// <summary>Decoder query heads.</summary>
    public required int DecoderHeads { get; init; }

    /// <summary>Decoder key/value heads of the self-attention (the cross-attention keeps one per query head).</summary>
    public required int DecoderKvHeads { get; init; }

    /// <summary>Decoder head width.</summary>
    public required int DecoderHeadDim { get; init; }

    /// <summary>Decoder feed-forward width.</summary>
    public required int DecoderIntermediate { get; init; }

    /// <summary>Rotary base of the decoder.</summary>
    public required float DecoderRopeTheta { get; init; }

    /// <summary>Token vocabulary (tied embedding and output projection).</summary>
    public required int VocabSize { get; init; }

    /// <summary>Positions the decoder can hold, prompt included.</summary>
    public required int MaxPositions { get; init; }

    /// <summary>First decoder token (the metaspace piece).</summary>
    public required int DecoderStartTokenId { get; init; }

    /// <summary>End-of-text token.</summary>
    public required int EosTokenId { get; init; }

    /// <summary>Upstream's generation cap, prompt included.</summary>
    public required int MaxLength { get; init; }

    /// <summary>The encoder layer whose output feeds the word CTC head (the head reads the hidden state after this many blocks plus the
    /// subsampler, so block <c>n</c>'s output).</summary>
    public required int WordTimestampLayer { get; init; }

    /// <summary>The encoder layer whose output feeds the word-boundary head.</summary>
    public required int WordBoundaryLayer { get; init; }

    /// <summary>Output width of the word CTC head.</summary>
    public required int AlignmentVocabSize { get; init; }

    /// <summary>Channels of the word-boundary head.</summary>
    public required int BoundaryDim { get; init; }

    /// <summary>Kernel of the word-boundary head's convolutions.</summary>
    public required int BoundaryKernel { get; init; }

    /// <summary>Dilations of the word-boundary head's residual blocks.</summary>
    public required IReadOnlyList<int> BoundaryDilations { get; init; }

    /// <summary>Dither amplitude of the front end (deterministic, seeded by the clip length).</summary>
    public float Dither { get; init; } = 1e-5f;

    /// <summary>Preemphasis coefficient of the front end.</summary>
    public float Preemphasis { get; init; } = 0.97f;

    /// <summary>Longest clip one pass takes, in seconds; longer audio is split at its quietest points.</summary>
    public float MaxAudioClipSeconds { get; init; } = 35f;

    /// <summary>Width of the window, at the end of a full-length chunk, searched for the quietest split point.</summary>
    public float OverlapChunkSeconds { get; init; } = 5f;

    /// <summary>How far, in 10 ms frames, a word boundary may move from where the CTC head put it.</summary>
    public int BoundaryWindowFrames { get; init; } = 48;

    /// <summary>Score lost per frame a boundary moves from its CTC anchor.</summary>
    public double BoundaryPenalty { get; init; } = 0.05;

    /// <summary>The shortest a placed word may be, in 10 ms frames.</summary>
    public int BoundaryMinDurationFrames { get; init; } = 6;

    /// <summary>Reads the config from a model folder's <c>config.json</c> (and <c>processor_config.json</c> when present).</summary>
    public static CohereAsrConfig FromFolder(string folder)
    {
        string configPath = Path.Combine(folder, "config.json");
        if (!File.Exists(configPath))
        {
            throw new FileNotFoundException($"Cohere Transcribe needs config.json in '{folder}'.", configPath);
        }
        using JsonDocument config = JsonDocument.Parse(File.ReadAllBytes(configPath));
        string processorPath = Path.Combine(folder, "processor_config.json");
        using JsonDocument? processor = File.Exists(processorPath) ? JsonDocument.Parse(File.ReadAllBytes(processorPath)) : null;
        return FromJson(config.RootElement, processor?.RootElement);
    }

    /// <summary>Builds the config from the parsed <c>config.json</c> and, optionally, <c>processor_config.json</c>.</summary>
    public static CohereAsrConfig FromJson(JsonElement config, JsonElement? processor = null)
    {
        JsonElement encoder = config.GetProperty("encoder_config");
        JsonElement decoder = config.GetProperty("decoder_config");
        JsonElement alignment = config.GetProperty("alignment_head_config");
        float encoderEps = (float)encoder.GetProperty("rms_norm_eps").GetDouble();
        float decoderEps = (float)decoder.GetProperty("rms_norm_eps").GetDouble();
        if (encoderEps != decoderEps)
        {
            throw new NotSupportedException($"Cohere Transcribe shares one RMS-norm epsilon; the config has {encoderEps} and {decoderEps}.");
        }

        CohereAsrConfig result = new()
        {
            EncoderDim = encoder.GetProperty("hidden_size").GetInt32(),
            EncoderLayers = encoder.GetProperty("num_hidden_layers").GetInt32(),
            EncoderHeads = encoder.GetProperty("num_attention_heads").GetInt32(),
            EncoderIntermediate = encoder.GetProperty("intermediate_size").GetInt32(),
            ConvKernel = encoder.GetProperty("conv_kernel_size").GetInt32(),
            MelBins = encoder.GetProperty("num_mel_bins").GetInt32(),
            SubsamplingChannels = encoder.GetProperty("subsampling_conv_channels").GetInt32(),
            SubsamplingFactor = encoder.GetProperty("subsampling_factor").GetInt32(),
            NormEps = encoderEps,
            EncoderRopeTheta = (float)encoder.GetProperty("rope_parameters").GetProperty("rope_theta").GetDouble(),
            FeedForwardScale = (float)encoder.GetProperty("feed_forward_residual_scale").GetDouble(),
            DecoderDim = decoder.GetProperty("hidden_size").GetInt32(),
            DecoderLayers = decoder.GetProperty("num_hidden_layers").GetInt32(),
            DecoderHeads = decoder.GetProperty("num_attention_heads").GetInt32(),
            DecoderKvHeads = decoder.GetProperty("num_key_value_heads").GetInt32(),
            DecoderHeadDim = decoder.GetProperty("head_dim").GetInt32(),
            DecoderIntermediate = decoder.GetProperty("intermediate_size").GetInt32(),
            DecoderRopeTheta = (float)decoder.GetProperty("rope_parameters").GetProperty("rope_theta").GetDouble(),
            VocabSize = decoder.GetProperty("vocab_size").GetInt32(),
            MaxPositions = decoder.GetProperty("max_position_embeddings").GetInt32(),
            DecoderStartTokenId = config.GetProperty("decoder_start_token_id").GetInt32(),
            EosTokenId = config.GetProperty("eos_token_id").GetInt32(),
            MaxLength = 512,
            WordTimestampLayer = alignment.GetProperty("word_timestamp_layer").GetInt32(),
            WordBoundaryLayer = alignment.GetProperty("word_boundary_layer").GetInt32(),
            AlignmentVocabSize = alignment.GetProperty("vocab_size").GetInt32(),
            BoundaryDim = alignment.GetProperty("hidden_size").GetInt32(),
            BoundaryKernel = alignment.GetProperty("kernel_size").GetInt32(),
            BoundaryDilations = alignment.GetProperty("word_boundary_dilations").EnumerateArray().Select(static e => e.GetInt32()).ToArray(),
        };
        if (processor is { } timing)
        {
            result = result with
            {
                BoundaryWindowFrames = timing.TryGetProperty("word_boundary_window_frames", out JsonElement window) ? window.GetInt32() : result.BoundaryWindowFrames,
                BoundaryPenalty = timing.TryGetProperty("word_boundary_penalty", out JsonElement penalty) ? penalty.GetDouble() : result.BoundaryPenalty,
                BoundaryMinDurationFrames = timing.TryGetProperty("word_boundary_min_duration_frames", out JsonElement minimum) ? minimum.GetInt32() : result.BoundaryMinDurationFrames,
            };
        }
        if (processor is { } p && p.TryGetProperty("feature_extractor", out JsonElement extractor))
        {
            result = result with
            {
                Dither = ReadFloat(extractor, "dither", result.Dither),
                Preemphasis = ReadFloat(extractor, "preemphasis", result.Preemphasis),
                MaxAudioClipSeconds = ReadFloat(extractor, "max_audio_clip_s", result.MaxAudioClipSeconds),
                OverlapChunkSeconds = ReadFloat(extractor, "overlap_chunk_second", result.OverlapChunkSeconds),
            };
        }
        result.Validate();
        return result;
    }

    /// <summary>Whether the geometry is one the encoder, decoder and front end can run.</summary>
    public void Validate()
    {
        if (EncoderDim % EncoderHeads != 0)
        {
            throw new InvalidDataException($"Encoder width {EncoderDim} does not split into {EncoderHeads} heads.");
        }
        if (DecoderHeads % DecoderKvHeads != 0)
        {
            throw new InvalidDataException($"{DecoderHeads} decoder heads do not group over {DecoderKvHeads} key/value heads.");
        }
        if (SubsamplingFactor != 8)
        {
            throw new NotSupportedException($"The subsampler is three stride-2 convolutions (factor 8); the config asks for {SubsamplingFactor}.");
        }
        if (WordTimestampLayer >= EncoderLayers || WordBoundaryLayer >= EncoderLayers)
        {
            throw new InvalidDataException("An alignment head reads a layer the encoder does not have.");
        }
        if (MaxLength > MaxPositions)
        {
            throw new InvalidDataException($"The generation cap {MaxLength} exceeds the decoder's {MaxPositions} positions.");
        }
    }

    /// <summary>Encoder head width.</summary>
    public int EncoderHeadDim => EncoderDim / EncoderHeads;

    /// <summary>Width of the subsampler's flattened output: its channels times the mel bins left after three stride-2 halvings.</summary>
    public int SubsamplerFlatWidth => SubsamplingChannels * (MelBins / SubsamplingFactor);

    /// <summary>Encoder tokens produced for <paramref name="frames"/> spectrogram frames: three stride-2, kernel-3, pad-1 convolutions.</summary>
    public static int EncoderTokens(int frames)
    {
        int t = frames;
        for (int i = 0; i < 3; i++)
        {
            t = (t - 1) / 2 + 1;
        }
        return t;
    }

    private static float ReadFloat(JsonElement element, string name, float fallback) =>
        element.TryGetProperty(name, out JsonElement value) && value.ValueKind == JsonValueKind.Number ? (float)value.GetDouble() : fallback;
}
