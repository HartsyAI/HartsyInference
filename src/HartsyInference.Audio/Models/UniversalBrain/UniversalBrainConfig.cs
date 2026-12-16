using System.Text.Json;

namespace HartsyInference.Audio.Models.UniversalBrain;

/// <summary>The geometry of the Universal Brain EEG encoder, read from the release's <c>config.json</c> (<c>brain_model_config</c>)
/// or taken from <see cref="Base"/>, the released base model.</summary>
public sealed record UniversalBrainConfig
{
    /// <summary>The tokenizer the EEG path reads in <c>config.json</c>.</summary>
    public const string EegTokenizer = "eeg";

    /// <summary>The released base encoder's EEG path (checkpoint pinned at <c>facebook/universal-brain-base</c> <c>dacd78fe</c>).</summary>
    public static UniversalBrainConfig Base { get; } = new();

    /// <summary>The position every coordinate of a padding channel carries (neuralset's <c>ChannelPositions.INVALID_VALUE</c>): such a channel takes no part.</summary>
    public const float InvalidPosition = -0.1f;

    /// <summary>The most tokens (channels × time patches) one window may hold. Attention is quadratic in the tokens of a window, so this bounds the work and the
    /// memory of one call: upstream cuts its recordings into 8 s windows (16 patches), which is 1,024 tokens for 64 channels, and this is eight times that.</summary>
    public const int MaxWindowTokens = 8192;

    /// <summary>Token width.</summary>
    public int Dim { get; init; } = 768;

    /// <summary>Attention heads.</summary>
    public int Heads { get; init; } = 12;

    /// <summary>Transformer blocks.</summary>
    public int Depth { get; init; } = 12;

    /// <summary>Register tokens appended after the data tokens.</summary>
    public int Registers { get; init; } = 4;

    /// <summary>Samples in one time patch (one token per channel and patch).</summary>
    public int PatchSamples { get; init; } = 100;

    /// <summary>The sampling rate the encoder reads, in Hz.</summary>
    public double SampleRateHz { get; init; } = 200;

    /// <summary>Most time patches one window may hold (the time embedding's table length).</summary>
    public int MaxTimePatches { get; init; } = 4096;

    /// <summary>RMSNorm epsilon of the transformer (torchtitan's default; the release config does not carry it).</summary>
    public float NormEps { get; init; } = 1e-5f;

    /// <summary>Channel counts of the patch CNN's convolutions.</summary>
    public IReadOnlyList<int> CnnChannels { get; init; } = [128, 128, 128, 128];

    /// <summary>Kernel sizes of the patch CNN's convolutions.</summary>
    public IReadOnlyList<int> CnnKernels { get; init; } = [9, 7, 3, 3];

    /// <summary>Strides of the patch CNN's convolutions.</summary>
    public IReadOnlyList<int> CnnStrides { get; init; } = [5, 4, 2, 2];

    /// <summary>Padding of the patch CNN's convolutions, both sides.</summary>
    public IReadOnlyList<int> CnnPaddings { get; init; } = [4, 3, 1, 1];

    /// <summary>Groups of the patch CNN's GroupNorms.</summary>
    public int CnnGroups { get; init; } = 8;

    /// <summary>Scale applied to channel coordinates (metres) before the Fourier embedding.</summary>
    public double CoordinateScale { get; init; } = 5.0;

    /// <summary>The time embedding's frequency spread: the slowest frequency is the fastest divided by this.</summary>
    public double TimeBase { get; init; } = 640.0;

    /// <summary>The time embedding's fastest frequency, in Hz.</summary>
    public double TimeMaxFrequencyHz { get; init; } = 10.0;

    /// <summary>Hidden width of the SwiGLU feed-forward: the Llama rule (<c>⅔ · 4 · dim</c>, rounded up to a multiple of 256).</summary>
    public int FeedForwardDim => 256 * ((8 * Dim / 3 + 255) / 256);

    /// <summary>Tokens per second the encoder emits for each channel.</summary>
    public double TokenRateHz => SampleRateHz / PatchSamples;

    /// <summary>The seconds a token's time embedding is moved from its first sample to the centre of its patch.</summary>
    public double TokenCentreOffsetSeconds => (1.0 / TokenRateHz - 1.0 / SampleRateHz) / 2.0;

    /// <summary>Reads the EEG path from a release <c>config.json</c>. It refuses a causal encoder or one with its own position code,
    /// which this port does not build.</summary>
    /// <exception cref="InvalidDataException">The config has no EEG tokenizer, or describes an encoder this port does not build.</exception>
    public static UniversalBrainConfig FromJson(string json)
    {
        ArgumentNullException.ThrowIfNull(json);
        try
        {
            return Parse(json);
        }
        catch (Exception e) when (e is KeyNotFoundException or InvalidOperationException or FormatException)
        {
            // GetProperty and the typed getters throw bare exceptions where a key or type is not what the release has; the usual cause is another model's config.json beside the file.
            throw new InvalidDataException($"Universal Brain: this config.json is not the release's (a field is missing or has another type: {e.Message}). Is it another model's file?", e);
        }
    }

    private static UniversalBrainConfig Parse(string json)
    {
        using JsonDocument document = JsonDocument.Parse(json);
        JsonElement model = document.RootElement.GetProperty("brain_model_config");
        JsonElement encoder = model.GetProperty("encoder");
        string encoderName = encoder.GetProperty("name").GetString() ?? "";
        if (encoderName != "TitanTransformer" || encoder.GetProperty("causal").GetBoolean() || encoder.GetProperty("pos_embed").GetString() != "none")
        {
            throw new InvalidDataException(
                $"Universal Brain: this port builds the non-causal TitanTransformer without position code, the config has {encoder}.");
        }
        if (!model.GetProperty("tokenizers").TryGetProperty(EegTokenizer, out JsonElement eeg))
        {
            throw new InvalidDataException("Universal Brain: the config has no EEG tokenizer.");
        }
        JsonElement patchers = eeg.GetProperty("patchifiers");
        JsonElement time = patchers.GetProperty("time");
        JsonElement timeEmbed = time.GetProperty("pos_embed");
        if (timeEmbed.GetProperty("name").GetString() != "TimeInSeconds" || timeEmbed.GetProperty("token_time").GetString() != "center"
            || timeEmbed.GetProperty("start_seconds").GetDouble() != 0.0)
        {
            throw new InvalidDataException($"Universal Brain: this port builds a TimeInSeconds embedding at token centres from 0 s, the config has {timeEmbed}.");
        }
        JsonElement spaceEmbed = patchers.GetProperty("space").GetProperty("pos_embed");
        if (spaceEmbed.GetProperty("name").GetString() != "ChannelPositionEmbeddings" || !spaceEmbed.GetProperty("unknown_position").GetBoolean())
        {
            throw new InvalidDataException($"Universal Brain: this port builds ChannelPositionEmbeddings with a learned unknown position, the config has {spaceEmbed}.");
        }
        JsonElement proj = eeg.GetProperty("input_proj");
        if (proj.GetProperty("name").GetString() != "ConvStackPatchCnn")
        {
            throw new InvalidDataException($"Universal Brain: this port builds the ConvStackPatchCnn input projection, the config has {proj}.");
        }
        return new UniversalBrainConfig
        {
            Dim = model.GetProperty("encoder_dim").GetInt32(),
            Heads = encoder.GetProperty("heads").GetInt32(),
            Depth = encoder.GetProperty("depth").GetInt32(),
            Registers = model.GetProperty("n_register_tokens").GetInt32(),
            PatchSamples = time.GetProperty("patch_size").GetInt32(),
            SampleRateHz = eeg.GetProperty("extractor").GetProperty("frequency").GetDouble(),
            MaxTimePatches = timeEmbed.GetProperty("max_seq_len").GetInt32(),
            CoordinateScale = spaceEmbed.GetProperty("coordinate_scale").GetDouble(),
            TimeBase = timeEmbed.GetProperty("base").GetDouble(),
            TimeMaxFrequencyHz = timeEmbed.GetProperty("max_frequency").GetDouble(),
            CnnChannels = Ints(proj, "channels"),
            CnnKernels = Ints(proj, "kernel_sizes"),
            CnnStrides = Ints(proj, "strides"),
            CnnPaddings = Ints(proj, "paddings"),
            CnnGroups = proj.GetProperty("groups").GetInt32(),
        };
    }

    private static int[] Ints(JsonElement parent, string name) => [.. parent.GetProperty(name).EnumerateArray().Select(e => e.GetInt32())];
}
