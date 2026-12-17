using System.Globalization;

namespace HartsyInference.Audio.Watermark.SilentCipher;

/// <summary>The settings of one SilentCipher checkpoint (the keys of its <c>hparams.yaml</c> the networks and the signal path need).
/// <see cref="Sony44k"/> is the one the Irodori-TTS code loads (<c>sony/silentcipher</c>, <c>44_1_khz/73999_iteration</c>).</summary>
public sealed record SilentCipherConfig
{
    /// <summary>Sample rate the networks work at.</summary>
    public int SampleRate { get; init; } = 44_100;

    /// <summary>STFT size (also the window).</summary>
    public int NFft { get; init; } = 4096;

    /// <summary>STFT hop.</summary>
    public int HopLength { get; init; } = 2048;

    /// <summary>Frequency rows the message occupies (the lowest ones).</summary>
    public int MessageBandSize { get; init; } = 1024;

    /// <summary>One-hot width of a message symbol (a 2-bit value plus one for the terminator).</summary>
    public int MessageDim { get; init; } = 5;

    /// <summary>Symbols in one repetition of the message, the terminator included.</summary>
    public int MessageLength { get; init; } = 21;

    /// <summary>Loudness of the mark below the carrier, in dB.</summary>
    public double MessageSdr { get; init; } = 47;

    /// <summary>Conv layers of the carrier encoder.</summary>
    public int EncoderLayers { get; init; } = 3;

    /// <summary>Conv layers of the carrier decoder.</summary>
    public int CarrierDecoderLayers { get; init; } = 4;

    /// <summary>Scale the mark by the RMS of the whole carrier (the checkpoint's setting).</summary>
    public bool UtteranceLevelNormalization { get; init; } = true;

    /// <summary>The mark is subtracted from the carrier (the checkpoint's setting).</summary>
    public bool EnsureNegativeMessage { get; init; } = true;

    /// <summary>Mean power of the training speech: audio is scaled to it before the networks and back after.</summary>
    public double AverageEnergy { get; init; } = 0.002837200844477648;

    /// <summary>Bytes of payload: two bits per message symbol, the terminator not counted.</summary>
    public int PayloadBytes => (MessageLength - 1) * 2 / 8;

    /// <summary>Frequency rows of the spectrum.</summary>
    public int Bins => NFft / 2 + 1;

    /// <summary>The settings of <c>sony/silentcipher</c> <c>44_1_khz/73999_iteration/hparams.yaml</c>.</summary>
    public static SilentCipherConfig Sony44k { get; } = new();

    /// <summary>Reads the keys this implementation uses from a flat <c>key: value</c> <c>hparams.yaml</c>, and refuses a checkpoint whose other settings
    /// change what the networks compute (a variant it does not implement).</summary>
    /// <exception cref="NotSupportedException">A setting outside what is implemented.</exception>
    public static SilentCipherConfig FromHparams(string yaml)
    {
        Dictionary<string, string> values = new(StringComparer.Ordinal);
        foreach (string raw in yaml.Split('\n'))
        {
            string line = raw.TrimEnd('\r');
            int colon = line.IndexOf(':');
            if (colon <= 0 || line.StartsWith('#') || char.IsWhiteSpace(line[0]))
                continue;
            values[line[..colon].Trim()] = line[(colon + 1)..].Trim();
        }

        string Get(string key) => values.TryGetValue(key, out string? v) ? v : throw new InvalidDataException($"hparams.yaml has no '{key}'.");
        int Int(string key) => int.Parse(Get(key), CultureInfo.InvariantCulture);
        double Dbl(string key) => double.Parse(Get(key), CultureInfo.InvariantCulture);
        bool Bool(string key) => Get(key) switch { "true" => true, "false" => false, var other => throw new InvalidDataException($"hparams.yaml '{key}' is '{other}', not true or false.") };

        foreach (string flag in new[] { "ensure_constrained_message", "frame_level_normalization", "no_normalization" })
            if (Bool(flag))
                throw new NotSupportedException($"SilentCipher setting '{flag}: true' is not implemented.");
        if (Int("n_messages") != 1)
            throw new NotSupportedException("SilentCipher checkpoints with more than one message decoder are not implemented.");
        if (!Bool("ensure_negative_message"))
            throw new NotSupportedException("SilentCipher setting 'ensure_negative_message: false' is not implemented.");

        return new SilentCipherConfig
        {
            SampleRate = Int("SR"),
            NFft = Int("N_FFT"),
            HopLength = Int("HOP_LENGTH"),
            MessageBandSize = Int("message_band_size"),
            MessageDim = Int("message_dim"),
            MessageLength = Int("message_len"),
            MessageSdr = Dbl("message_sdr"),
            EncoderLayers = Int("enc_n_layers"),
            CarrierDecoderLayers = Int("dec_c_n_layers"),
            UtteranceLevelNormalization = Bool("utterance_level_normalization"),
            EnsureNegativeMessage = true,
        };
    }
}
