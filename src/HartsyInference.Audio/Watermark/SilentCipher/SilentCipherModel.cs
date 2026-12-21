using HartsyInference.Audio.Dsp.Spectral;
using HartsyInference.Audio.Dsp;
using HartsyInference.Audio.Io;
using HartsyInference.Audio.Models.Vocoders;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.PyTorch;

namespace HartsyInference.Audio.Watermark.SilentCipher;

/// <summary>SilentCipher (Sony Research, MIT code): an imperceptible watermark that lives in the magnitude spectrogram. A small convolutional encoder turns the
/// STFT magnitude of the clip and the payload into a message pattern, which is subtracted from the magnitude 47 dB below its level; a convolutional decoder reads the
/// pattern back from the magnitude of the marked clip. The embedder needs <c>enc_c</c> and <c>dec_c</c>, the detector <c>dec_m_0</c>.
/// <para>The signal path is the upstream one (<c>sony/silentcipher</c> <c>server.py</c> at <c>SesameAILabs/silentcipher</c> d46d7d08): resample to 44.1 kHz, scale to the
/// training speech's power, STFT with a periodic Hann window of 4096 and hop 2048 (<c>center=True</c>, the clip zero-padded to a whole number of windows),
/// network, inverse STFT with the original phase, undo the scale, resample back.</para>
/// <para>The networks normalise with the statistics of the clip itself (see <see cref="SilentCipherLayer"/>), so each layer sees the whole spectrogram: memory grows with the
/// length of the clip (about 85 MB per second of audio while embedding), and the mark of a clip depends on all of it.</para></summary>
public sealed class SilentCipherModel : IAudioWatermarkEmbedder, IAudioWatermarkDetector, IDisposable
{
    private readonly List<PytorchPickleLoader> _loaders;
    private readonly SilentCipherStack? _encoder;
    private readonly SilentCipherStack? _carrierDecoder;
    private readonly SilentCipherStack? _messageDecoder;
    private readonly float[]? _encoderLinear;   // [band, symbols] row-major
    private readonly float[]? _encoderLinearBias;
    private readonly float[]? _messageLinear;   // [band]
    private readonly float _messageLinearBias;
    private int _disposed;

    private SilentCipherModel(SilentCipherConfig config, IReadOnlyDictionary<string, Tensor>? enc, IReadOnlyDictionary<string, Tensor>? dec,
        IReadOnlyDictionary<string, Tensor>? msg, List<PytorchPickleLoader> loaders)
    {
        Config = config;
        _loaders = loaders;
        if (enc is not null && dec is not null)
        {
            _encoder = SilentCipherStack.Load(enc, "module.", SilentCipherStack.FindIndices(enc, "module."));
            _carrierDecoder = SilentCipherStack.Load(dec, "module.", SilentCipherStack.FindIndices(dec, "module."));
            Check(_encoder.Count == config.EncoderLayers, $"enc_c has {_encoder.Count} layers, hparams say {config.EncoderLayers}");
            Check(_carrierDecoder.Count == config.CarrierDecoderLayers, $"dec_c has {_carrierDecoder.Count} layers, hparams say {config.CarrierDecoderLayers}");
            (_encoderLinear, _encoderLinearBias) = ReadLinear(enc, "module.linear", config.MessageBandSize, config.MessageDim);
        }

        if (msg is not null)
        {
            _messageDecoder = SilentCipherStack.Load(msg, "module.", SilentCipherStack.FindIndices(msg, "module."));
            Check(_messageDecoder.OutChannels == config.MessageDim, $"dec_m_0 has {_messageDecoder.OutChannels} output channels, hparams say {config.MessageDim}");
            (float[] w, float[] b) = ReadLinear(msg, "module.linear", 1, config.MessageBandSize);
            _messageLinear = w;
            _messageLinearBias = b[0];
        }
    }

    /// <summary>A model over weights that are already in memory (a state dict per network, keys as the checkpoints have them, <c>module.</c> prefix included).
    /// A null dictionary leaves that role out.</summary>
    internal static SilentCipherModel FromWeights(SilentCipherConfig config, IReadOnlyDictionary<string, Tensor>? encoder,
        IReadOnlyDictionary<string, Tensor>? carrierDecoder, IReadOnlyDictionary<string, Tensor>? messageDecoder) =>
        new(config, encoder, carrierDecoder, messageDecoder, []);

    /// <summary>The settings the networks were loaded with.</summary>
    public SilentCipherConfig Config { get; }

    /// <inheritdoc/>
    public int PayloadBytes => Config.PayloadBytes;

    /// <summary>Frames the convolutions take at a time on the CPU. Only the working memory depends on it, not the result.</summary>
    public int ConvTileColumns { get; private init; } = 16;

    /// <summary>Frames the convolutions take at a time on a GPU backend. Each tile is a host round trip (the slice goes up, the result comes back), so the tile is as
    /// wide as the card's working memory allows: a clip up to 256 frames (about 12 s) is one tile and the convolution, sigmoid and product stay on the device.</summary>
    public int GpuConvTileColumns { get; private init; } = 256;

    private int TileFor(IBackend backend) => backend.Device.IsGpu ? GpuConvTileColumns : ConvTileColumns;

    /// <summary>The same networks with another convolution tile (shares the weights; dispose only the original).</summary>
    internal SilentCipherModel WithConvTileColumns(int tileColumns) => new(this) { ConvTileColumns = tileColumns, GpuConvTileColumns = tileColumns };

    private SilentCipherModel(SilentCipherModel other)
    {
        Config = other.Config;
        _loaders = [];
        (_encoder, _carrierDecoder, _messageDecoder) = (other._encoder, other._carrierDecoder, other._messageDecoder);
        (_encoderLinear, _encoderLinearBias, _messageLinear, _messageLinearBias) = (other._encoderLinear, other._encoderLinearBias, other._messageLinear, other._messageLinearBias);
    }

    /// <summary>Loads a checkpoint folder: <c>hparams.yaml</c> and the networks the roles need (<c>enc_c.ckpt</c> and <c>dec_c.ckpt</c> to embed, <c>dec_m_0.ckpt</c> to detect).</summary>
    /// <exception cref="SilentCipherAssetMissingException">A needed file is not in the folder.</exception>
    public static SilentCipherModel Load(string folder, bool embedder = true, bool detector = true)
    {
        SilentCipherAssets.RequireFiles(folder, embedder, detector);
        SilentCipherConfig config = SilentCipherConfig.FromHparams(File.ReadAllText(Path.Combine(folder, SilentCipherAssets.HparamsFile)));
        List<PytorchPickleLoader> loaders = [];
        try
        {
            IReadOnlyDictionary<string, Tensor>? enc = null, dec = null, msg = null;
            if (embedder)
            {
                enc = Open(loaders, Path.Combine(folder, SilentCipherAssets.EncoderFile));
                dec = Open(loaders, Path.Combine(folder, SilentCipherAssets.CarrierDecoderFile));
            }

            if (detector) msg = Open(loaders, Path.Combine(folder, SilentCipherAssets.MessageDecoderFile));
            return new SilentCipherModel(config, enc, dec, msg, loaders);
        }
        catch
        {
            foreach (PytorchPickleLoader loader in loaders) loader.Dispose();
            throw;
        }
    }

    /// <summary>Loads the pinned checkpoint, fetching the files that are not in the audio cache yet (see <see cref="SilentCipherAssets"/>).</summary>
    public static async Task<SilentCipherModel> LoadPinnedAsync(bool embedder = true, bool detector = true, CancellationToken ct = default)
    {
        string folder = await SilentCipherAssets.FetchAsync(embedder, detector, ct).ConfigureAwait(false);
        return Load(folder, embedder, detector);
    }

    /// <inheritdoc/>
    public float[] Embed(IBackend backend, ReadOnlySpan<float> pcm, int sampleRate, ReadOnlySpan<byte> payload)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        if (_encoder is null || _carrierDecoder is null)
            throw new InvalidOperationException("This SilentCipherModel was loaded without the embedder networks (enc_c, dec_c).");
        if (payload.Length != PayloadBytes)
            throw new ArgumentException($"SilentCipher carries {PayloadBytes} bytes; the payload has {payload.Length}.", nameof(payload));
        if (pcm.Length == 0) return [];

        float[] y = Config.SampleRate == sampleRate ? pcm.ToArray() : SincResampler.Resample(pcm, sampleRate, Config.SampleRate);
        double sum = 0;
        foreach (float v in y) sum += (double)v * v;
        float originalPower = (float)(sum / y.Length);
        if (originalPower == 0f) return pcm.ToArray();   // silence has nothing to hide a mark in; upstream returns it unchanged

        float toTraining = MathF.Sqrt((float)Config.AverageEnergy / originalPower);
        int length = y.Length;
        int padded = length + (Config.NFft - length % Config.NFft);
        float[] x = new float[padded];
        for (int i = 0; i < length; i++) x[i] = y[i] * toTraining;

        (float[] magnitude, float[] phase, int frames) = Analyze(x);
        int bins = Config.Bins;
        int[] row = SilentCipherMessage.Encode(payload);
        double carrierSquares = 0;
        foreach (float m in magnitude) carrierSquares += (double)m * m;
        float utteranceScale = Config.UtteranceLevelNormalization ? MathF.Sqrt((float)(carrierSquares / magnitude.Length)) : 1f;

        float[] pattern = MessagePattern(backend, magnitude, frames, row);
        int band = Config.MessageBandSize;
        // relu(carrier - pattern · scale): the pattern is non-negative and occupies the lowest `band` rows only.
        for (int r = 0; r < band; r++)
            for (int t = 0; t < frames; t++)
                magnitude[r * frames + t] = MathF.Max(magnitude[r * frames + t] - pattern[r * frames + t] * utteranceScale, 0f);

        float[] marked = Synthesize(magnitude, phase, frames, length);
        float fromTraining = MathF.Sqrt(originalPower / (float)Config.AverageEnergy);
        for (int i = 0; i < marked.Length; i++) marked[i] *= fromTraining;
        if (Config.SampleRate == sampleRate) return marked;

        float[] back = SincResampler.Resample(marked, Config.SampleRate, sampleRate);
        float[] result = new float[pcm.Length];
        Array.Copy(back, result, Math.Min(back.Length, result.Length));   // upstream cuts the surplus of the resampler; a short tail stays silent
        return result;
    }

    /// <inheritdoc/>
    public WatermarkReading Detect(IBackend backend, ReadOnlySpan<float> pcm, int sampleRate)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        if (_messageDecoder is null || _messageLinear is null)
            throw new InvalidOperationException("This SilentCipherModel was loaded without the detector network (dec_m_0).");
        if (pcm.Length == 0) return WatermarkReading.None;

        float[] y = Config.SampleRate == sampleRate ? pcm.ToArray() : SincResampler.Resample(pcm, sampleRate, Config.SampleRate);
        double sum = 0;
        foreach (float v in y) sum += (double)v * v;
        float power = (float)(sum / y.Length);
        if (power == 0f) return WatermarkReading.None;

        float toTraining = MathF.Sqrt((float)Config.AverageEnergy / power);
        int padded = y.Length + (Config.NFft - y.Length % Config.NFft);
        float[] x = new float[padded];
        for (int i = 0; i < y.Length; i++) x[i] = y[i] * toTraining;
        (float[] magnitude, _, int frames) = Analyze(x);

        int[] symbols = ReadSymbols(backend, magnitude, frames);
        int len = Config.MessageLength;
        int repetitions = frames / len;
        if (repetitions == 0) return WatermarkReading.None;

        // scipy.stats.mode per column: the most frequent symbol, the smallest on a tie.
        int[] mode = new int[len];
        int[] counts = new int[Config.MessageDim];
        for (int c = 0; c < len; c++)
        {
            Array.Clear(counts);
            for (int rep = 0; rep < repetitions; rep++) counts[symbols[rep * len + c]]++;
            int best = 0;
            for (int s = 1; s < counts.Length; s++)
                if (counts[s] > counts[best]) best = s;
            mode[c] = best;
        }

        long agree = 0;
        for (int rep = 0; rep < repetitions; rep++)
            for (int c = 0; c < len; c++)
                if (symbols[rep * len + c] == mode[c]) agree++;

        byte[]? payload = SilentCipherMessage.Decode(mode);
        return payload is null ? WatermarkReading.None : new WatermarkReading(true, payload, (double)agree / (repetitions * len));
    }

    /// <summary>Releases the checkpoint files.</summary>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        foreach (PytorchPickleLoader loader in _loaders) loader.Dispose();
        _loaders.Clear();
    }

    /// <summary>The pattern the encoder and carrier decoder make from <paramref name="magnitude"/> <c>[bins, frames]</c> and the repeated message row:
    /// the non-negative <c>[band, frames]</c> block that is subtracted (after the utterance scale) from the lowest rows.</summary>
    internal float[] MessagePattern(IBackend backend, float[] magnitude, int frames, int[] row)
    {
        int band = Config.MessageBandSize, bins = Config.Bins, tile = TileFor(backend);
        using Tensor carrier = new(new TensorShape(1, 1, bins, frames), DType.F32);
        magnitude.AsSpan(0, bins * frames).CopyTo(carrier.AsSpan<float>());

        using Tensor encoded = _encoder!.Forward(backend, carrier, tile);
        using Tensor merged = new(new TensorShape(1, 3 * 32, bins, frames), DType.F32);
        Span<float> m = merged.AsSpan<float>();
        int plane = bins * frames;
        encoded.AsReadOnlySpan<float>().CopyTo(m);   // channels 0..31: the encoded carrier
        for (int ch = 0; ch < 32; ch++)
        {
            carrier.AsReadOnlySpan<float>().CopyTo(m.Slice((32 + ch) * plane, plane));   // channels 32..63: the carrier itself
            // Channels 64..95: Linear(one-hot symbol) on the lowest `band` rows, zero above (the upstream pads the transformed message with zeros).
            Span<float> msg = m.Slice((64 + ch) * plane, plane);
            for (int r = 0; r < band; r++)
                for (int t = 0; t < frames; t++)
                    msg[r * frames + t] = _encoderLinear![r * Config.MessageDim + SilentCipherMessage.SymbolAt(row, t)] + _encoderLinearBias![r];
        }

        using Tensor decoded = _carrierDecoder!.Forward(backend, merged, tile);   // [1, 1, bins, frames], the last layer's norm included
        ReadOnlySpan<float> h = decoded.AsReadOnlySpan<float>();
        float[] pattern = new float[band * frames];
        float sdrScale = (float)Math.Pow(10.0, Config.MessageSdr / 20.0);
        for (int t = 0; t < frames; t++)
        {
            // |h| in the lowest rows and 0 above them; then h / sqrt(mean over ALL bins of h²) / 10^(sdr/20).
            double squares = 0;
            for (int r = 0; r < band; r++) squares += (double)h[r * frames + t] * h[r * frames + t];
            float rms = MathF.Sqrt((float)(squares / bins));
            for (int r = 0; r < band; r++)
                pattern[r * frames + t] = MathF.Abs(h[r * frames + t]) / rms / sdrScale;
        }

        return pattern;
    }

    /// <summary>The symbol the message decoder reads at each of <paramref name="frames"/> frames, from the magnitude <c>[bins, frames]</c>.</summary>
    internal int[] ReadSymbols(IBackend backend, float[] magnitude, int frames)
    {
        int band = Config.MessageBandSize, dim = Config.MessageDim;
        using Tensor carrier = new(new TensorShape(1, 1, band, frames), DType.F32);
        magnitude.AsSpan(0, band * frames).CopyTo(carrier.AsSpan<float>());

        using Tensor h = _messageDecoder!.Forward(backend, carrier, TileFor(backend));   // [1, dim, band, frames]
        ReadOnlySpan<float> hs = h.AsReadOnlySpan<float>();
        int[] symbols = new int[frames];
        for (int t = 0; t < frames; t++)
        {
            int best = 0;
            float bestValue = float.NegativeInfinity;
            for (int s = 0; s < dim; s++)
            {
                float acc = _messageLinearBias;
                for (int r = 0; r < band; r++) acc += _messageLinear![r] * hs[(s * band + r) * frames + t];
                if (acc > bestValue) { bestValue = acc; best = s; }
            }

            symbols[t] = best;
        }

        return symbols;
    }

    /// <summary><c>torch.stft(x, 4096, 2048, 4096, hann)</c> of a clip already padded to a whole number of windows: magnitude and phase, both <c>[bins, frames]</c>.</summary>
    internal (float[] Magnitude, float[] Phase, int Frames) Analyze(float[] x)
    {
        int frames = TorchStft.Forward(x, Config.NFft, Config.HopLength, out float[] real, out float[] imag);
        int bins = Config.Bins;
        float[] magnitude = new float[bins * frames], phase = new float[bins * frames];
        for (int t = 0; t < frames; t++)
            for (int b = 0; b < bins; b++)
            {
                float re = real[t * bins + b], im = imag[t * bins + b];
                magnitude[b * frames + t] = MathF.Sqrt(re * re + im * im);
                phase[b * frames + t] = MathF.Atan2(im, re);
            }

        return (magnitude, phase, frames);
    }

    /// <summary><c>torch.istft</c> of magnitude · e^(j·phase), cut back to <paramref name="length"/> samples.</summary>
    internal float[] Synthesize(float[] magnitude, float[] phase, int frames, int length)
    {
        int bins = Config.Bins;
        float[] re = new float[frames * bins], im = new float[frames * bins];
        for (int b = 0; b < bins; b++)
            for (int t = 0; t < frames; t++)
            {
                float m = magnitude[b * frames + t], p = phase[b * frames + t];
                re[t * bins + b] = m * MathF.Cos(p);
                im[t * bins + b] = m * MathF.Sin(p);
            }

        float[] full = IStft.Apply(re, im, frames, Config.NFft, Config.HopLength);
        return full.AsSpan(0, length).ToArray();
    }

    private static IReadOnlyDictionary<string, Tensor> Open(List<PytorchPickleLoader> loaders, string path)
    {
        PytorchPickleLoader loader = new();
        loaders.Add(loader);
        loader.Load(path);
        return loader.GetAllTensors();
    }

    private static unsafe (float[] Weight, float[] Bias) ReadLinear(IReadOnlyDictionary<string, Tensor> w, string prefix, int outFeatures, int inFeatures)
    {
        Tensor weight = w[$"{prefix}.weight"], bias = w[$"{prefix}.bias"];
        Check(weight.Shape.Rank == 2 && weight.Shape[0] == outFeatures && weight.Shape[1] == inFeatures && weight.DType == DType.F32,
            $"'{prefix}.weight' is {weight.Shape}, expected [{outFeatures}, {inFeatures}] F32");
        return (weight.AsReadOnlySpan<float>().ToArray(), bias.AsReadOnlySpan<float>().ToArray());
    }

    private static void Check(bool ok, string what)
    {
        if (!ok) throw new InvalidDataException($"SilentCipher checkpoint does not match its hparams: {what}.");
    }
}
