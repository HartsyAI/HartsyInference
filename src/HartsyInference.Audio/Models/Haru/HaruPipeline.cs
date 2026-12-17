using HartsyInference.Audio.Models.VibeVoice;
using HartsyInference.Audio.Models.Whisper;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.Gguf;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.Audio.Models.Haru;

/// <summary>Haru-4B loaded and resident on a backend: the language model, the MeanFlow head and the codec, with the weights held at a
/// chosen <see cref="HaruPrecision"/>. It serves one conversation at a time (<see cref="OpenSession"/>), because the language model's
/// recurrent state and attention cache belong to the conversation.</summary>
public sealed class HaruPipeline : IDisposable
{
    /// <summary>Positions the model is loaded for unless the caller says otherwise: about 13 minutes of conversation and the prompt.</summary>
    public const int DefaultCapacity = 6000;

    private readonly HaruConfig _config;
    private readonly HaruLm _lm;
    private readonly HaruMeanFlowHead _head;
    private readonly HaruCodecSession _codec;
    private readonly VibeVoiceAcousticTokenizerModel _codecModel;
    private readonly HaruTextCodec _text;
    private readonly IBackend _backend;
    private readonly IDisposable _weightsOwner;
    private int _active;
    private int _disposed;
    private int _streamWarned;
    private IDisposable? _expertOffload;

    private HaruPipeline(HaruConfig config, HaruLm lm, HaruMeanFlowHead head, HaruCodecSession codec, VibeVoiceAcousticTokenizerModel codecModel,
        HaruTextCodec text, IBackend backend, IDisposable weightsOwner)
    {
        _config = config;
        _lm = lm;
        _head = head;
        _codec = codec;
        _codecModel = codecModel;
        _text = text;
        _backend = backend;
        _weightsOwner = weightsOwner;
    }

    /// <summary>Sample rate of both audio streams: 24 kHz.</summary>
    public int SampleRate => _config.SampleRate;

    /// <summary>Samples in one frame of either stream: 3200, 133 ms.</summary>
    public int FrameSamples => _config.FrameSamples;

    /// <summary>Positions the model is loaded for.</summary>
    public int Capacity => _lm.Capacity;

    /// <summary>Loads Haru-4B from the three files of the release. A <paramref name="precision"/> other than native converts the language
    /// model's matrices once into the cache at <paramref name="cachePath"/>. The weights are made resident on <paramref name="backend"/>
    /// where they fit.</summary>
    public static HaruPipeline Load(IBackend backend, string configPath, string tokenizerPath, string weightsPath, HaruPrecision precision,
        string cachePath, int capacity = DefaultCapacity)
    {
        ArgumentNullException.ThrowIfNull(backend);
        HaruConfig config = HaruConfig.FromJson(File.ReadAllText(configPath));
        HfQuantCheckpoint checkpoint = HfQuantCheckpoint.OpenFiles([weightsPath]);
        HaruTextCodec text;
        IReadOnlyDictionary<string, Tensor> weights;
        IDisposable owner;
        try
        {
            RefuseUnreadableWeights(backend, checkpoint, precision);
            using (FileStream json = File.OpenRead(tokenizerPath))
            {
                text = HaruTextCodec.From(HaruTokenizer.Load(json, config));
            }
            (weights, owner) = HaruWeights.Load(checkpoint, precision, cachePath);
        }
        catch
        {
            checkpoint.Dispose();
            throw;
        }
        try
        {
            return Build(backend, config, text, weights, owner, capacity);
        }
        catch
        {
            owner.Dispose();
            throw;
        }
    }

    /// <summary>Refuses a precision whose quantized matrices <paramref name="backend"/> cannot multiply by, before a cache of them is written
    /// (several GB) and the first step fails on the first weight.</summary>
    private static void RefuseUnreadableWeights(IBackend backend, HfQuantCheckpoint checkpoint, HaruPrecision precision)
    {
        foreach (DType dtype in checkpoint.Weights.Values.Select(w => HaruWeights.TargetDType(w, precision)).Distinct())
        {
            if (dtype.IsQuantized && !backend.Capabilities.SupportsQuantizedType(dtype))
            {
                throw new NotSupportedException($"Haru at {precision} keeps matrices in {dtype.Name}, which {backend.Capabilities.Name} cannot "
                    + "multiply by. Use the native (BF16) precision on this device, or a GPU backend.");
            }
        }
    }

    /// <summary>Loads Haru-122B from its GGUF release: the trunk from <paramref name="ggufPath"/> (the first part of the split file), the head,
    /// projectors and codec from <paramref name="speechFiles"/> (the audio file and <c>codec.safetensors</c>). The trunk keeps the GGUF's
    /// quantization, the experts packed and mapped from the file. <paramref name="dequantizeToF32"/> expands it for a backend that cannot
    /// multiply by quantized weights, which only a small checkpoint can afford.</summary>
    /// <param name="tokenizerPath">A <c>tokenizer.json</c> for a GGUF that carries no vocabulary of its own; ignored when it does.</param>
    /// <param name="attachExpertOffload">Gives the routed experts to something that owns where they live (a device cache): called once the dense
    /// weights are resident, with the trunk, and the pipeline disposes what it returns before the trunk. When null the experts are made
    /// resident with everything else, where they fit.</param>
    public static HaruPipeline LoadGguf(IBackend backend, string configPath, string? tokenizerPath, string ggufPath, IReadOnlyList<string> speechFiles,
        int capacity = DefaultCapacity, bool dequantizeToF32 = false, Func<IExpertOffloadTarget, IDisposable>? attachExpertOffload = null)
    {
        ArgumentNullException.ThrowIfNull(backend);
        HaruConfig config = HaruConfig.FromJson(File.ReadAllText(configPath));
        HaruGgufCheckpoint checkpoint = HaruGgufCheckpoint.Open(ggufPath, speechFiles, Math.Min(capacity, config.Lm.MaxPositionEmbeddings), dequantizeToF32);
        try
        {
            HaruTextCodec text = HaruTextCodec.From(TrunkTokenizer(checkpoint.Metadata, config, tokenizerPath));
            return Build(backend, config, text, checkpoint.Speech, checkpoint, new HaruLm(config, checkpoint.Speech, checkpoint.TakeTrunk(), capacity),
                attachExpertOffload);
        }
        catch
        {
            checkpoint.Dispose();
            throw;
        }
    }

    /// <summary>The GGUF's own vocabulary when it has one (a release's file holds the speech control tokens at the ids its config names), else the
    /// <c>tokenizer.json</c> given, else an error that says what is missing.</summary>
    private static GgufTokenizer TrunkTokenizer(GgufMetadata metadata, HaruConfig config, string? tokenizerPath)
    {
        if (metadata.GetStringArray("tokenizer.ggml.tokens") is not null)
        {
            return HaruTokenizer.FromGguf(metadata, config);
        }
        if (string.IsNullOrEmpty(tokenizerPath))
        {
            throw new InvalidDataException("The GGUF carries no tokenizer (tokenizer.ggml.tokens) and no tokenizer.json was given.");
        }
        using FileStream json = File.OpenRead(tokenizerPath);
        return HaruTokenizer.Load(json, config);
    }

    /// <summary>Builds the pipeline over already-mapped weights, which <paramref name="owner"/> keeps alive; the text codec stands in for a
    /// tokenizer file.</summary>
    internal static HaruPipeline Build(IBackend backend, HaruConfig config, HaruTextCodec text, IReadOnlyDictionary<string, Tensor> weights,
        IDisposable owner, int capacity) => Build(backend, config, text, weights, owner, new HaruLm(config, weights, capacity), null);

    /// <summary>Builds the pipeline around <paramref name="lm"/>, which it disposes with itself or when the build fails.</summary>
    private static HaruPipeline Build(IBackend backend, HaruConfig config, HaruTextCodec text, IReadOnlyDictionary<string, Tensor> weights,
        IDisposable owner, HaruLm lm, Func<IExpertOffloadTarget, IDisposable>? attachExpertOffload)
    {
        HaruMeanFlowHead? head = null;
        HaruCodecSession? codec = null;
        try
        {
            head = new HaruMeanFlowHead(config.Head);
            head.LoadWeights(weights);
            VibeVoiceAcousticTokenizerModel codecModel = HaruCodec.Create(config.Codec, weights, keepStoredWeight: backend.Device.IsCuda);
            codec = new HaruCodecSession(codecModel, backend, config.LatentDim, config.Codec.FixStd);
            HaruPipeline pipeline = new(config, lm, head, codec, codecModel, text, backend, owner);
            pipeline.Preload(expertsOffloaded: attachExpertOffload is not null);
            if (attachExpertOffload is not null)
            {
                pipeline._expertOffload = attachExpertOffload(lm.Trunk);
            }
            Logs.Info($"[Audio][Haru] Loaded: {config.Lm.NumLayers}-layer Qwen3.5 trunk, {config.FrameRate:0.#} Hz frames, capacity {lm.Capacity} positions.");
            return pipeline;
        }
        catch
        {
            // The weights owner stays with the caller (Load disposes it); the parts made here do not outlive a failed build.
            codec?.Dispose();
            head?.Dispose();
            lm.Dispose();
            throw;
        }
    }

    /// <summary>A voice reference (mono, 24 kHz) as the model is prompted with it: silence trimmed, the last three minutes kept.</summary>
    public static float[] PrepareReference(ReadOnlySpan<float> pcm24k) => HaruAudio.PrepareReference(pcm24k, 24000);

    /// <summary>A diagnostic that runs the language model alone: <paramref name="prompt"/> as a plain chat turn (the special literals parsed, no audio
    /// on either stream), then up to <paramref name="maxTokens"/> tokens taken greedily from the full vocabulary, stopping at the turn's end. It
    /// shows whether the trunk, its weights and its tokenizer work before any speech is involved. Not while a conversation is open.</summary>
    /// <returns>The generated tokens and their text.</returns>
    public (int[] Tokens, string Text) GenerateText(string prompt, int maxTokens)
    {
        ArgumentException.ThrowIfNullOrEmpty(prompt);
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        if (Interlocked.CompareExchange(ref _active, 1, 0) != 0)
        {
            throw new InvalidOperationException("A Haru conversation is already open on this model; dispose it first.");
        }
        try
        {
            _lm.Reset();
            int[] ids = _text.Encode(prompt);
            if (ids.Length + maxTokens + 1 > _lm.Capacity)
            {
                throw new ArgumentException($"The prompt and {maxTokens} tokens do not fit the {_lm.Capacity} positions this model was loaded for.", nameof(prompt));
            }
            int turnEnd = _text.Encode(HaruTokenizer.TurnEndLiteral) is [int single] ? single : -1;
            List<int> tokens = [];
            int[] next = ids;
            for (int step = 0; step <= maxTokens; step++)
            {
                using Tensor embeds = _lm.Embed(_backend, next, [], [], [], []);
                using Tensor hidden = _lm.Forward(_backend, embeds, next.Length);
                using Tensor logits = _lm.Logits(_backend, hidden, 1);
                ReadOnlySpan<float> row = logits.AsReadOnlySpan<float>()[.._lm.VocabSize];
                int best = 0;
                for (int t = 1; t < row.Length; t++)
                {
                    if (row[t] > row[best])
                    {
                        best = t;
                    }
                }
                if (step == maxTokens || best == turnEnd)
                {
                    break;
                }
                tokens.Add(best);
                next = [best];
            }
            return ([.. tokens], _text.Decode(tokens));
        }
        finally
        {
            Volatile.Write(ref _active, 0);
        }
    }

    /// <summary>Starts a conversation. Only one may be open: dispose the session before opening the next.</summary>
    public HaruDuplexSession OpenSession(HaruDuplexOptions options) => OpenSession(options, null);

    internal HaruDuplexSession OpenSession(HaruDuplexOptions options, IHaruNoise? noise)
    {
        ArgumentNullException.ThrowIfNull(options);
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        if (Interlocked.CompareExchange(ref _active, 1, 0) != 0)
        {
            throw new InvalidOperationException("A Haru conversation is already open on this model; dispose it first.");
        }
        try
        {
            return new HaruDuplexSession(_config, _lm, _head, _codec, _text, _backend, options, noise, () => Volatile.Write(ref _active, 0));
        }
        catch
        {
            Volatile.Write(ref _active, 0);
            throw;
        }
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
        {
            return;
        }
        _codec.Dispose();
        _head.Dispose();
        _expertOffload?.Dispose();
        _lm.Dispose();
        _weightsOwner.Dispose();
    }

    /// <summary>Largest total of dense weights an expert offload tolerates off the device (a table read by row, small tensors a backend leaves
    /// on the host); more than this means the card cannot hold the dense part and every step would stream it.</summary>
    private const long OffloadHostWeightToleranceBytes = 256L << 20;

    /// <summary>Keeps every weight resident where it fits; a card that cannot hold them all streams the rest per use. When an expert offload owns
    /// the routed experts they are left out, and the dense weights must then fit: without them on the device every step would stream them
    /// from the host, so a card that cannot hold them is refused.</summary>
    private void Preload(bool expertsOffloaded)
    {
        if (!expertsOffloaded)
        {
            List<Tensor> all = [.. _lm.Trunk.EnumerateWeights(), .. _lm.EnumerateWeights(), .. _head.EnumerateWeights(), .. _codecModel.EnumerateWeights()];
            WhisperOps.PreloadOrStream(_backend, [.. all], "Haru", ref _streamWarned);
            return;
        }
        Tensor[] dense =
        [
            .. _lm.Trunk.EnumerateWeightGroups(includeExperts: false).SelectMany(static g => g),
            .. _lm.EnumerateWeights(), .. _head.EnumerateWeights(), .. _codecModel.EnumerateWeights(),
        ];
        long denseBytes = dense.Sum(static t => t.DType.ComputeByteCount(t.ElementCount));
        try
        {
            _backend.PreloadWeights(dense);
        }
        catch (OutOfVramException ex)
        {
            throw new InvalidOperationException($"The dense weights ({ByteFormat.Mb(denseBytes)}) do not fit on {_backend.Capabilities.Name}: {ex.Message}", ex);
        }
        long hostBytes = dense.Where(t => !_backend.IsWeightResident(t)).Sum(static t => t.DType.ComputeByteCount(t.ElementCount));
        if (hostBytes > OffloadHostWeightToleranceBytes)
        {
            throw new InvalidOperationException($"{ByteFormat.Mb(hostBytes)} of the {ByteFormat.Mb(denseBytes)} of dense weights did not become resident on "
                + $"{_backend.Capabilities.Name}; they would stream from the host on every step.");
        }
        Logs.Info($"[Audio][Haru] Dense weights resident: {ByteFormat.Mb(denseBytes - hostBytes)} on the device, {ByteFormat.Mb(hostBytes)} read from the host.");
    }
}
