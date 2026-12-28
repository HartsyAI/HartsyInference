using HartsyInference.Core.Backends;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Diffusion.Utilities;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.LLM.Models.Ming;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.CheckpointConverters.Utils;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.Engine.Features;

/// <summary>The Ming-Image-0.2 text encoder as a diffusion conditioning source: the Ling-mini-2.0 text decoder (with the query tokens and
/// <c>MultiRouter</c>), the bidirectional Qwen2.5-1.5B connector, and the directvlm projection, loaded from the Comfy-Org text-encoder file
/// (<c>thinker.*</c>, <c>connector.*</c>, <c>proj_in</c>, <c>proj_out</c>, <c>proj_directvlm</c>, <c>query_tokens</c>, and the embedded
/// <c>tokenizer_json</c>). Audio is not an input: the encoder takes prompts only, and the upstream audio router is dropped by name in the mapper. The
/// <c>vision.*</c> and <c>linear_proj.*</c> tensors are not loaded: text-to-image does not use them (the reference-image edit milestone does).</summary>
/// <remarks>Streams: <see cref="ConnectorStream"/> <c>[B, 256, 2560]</c> and <see cref="DirectVlmStream"/> <c>[B, L, 3840]</c>. Results are cached per
/// prompt batch in an <see cref="EncodedPromptCache"/> with two slots, one per stream.</remarks>
public sealed class MingTextEncoder : INamedConditioningEncoder, IDisposable
{
    /// <summary>The connector stream name.</summary>
    public const string ConnectorStream = "connector";

    /// <summary>The directvlm stream name.</summary>
    public const string DirectVlmStream = "directvlm";

    private static readonly string[] Streams = [ConnectorStream, DirectVlmStream];
    internal static readonly string[] RequiredInputs =
    [
        "query_tokens", "tokenizer_json", "proj_in.weight", "proj_in.bias", "proj_out.weight", "proj_out.bias",
        "proj_directvlm.0.weight", "proj_directvlm.1.weight", "proj_directvlm.1.bias",
    ];
    private static readonly string[] CompanionSuffixes = [".weight_scale", ".weight_scale_2", ".scale_weight", ".scale_input", ".input_scale",
        ".comfy_quant", ".weight_s_rel", ".weight_s_channel", ".weight_codebook", ".weight_correction"];
    private readonly MingConditioningEncoder _encoder;
    private readonly ILlmTokenizer _tokenizer;
    private readonly CheckpointSource _source;
    private readonly List<Tensor> _owned;
    private readonly EncodedPromptCache _cache = new(Streams.Length);
    private int[]? _lastDirectVlmLengths;
    private int _disposed;

    internal PartialHostAdmission Admission { get; }

    private MingTextEncoder(MingConditioningEncoder encoder, ILlmTokenizer tokenizer, CheckpointSource source, List<Tensor> owned,
        PartialHostAdmission admission)
    {
        _encoder = encoder;
        _tokenizer = tokenizer;
        _source = source;
        _owned = owned;
        Admission = admission;
    }

    /// <inheritdoc/>
    public IReadOnlyList<string> StreamNames => Streams;

    /// <summary>Rows per prompt in the connector stream: the query rows (256).</summary>
    public int ConnectorStreamRows => MingPrompt.QueryRows;

    /// <summary>Width of the connector stream (<c>proj_out</c>'s output, 2560 for Ming-Image).</summary>
    public int ConnectorStreamWidth => _encoder.ConditioningWidth;

    /// <summary>Width of the directvlm stream (<c>proj_directvlm</c>'s output, 3840 for Ming-Image).</summary>
    public int DirectVlmStreamWidth => _encoder.DirectVlmWidth;

    /// <summary>How the Ling encoder file opens: with its quantisation companions as stored, not folded.</summary>
    /// <remarks><see cref="BailingMoeV2CheckpointMapper"/> flattens each 3-D expert stack, decodes its W4A8 layers and attaches its int8 scales, so it
    /// needs the companions as stored. The generic fold runs first on a plain <c>Open</c> and refuses those stacks before the mapper sees them.</remarks>
    public static CheckpointOpenOptions OpenOptions { get; } = new() { FoldQuantCompanions = false };

    /// <summary>Opens the Ming-Image text encoder file at <paramref name="path"/> (a Comfy-Org <c>text_encoders/ming_image_0.2_ling_mini_2.0_*.safetensors</c>).</summary>
    /// <exception cref="FileNotFoundException">The file is missing.</exception>
    /// <exception cref="InvalidDataException">A required tensor is missing.</exception>
    public static MingTextEncoder Load(string path) => LoadAdmitted(path, new(), HostMemoryReading.Read, CancellationToken.None);

    internal static MingTextEncoder LoadAdmitted(string path, MemoryPolicy memory, Func<HostMemoryReading> probe,
        CancellationToken cancel)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);
        cancel.ThrowIfCancellationRequested();
        if (!File.Exists(path)) throw new FileNotFoundException("The Ming-Image text encoder file is missing.", path);
        List<Tensor> owned = [];
        GenericTransformer? textModel = null, connector = null;
        CheckpointSource source = CheckpointSource.Open(path, OpenOptions);
        try
        {
            // Inspect the actual mapped quantization descriptors before the mapper decodes any stacked experts.
            cancel.ThrowIfCancellationRequested();
            PartialHostAdmission admission = MingEncoderMemory.Read(source);
            using MemoryReservation? claim = ReserveHost(admission, memory, probe, cached: false, cancel);
            IReadOnlyDictionary<string, Tensor> w = source.Weights;
            foreach (string key in RequiredInputs)
            {
                if (!w.ContainsKey(key)) throw new InvalidDataException($"Ming-Image text encoder '{Path.GetFileName(path)}' has no '{key}'.");
            }

            Dictionary<string, Tensor> connectorWeights = ConnectorWeights(w);

            // The text decoder: thinker.* mapped to the engine names (W4A8 decoded to int8, expert stacks split), then the headless load.
            TransformerConfig textCfg = BailingMoeV2ConfigFactory.MingImageTextEncoder;
            cancel.ThrowIfCancellationRequested();
            Dictionary<string, Tensor> text = BailingMoeV2CheckpointMapper.Map(w, textCfg, owned);
            cancel.ThrowIfCancellationRequested();
            textModel = GenericTransformer.LoadOwnedHeadless(textCfg, text, "model", includeEmbedding: true);

            // The connector: Qwen2.5-1.5B, int8 ConvRot per layer, loaded headless under connector.*.
            cancel.ThrowIfCancellationRequested();
            TransformerConfig connectorCfg = TransformerConfig.Qwen2_5_1_5B with { Bidirectional = true };
            connector = GenericTransformer.LoadOwnedHeadless(connectorCfg, connectorWeights, "connector", includeEmbedding: false);

            MingConditioningEncoder encoder = new(new MingConditioningWeights(
                textModel, textCfg, connector, connectorCfg,
                HostF32(w, "query_tokens", owned), MingTokens.Real,
                F32(w, "proj_in.weight", owned), F32(w, "proj_in.bias", owned),
                F32(w, "proj_out.weight", owned), F32(w, "proj_out.bias", owned),
                F32(w, "proj_directvlm.0.weight", owned), F32(w, "proj_directvlm.1.weight", owned), F32(w, "proj_directvlm.1.bias", owned)));

            ILlmTokenizer tokenizer = HfTokenizerJson.LoadByteLevelBpe(new MemoryStream(w["tokenizer_json"].AsReadOnlySpan<byte>().ToArray()));
            cancel.ThrowIfCancellationRequested();
            Logs.Info($"[Ming-Image] text encoder {Path.GetFileName(path)}: BailingMoeV2 {textCfg.NumLayers} layers, connector Qwen2.5-1.5B (bidirectional).");
            return new MingTextEncoder(encoder, tokenizer, source, owned, admission);
        }
        catch
        {
            // The transformers are disposed here only when they were not handed to an encoder; an encoder owns them once built.
            textModel?.Dispose();
            connector?.Dispose();
            foreach (Tensor t in owned) t.Dispose();
            source.Dispose();
            throw;
        }
    }

    /// <summary>Only the first load allocates the decoded weights. A cached encoder still counts toward a hard limit.</summary>
    internal static MemoryReservation? ReserveHost(PartialHostAdmission admission, MemoryPolicy memory,
        Func<HostMemoryReading> probe, bool cached, CancellationToken cancel)
    {
        cancel.ThrowIfCancellationRequested();
        if (admission.Weights.OwnedBytes == 0) return null;
        MemoryPolicy budget = RecipeMemoryAdmission.RecipeBudget(memory);
        MemoryReservation? claim = admission.Reserve(cached ? default : probe(), budget, cancel, cached);
        try
        {
            claim?.RecheckHost(probe, cancel);
            cancel.ThrowIfCancellationRequested();
            return claim;
        }
        catch
        {
            claim?.Dispose();
            throw;
        }
    }

    /// <inheritdoc/>
    public NamedConditioning Encode(IBackend backend, IReadOnlyList<string> prompts)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(prompts);
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        if (prompts.Count == 0) throw new ArgumentException("Encode needs at least one prompt.", nameof(prompts));

        int[][] ids = new int[prompts.Count][];
        for (int i = 0; i < prompts.Count; i++)
        {
            ids[i] = MingPrompt.Build(_tokenizer, prompts[i] ?? throw new ArgumentException("A prompt is null.", nameof(prompts)));
        }
        int discriminator = prompts.Count;
        int[] keyIds = KeyOf(ids);
        // One source for the lengths: the encoder's DirectVlmLengths. A cache hit has the same ids, so the lengths of the last store are its lengths.
        if (_cache.TryGet(0, keyIds, discriminator, out Tensor? connector) && _cache.TryGet(1, keyIds, discriminator, out Tensor? directvlm)
            && _lastDirectVlmLengths is not null)
            return Result(connector!, directvlm!, _lastDirectVlmLengths);

        MingConditioningStreams streams = _encoder.Encode(backend, ids);
        _cache.Store(0, keyIds, discriminator, streams.Connector);
        _cache.Store(1, keyIds, discriminator, streams.DirectVlm);
        _lastDirectVlmLengths = streams.DirectVlmLengths;
        return Result(streams.Connector, streams.DirectVlm, streams.DirectVlmLengths);
    }

    /// <summary>True when <paramref name="prompt"/> is the last prompt encoded here, so <see cref="Encode"/> returns its cached
    /// streams without running the encoder. A caller can skip staging the encoder's device weights when this is true.</summary>
    public bool IsCached(string prompt)
    {
        ArgumentNullException.ThrowIfNull(prompt);
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        int[] keyIds = KeyOf([MingPrompt.Build(_tokenizer, prompt)]);
        return _cache.TryGet(0, keyIds, 1, out _) && _cache.TryGet(1, keyIds, 1, out _) && _lastDirectVlmLengths is not null;
    }

    /// <summary>The cache key of a batch: the ids of every prompt, each followed by a separator.</summary>
    private static int[] KeyOf(int[][] ids)
    {
        List<int> key = [];
        foreach (int[] prompt in ids)
        {
            key.AddRange(prompt);
            key.Add(-1);   // a separator, so two batches with the same ids in another split do not share a key
        }
        return [.. key];
    }

    /// <summary>The result of a batch: the connector's length is the query-row count for every prompt.</summary>
    private static NamedConditioning Result(Tensor connector, Tensor directvlm, IReadOnlyList<int> directvlmLengths) =>
        new(new Dictionary<string, Tensor>(StringComparer.Ordinal) { [ConnectorStream] = connector, [DirectVlmStream] = directvlm },
            new Dictionary<string, IReadOnlyList<int>>(StringComparer.Ordinal)
            {
                [ConnectorStream] = Enumerable.Repeat(MingPrompt.QueryRows, directvlmLengths.Count).ToArray(),
                [DirectVlmStream] = directvlmLengths,
            });

    /// <inheritdoc/>
    public IEnumerable<Tensor> EnumerateWeights() => _encoder.EnumerateWeights();

    /// <inheritdoc/>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        _cache.Dispose();
        _encoder.Dispose();
        foreach (Tensor t in _owned) t.Dispose();
        _source.Dispose();
    }

    /// <summary>The <c>connector.*</c> tensors with their int8 companions attached. Refuses a companion left on the connector or on a projector,
    /// which are the tensors no mapper folds: without its scale, such a weight would load silently wrong.</summary>
    /// <exception cref="NotSupportedException">A companion is left; the message names it.</exception>
    internal static Dictionary<string, Tensor> ConnectorWeights(IReadOnlyDictionary<string, Tensor> source)
    {
        Dictionary<string, Tensor> connector = new(StringComparer.Ordinal);
        foreach ((string key, Tensor tensor) in source)
        {
            if (key.StartsWith("connector.", StringComparison.Ordinal)) connector[key] = tensor;
        }
        connector = CheckpointConvertUtils.AttachInt8QuantInfo(connector);
        IEnumerable<string> projectors = source.Keys.Where(key => key.StartsWith("proj_", StringComparison.Ordinal)
            || key.StartsWith("query_tokens", StringComparison.Ordinal));
        foreach (string key in connector.Keys.Concat(projectors))
        {
            if (Array.Exists(CompanionSuffixes, suffix => key.EndsWith(suffix, StringComparison.Ordinal)))
                throw new NotSupportedException($"Ming-Image text encoder: '{key}' is a quantisation companion this loader does not apply "
                    + "(the connector takes int8_tensorwise layers, the projectors no quantisation); refusing it.");
        }
        return connector;
    }

    private static Tensor F32(IReadOnlyDictionary<string, Tensor> w, string key, List<Tensor> owned)
    {
        Tensor source = w[key];
        Tensor f32 = TensorCasts.EnsureF32(source);
        if (!ReferenceEquals(f32, source)) owned.Add(f32);
        return f32;
    }

    private static float[] HostF32(IReadOnlyDictionary<string, Tensor> w, string key, List<Tensor> owned) =>
        F32(w, key, owned).AsReadOnlySpan<float>().ToArray();
}
