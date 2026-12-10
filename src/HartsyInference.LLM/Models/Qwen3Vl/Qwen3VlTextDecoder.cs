using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.Gguf;

namespace HartsyInference.LLM.Models.Qwen3Vl;

/// <summary>A Qwen3-VL dense text model as a chat decoder: a <see cref="GenericTransformer"/> over the checkpoint's language-model
/// weights, its final norm and its head (<c>lm_head</c>, or the embedding when the config ties them).</summary>
/// <remarks>Two key layouts load: transformers' <c>model.language_model.*</c> and a flat <c>model.*</c> repack. Given a device
/// backend, projections keep their stored 16-bit precision where that backend can run them (<see cref="DenseWeightCasts"/>), and GGUF block
/// types stay packed; on the CPU, or with no backend, every tensor is F32. <see cref="Qwen3VlTextLoadOptions"/> re-quantizes the projections
/// through a disk cache and splits the layers over several backends. Converted copies are owned here and released on <see cref="Dispose"/>.</remarks>
public sealed class Qwen3VlTextDecoder : IDisposable
{
    private const string LmHeadKey = "lm_head.weight";
    private static readonly string[] Prefixes = ["model.language_model", "model"];

    /// <summary>Bumped when the converted-weight cache's layout or policy changes.</summary>
    internal const int CacheVersion = 1;

    private readonly GenericTransformer _model;
    private readonly IDisposable? _weightOwner;
    private readonly List<Tensor> _converted;
    private readonly Qwen3VlTextAdapter? _adapter;
    private readonly bool _fromQuantCache;
    private int _disposed;

    private Qwen3VlTextDecoder(Qwen3VlConfig config, GenericTransformer model, IDisposable? weightOwner, List<Tensor> converted,
        Qwen3VlTextAdapter? adapter, LlmPlacement? placement, bool fromQuantCache)
    {
        Config = config;
        _model = model;
        _weightOwner = weightOwner;
        _converted = converted;
        _adapter = adapter;
        Placement = placement;
        _fromQuantCache = fromQuantCache;
    }

    /// <summary>The model's configuration; with an adapter that cuts the vocabulary, its text vocabulary is the cut one.</summary>
    public Qwen3VlConfig Config { get; }

    /// <summary>The layer split the decoder was loaded for, or null for one backend. A <see cref="Qwen3VlDecodeSession"/> runs each stage on its
    /// backend and the head on the last.</summary>
    public LlmPlacement? Placement { get; }

    /// <summary>The text model: embedding, decoder layers, final norm and head.</summary>
    /// <exception cref="ObjectDisposedException">The decoder is disposed.</exception>
    public GenericTransformer Model
    {
        get
        {
            ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
            return _model;
        }
    }

    /// <summary>Opens the text model from a checkpoint directory (its safetensors shards) or one safetensors file.</summary>
    /// <param name="weightsPath">A directory of shards, or a single <c>.safetensors</c> file.</param>
    /// <param name="config">The parsed <c>config.json</c>.</param>
    /// <param name="backend">The backend that will run the decoder (the first stage's, under a split); null or a CPU backend loads every
    /// tensor as F32.</param>
    /// <param name="adapter">An overlay applied at load (vocabulary cut, replaced embedding rows, low-rank deltas); the decoder takes
    /// ownership of it.</param>
    /// <param name="options">Re-quantization, its cache and a layer split; null loads the checkpoint as stored on <paramref name="backend"/>.</param>
    /// <exception cref="InvalidDataException">The checkpoint lacks the embedding, the final norm, or the untied <c>lm_head</c>; or the adapter
    /// names a weight the checkpoint lacks.</exception>
    /// <exception cref="NotSupportedException">A requested block type has no packed kernel on a device stage, or the split mixes CPU and device
    /// stages.</exception>
    public static Qwen3VlTextDecoder Open(string weightsPath, Qwen3VlConfig config, IBackend? backend = null, Qwen3VlTextAdapter? adapter = null,
        Qwen3VlTextLoadOptions? options = null)
    {
        try
        {
            ArgumentNullException.ThrowIfNull(weightsPath);
            IReadOnlyList<string> files = Directory.Exists(weightsPath) ? HfCheckpointDirectory.WeightFiles(weightsPath) : [weightsPath];
            if (options is { Converts: true })
                return OpenConverted(files, weightsPath, config, backend, adapter, options);
            CheckpointSource source = CheckpointSource.OpenShards(files);
            return Build(source.Weights, source, config, backend, weightsPath, adapter, options);
        }
        catch
        {
            adapter?.Dispose();
            throw;
        }
    }

    /// <summary>Builds the text model from weights already in memory; <paramref name="weightOwner"/> and <paramref name="adapter"/>, when given,
    /// are disposed with the decoder (or on failure). <paramref name="options"/> may carry a split; a block type needs <see cref="Open"/>.</summary>
    public static Qwen3VlTextDecoder FromWeights(IReadOnlyDictionary<string, Tensor> weights, Qwen3VlConfig config, IBackend? backend = null,
        IDisposable? weightOwner = null, Qwen3VlTextAdapter? adapter = null, Qwen3VlTextLoadOptions? options = null)
    {
        if (options is { Converts: true })
        {
            adapter?.Dispose();
            weightOwner?.Dispose();
            throw new ArgumentException("Re-quantizing reads the checkpoint through its cache; open it with Qwen3VlTextDecoder.Open.", nameof(options));
        }
        return Build(weights, weightOwner, config, backend, "the given weights", adapter, options);
    }

    /// <summary>Makes the weights resident on their devices: every weight on a single device backend, or each stage's weights on its backend up to
    /// that device's free memory less a 2 GiB reserve (what does not fit is uploaded when an op reads it). Nothing on the CPU. A load through the quant
    /// cache then advises away the cache's file pages under the resident weights (<see cref="EngineKnobs.DropResidentFilePages"/>).</summary>
    public void PreloadWeights(IBackend backend)
    {
        ArgumentNullException.ThrowIfNull(backend);
        GenericTransformer model = Model;
        if (Placement is { IsSingle: false } placement)
        {
            StagedWeightPreload.Preload(model, placement, dropFilePages: _fromQuantCache);
            return;
        }
        if (backend is CpuBackend) return;
        backend.PreloadWeightGroups(model.EnumerateWeightGroups(includeRedundantSplits: false));
        if (EngineKnobs.DropResidentFilePages.Value ?? _fromQuantCache)
            StagedWeightPreload.TryReleaseResidentFilePages(model, backend, 0, model.LayerCount, true, true, "decoder");
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        _model.Dispose();
        foreach (Tensor t in _converted) t.Dispose();
        _adapter?.Dispose();
        _weightOwner?.Dispose();
    }

    /// <summary>The cache route: every text weight read through <see cref="HfQuantCheckpoint"/>, the projections and head at the requested block
    /// types written once to a GGUF cache one tensor at a time and mapped back; everything else borrowed from the mapped shards.</summary>
    private static Qwen3VlTextDecoder OpenConverted(IReadOnlyList<string> files, string origin, Qwen3VlConfig config, IBackend? backend,
        Qwen3VlTextAdapter? adapter, Qwen3VlTextLoadOptions options)
    {
        ArgumentNullException.ThrowIfNull(config);
        IReadOnlyList<IBackend> stages = StageBackends(backend, options.Placement);
        bool device = stages.Count > 0 && stages[0] is not CpuBackend;
        foreach (DType requested in new[] { options.ProjectionPrecision, options.HeadPrecision }.OfType<DType>())
        {
            if (!requested.IsQuantized)
                throw new ArgumentException($"{requested.Name} is not a GGUF block type; leave the precision unset to keep the stored dtype.", nameof(options));
            IBackend? missing = device ? stages.FirstOrDefault(b => !b.SupportsResidentQuant(requested)) : null;
            if (missing is not null)
                throw new NotSupportedException($"{missing.Capabilities.Name} has no packed {requested.Name} kernel; choose another precision.");
        }
        string directory = Directory.Exists(origin) ? origin : Path.GetDirectoryName(Path.GetFullPath(origin))!;
        string projection = options.ProjectionPrecision?.Name.ToLowerInvariant() ?? "native";
        string head = options.HeadPrecision?.Name.ToLowerInvariant() ?? "native";
        string cachePath = options.QuantCachePath ?? DefaultCachePath(directory, $"qwen3-vl-text-{projection}-head-{head}-v{CacheVersion}.gguf");
        Dictionary<string, object> identity = new(StringComparer.Ordinal)
        {
            ["hartsy.qwen3_vl.cache_version"] = CacheVersion,
            ["hartsy.qwen3_vl.projection_precision"] = projection,
            ["hartsy.qwen3_vl.head_precision"] = head,
        };
        HfQuantCheckpoint checkpoint = HfQuantCheckpoint.OpenFiles(files);
        IReadOnlyDictionary<string, Tensor> weights;
        IDisposable owner;
        try
        {
            string prefix = Prefixes.FirstOrDefault(p => checkpoint.Weights.ContainsKey($"{p}.embed_tokens.weight"))
                ?? throw new InvalidDataException($"'{origin}' holds no Qwen3-VL text embedding (model.language_model.embed_tokens.weight).");
            bool Include(string key) => IsTextKey(key, prefix);
            // Produce would dequantize such a weight and re-encode it without its scales; only plain float checkpoints convert here.
            HfQuantWeight? stored = checkpoint.Weights.Values.FirstOrDefault(w => Include(w.Name) && w.Storage != HfWeightStorage.Plain);
            if (stored is not null)
                throw new NotSupportedException($"'{stored.Name}' is stored as {stored.Storage}; re-quantizing reads a plain float (BF16, F16, F32) "
                    + "checkpoint only. Load the unquantized release, or leave the precisions unset.");
            DType Target(HfQuantWeight w)
            {
                DType? requested = w.Name == LmHeadKey ? options.HeadPrecision
                    : IsProjection(w.Name, w.Shape.Rank, prefix) ? options.ProjectionPrecision : null;
                // A plain weight only: an already-quantized checkpoint is not what this route converts.
                bool fits = requested is { } r && w.Storage == HfWeightStorage.Plain && w.Shape.Rank == 2 && w.Shape[1] % r.BlockElementCount == 0;
                return fits ? requested!.Value : w.StoredDType;
            }
            (weights, owner) = HfQuantWeightCache.Load(checkpoint, Target, cachePath, "qwen3_vl", "[Qwen3-VL]", identity, Include,
                GgufQuantCache.ParallelProduceAhead);
        }
        catch
        {
            checkpoint.Dispose();
            throw;
        }
        return Build(weights, owner, config, backend, origin, adapter, options, fromQuantCache: true);
    }

    private static Qwen3VlTextDecoder Build(IReadOnlyDictionary<string, Tensor> weights, IDisposable? weightOwner, Qwen3VlConfig config,
        IBackend? backend, string origin, Qwen3VlTextAdapter? adapter, Qwen3VlTextLoadOptions? options, bool fromQuantCache = false)
    {
        List<Tensor> converted = [];
        GenericTransformer? model = null;
        try
        {
            ArgumentNullException.ThrowIfNull(config);
            LlmPlacement? placement = options?.Placement;
            placement?.RequireCovers(config.Text.NumLayers, nameof(options));
            if (placement is { IsSingle: true } && backend is not null && !ReferenceEquals(placement.Stages[0].Backend, backend))
                throw new ArgumentException("A one-stage placement must name the decoder's own backend; leave the placement unset instead.", nameof(options));
            IReadOnlyList<IBackend> stages = StageBackends(backend, placement);
            string prefix = Prefixes.FirstOrDefault(p => weights.ContainsKey($"{p}.embed_tokens.weight"))
                ?? throw new InvalidDataException($"'{origin}' holds no Qwen3-VL text embedding (model.language_model.embed_tokens.weight).");
            if (!weights.ContainsKey($"{prefix}.norm.weight"))
                throw new InvalidDataException($"'{origin}' holds no final norm ({prefix}.norm.weight): it is a truncated text-encoder build, not a chat model.");
            if (!config.Text.TieWordEmbeddings && !weights.ContainsKey(LmHeadKey))
                throw new InvalidDataException($"'{origin}' holds no {LmHeadKey}, and the config does not tie the head to the embedding.");
            if (adapter is not null)
            {
                config = adapter.Apply(config);
                string[] missing = [.. adapter.Deltas.Keys.Where(k => !weights.ContainsKey(FullKey(k, prefix)))];
                if (missing.Length > 0)
                    throw new InvalidDataException(
                        $"The adapter carries deltas for weights '{origin}' does not hold: {string.Join(", ", missing.Take(5))}.");
            }

            bool device = stages.Count > 0 && stages[0] is not CpuBackend;
            // A 16-bit weight must suit every stage: one stage without BF16 makes the 16-bit weights F16 for all.
            IBackend? storeBackend = stages.FirstOrDefault(b => !b.Capabilities.SupportsBF16) ?? (stages.Count > 0 ? stages[0] : null);
            string embedKey = $"{prefix}.embed_tokens.weight";
            Dictionary<string, Tensor> w = new(StringComparer.Ordinal);
            foreach (KeyValuePair<string, Tensor> kv in weights)
            {
                if (!IsTextKey(kv.Key, prefix)) continue;
                Tensor source = adapter?.Reshape(kv.Value, kv.Key == embedKey, kv.Key == LmHeadKey, config.Text.HiddenSize, converted) ?? kv.Value;
                Tensor stored = Store(kv.Key, source, prefix, storeBackend, stages, device);
                if (!ReferenceEquals(stored, source)) converted.Add(stored);
                // The delta hangs off the stored weight, so the cast above cannot drop it.
                w[kv.Key] = adapter?.Attach(RelativeKey(kv.Key, prefix), stored, converted) ?? stored;
            }
            model = new GenericTransformer(config.Text);
            model.LoadWeights(w, prefix, LmHeadKey);
            return new Qwen3VlTextDecoder(config, model, weightOwner, converted, adapter, placement is { IsSingle: false } ? placement : null,
                fromQuantCache);
        }
        catch
        {
            model?.Dispose();
            foreach (Tensor t in converted) t.Dispose();
            adapter?.Dispose();
            weightOwner?.Dispose();
            throw;
        }
    }

    /// <summary>The backends the weights must run on: each stage's, or <paramref name="backend"/> alone (none for a host load). A split may not mix
    /// the CPU with devices: a weight a device keeps packed has no CPU GEMM.</summary>
    private static IReadOnlyList<IBackend> StageBackends(IBackend? backend, LlmPlacement? placement)
    {
        if (placement is null || placement.IsSingle)
            return placement is null ? (backend is null ? [] : [backend]) : [placement.Stages[0].Backend];
        IBackend[] stages = [.. placement.Stages.Select(s => s.Backend).Distinct()];
        if (stages.Any(b => b is CpuBackend) && !stages.All(b => b is CpuBackend))
            throw new NotSupportedException("A Qwen3-VL layer split must be all CPU or all device stages.");
        return stages;
    }

    /// <summary>The cache beside the checkpoint (<c>_gguf-cache</c> in its folder, the repository convention). A folder that cannot be written refuses
    /// rather than falling back to the home directory, where a cache of tens of gigabytes would land unasked.</summary>
    private static string DefaultCachePath(string directory, string fileName)
    {
        string path = GgufQuantCache.DefaultPath(directory, fileName);
        string beside = Path.Combine(Path.GetFullPath(directory), "_gguf-cache");
        if (!Path.GetFullPath(path).StartsWith(beside, StringComparison.Ordinal))
            throw new InvalidOperationException($"'{directory}' cannot hold the converted-weight cache ({beside} is not writable, or the folder is a "
                + "Hugging Face snapshot); pass QuantCachePath to choose where it goes.");
        return path;
    }

    private static bool IsTextKey(string key, string prefix) =>
        // The flat layout's model.* also holds a vision tower in some repacks; it is not this decoder's.
        key == LmHeadKey || (key.StartsWith(prefix + ".", StringComparison.Ordinal) && !key.StartsWith("model.visual.", StringComparison.Ordinal));

    private static bool IsProjection(string key, int rank, string prefix) =>
        rank == 2 && key.StartsWith(prefix + ".layers.", StringComparison.Ordinal)
        && (key.Contains(".self_attn.", StringComparison.Ordinal) || key.Contains(".mlp.", StringComparison.Ordinal));

    private static string FullKey(string relative, string prefix) => relative == LmHeadKey ? LmHeadKey : $"{prefix}.{relative}";

    private static string RelativeKey(string key, string prefix) => key == LmHeadKey ? LmHeadKey : key[(prefix.Length + 1)..];

    /// <summary>The storage one tensor keeps. Block projections and <c>lm_head</c> follow <see cref="DenseWeightCasts"/> on a device, and a GGUF
    /// block type or an int8_tensorwise weight stays packed where every stage has its kernel and is widened to 16 bits otherwise; on the CPU a packed weight is widened to F32. Everything else
    /// (embedding, norms) is F32.</summary>
    private static Tensor Store(string key, Tensor t, string prefix, IBackend? backend, IReadOnlyList<IBackend> stages, bool device)
    {
        bool projection = key == LmHeadKey ? t.Shape.Rank == 2 : IsProjection(key, t.Shape.Rank, prefix);
        if (t.DType.IsQuantized)
        {
            if (!projection)
                throw new NotSupportedException($"'{key}' is {t.DType}; only the projections and the head may be block-quantized.");
            if (!device) return GgufDequantizer.Dequantize(t, DType.F32);
            return stages.All(b => b.SupportsResidentQuant(t)) ? t : GgufDequantizer.Dequantize(t, DType.F16);
        }
        if (t.DType == DType.F8E4M3 || t.DType == DType.F8E5M2)
            throw new NotSupportedException($"'{key}' is {t.DType.Name}; an FP8 checkpoint's scales are not read here. Load a BF16 release.");
        if (t.QuantInfo is { Format: "int8_tensorwise", RowScale: not null })
        {
            // ComfyUI's INT8 build: a projection stays packed where every stage runs it resident; the embedding is gathered on the host.
            if (!projection || !device) return ProjectionOps.EnsureF32(t);
            if (stages.All(b => b.SupportsResidentQuant(t))) return t;
            Tensor bf16 = Int8ConvRotCodec.DequantToBf16(t, t.QuantInfo.RowScale, t.QuantInfo.ConvRotGroupSize, t.QuantInfo.ReferenceRounding);
            Tensor stored = DenseWeightCasts.ForBackend(bf16, backend, key);
            if (!ReferenceEquals(stored, bf16)) bf16.Dispose();
            return stored;
        }
        if (t.QuantInfo is not null)
            throw new NotSupportedException($"'{key}' carries {t.QuantInfo.Format} scales; Qwen3-VL loads float, int8_tensorwise or GGUF block weights only.");
        return projection && device ? DenseWeightCasts.ForBackend(t, backend, key) : TensorCasts.EnsureF32(t);
    }
}
