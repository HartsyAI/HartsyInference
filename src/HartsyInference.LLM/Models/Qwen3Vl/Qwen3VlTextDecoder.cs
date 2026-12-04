using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.Checkpoints;

namespace HartsyInference.LLM.Models.Qwen3Vl;

/// <summary>A Qwen3-VL dense text model as a chat decoder: a <see cref="GenericTransformer"/> over the checkpoint's language-model
/// weights, its final norm and its head (<c>lm_head</c>, or the embedding when the config ties them).</summary>
/// <remarks>Two key layouts load: transformers' <c>model.language_model.*</c> and a flat <c>model.*</c> repack. Given a device
/// backend, projections keep their stored 16-bit precision where that backend can run them (<see cref="DenseWeightCasts"/>);
/// on the CPU, or with no backend, every tensor is F32. Converted copies are owned here and released on <see cref="Dispose"/>.</remarks>
public sealed class Qwen3VlTextDecoder : IDisposable
{
    private const string LmHeadKey = "lm_head.weight";
    private static readonly string[] Prefixes = ["model.language_model", "model"];

    private readonly GenericTransformer _model;
    private readonly IDisposable? _weightOwner;
    private readonly List<Tensor> _converted;
    private readonly Qwen3VlTextAdapter? _adapter;
    private int _disposed;

    private Qwen3VlTextDecoder(Qwen3VlConfig config, GenericTransformer model, IDisposable? weightOwner, List<Tensor> converted,
        Qwen3VlTextAdapter? adapter)
    {
        Config = config;
        _model = model;
        _weightOwner = weightOwner;
        _converted = converted;
        _adapter = adapter;
    }

    /// <summary>The model's configuration; with an adapter that cuts the vocabulary, its text vocabulary is the cut one.</summary>
    public Qwen3VlConfig Config { get; }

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
    /// <param name="backend">The backend that will run the decoder; null or a CPU backend loads every tensor as F32.</param>
    /// <param name="adapter">An overlay applied at load (vocabulary cut, replaced embedding rows, low-rank deltas); the decoder takes
    /// ownership of it.</param>
    /// <exception cref="InvalidDataException">The checkpoint lacks the embedding, the final norm, or the untied <c>lm_head</c>; or the adapter
    /// names a weight the checkpoint lacks.</exception>
    public static Qwen3VlTextDecoder Open(string weightsPath, Qwen3VlConfig config, IBackend? backend = null, Qwen3VlTextAdapter? adapter = null)
    {
        ArgumentNullException.ThrowIfNull(weightsPath);
        IReadOnlyList<string> files = Directory.Exists(weightsPath) ? HfCheckpointDirectory.WeightFiles(weightsPath) : [weightsPath];
        CheckpointSource source = CheckpointSource.OpenShards(files);
        return Build(source.Weights, source, config, backend, weightsPath, adapter);
    }

    /// <summary>Builds the text model from weights already in memory; <paramref name="weightOwner"/> and <paramref name="adapter"/>, when given,
    /// are disposed with the decoder (or on failure).</summary>
    public static Qwen3VlTextDecoder FromWeights(IReadOnlyDictionary<string, Tensor> weights, Qwen3VlConfig config, IBackend? backend = null,
        IDisposable? weightOwner = null, Qwen3VlTextAdapter? adapter = null) =>
        Build(weights, weightOwner, config, backend, "the given weights", adapter);

    /// <inheritdoc/>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        _model.Dispose();
        foreach (Tensor t in _converted) t.Dispose();
        _adapter?.Dispose();
        _weightOwner?.Dispose();
    }

    private static Qwen3VlTextDecoder Build(IReadOnlyDictionary<string, Tensor> weights, IDisposable? weightOwner, Qwen3VlConfig config,
        IBackend? backend, string origin, Qwen3VlTextAdapter? adapter)
    {
        List<Tensor> converted = [];
        GenericTransformer? model = null;
        try
        {
            ArgumentNullException.ThrowIfNull(config);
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

            bool device = backend is not null and not CpuBackend;
            string embedKey = $"{prefix}.embed_tokens.weight";
            Dictionary<string, Tensor> w = new(StringComparer.Ordinal);
            foreach (KeyValuePair<string, Tensor> kv in weights)
            {
                if (kv.Key != LmHeadKey && !kv.Key.StartsWith(prefix + ".", StringComparison.Ordinal)) continue;
                // The flat layout's model.* also holds a vision tower in some repacks; it is not this decoder's.
                if (kv.Key.StartsWith("model.visual.", StringComparison.Ordinal)) continue;
                Tensor source = adapter?.Reshape(kv.Value, kv.Key == embedKey, kv.Key == LmHeadKey, config.Text.HiddenSize, converted) ?? kv.Value;
                Tensor stored = Store(kv.Key, source, prefix, backend, device);
                if (!ReferenceEquals(stored, source)) converted.Add(stored);
                // The delta hangs off the stored weight, so the cast above cannot drop it.
                w[kv.Key] = adapter?.Attach(RelativeKey(kv.Key, prefix), stored, converted) ?? stored;
            }
            model = new GenericTransformer(config.Text);
            model.LoadWeights(w, prefix, LmHeadKey);
            return new Qwen3VlTextDecoder(config, model, weightOwner, converted, adapter);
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

    private static string FullKey(string relative, string prefix) => relative == LmHeadKey ? LmHeadKey : $"{prefix}.{relative}";

    private static string RelativeKey(string key, string prefix) => key == LmHeadKey ? LmHeadKey : key[(prefix.Length + 1)..];

    /// <summary>The storage one tensor keeps: block projections and <c>lm_head</c> follow <see cref="DenseWeightCasts"/> on a device;
    /// everything else (embedding, norms) is F32, as is every tensor on the CPU.</summary>
    private static Tensor Store(string key, Tensor t, string prefix, IBackend? backend, bool device)
    {
        if (t.DType.IsQuantized)
            throw new NotSupportedException($"'{key}' is {t.DType}; Qwen3-VL loads plain float checkpoints only.");
        bool projection = t.Shape.Rank == 2 && (key == LmHeadKey || (key.StartsWith(prefix + ".layers.", StringComparison.Ordinal)
            && (key.Contains(".self_attn.", StringComparison.Ordinal) || key.Contains(".mlp.", StringComparison.Ordinal))));
        return projection && device ? DenseWeightCasts.ForBackend(t, backend, key) : TensorCasts.EnsureF32(t);
    }
}
