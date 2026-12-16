using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.Checkpoints;

namespace HartsyInference.LLM.Models.DeepseekOcr;

/// <summary>The text decoder of a DeepSeek-OCR-family checkpoint (<c>model.layers.*</c>, <c>model.embed_tokens</c>, <c>model.norm</c>,
/// <c>lm_head</c>) as a <see cref="GenericTransformer"/>.</summary>
/// <remarks>The checkpoint names the shared experts <c>shared_experts</c>; the engine's mixture-of-experts block reads <c>shared_expert</c>, so
/// the key is renamed on the way in. Projections keep their stored precision where the backend runs it (BF16 on a BF16 backend, F16 elsewhere,
/// F32 on the CPU); norms, router gates, the embedding and the layout tokens are F32. The vision tower and projector keys are not read here.</remarks>
public sealed class DeepseekOcrDecoder : IDisposable
{
    private const string Prefix = "model";
    private const string LmHeadKey = "lm_head.weight";

    private readonly IDisposable _weightOwner;
    private readonly List<IDisposable> _converted;
    private int _disposed;

    private DeepseekOcrDecoder(TransformerConfig text, GenericTransformer model, IDisposable weightOwner, List<IDisposable> converted)
    {
        TextConfig = text;
        Model = model;
        _weightOwner = weightOwner;
        _converted = converted;
    }

    /// <summary>The decoder's configuration.</summary>
    public TransformerConfig TextConfig { get; }

    /// <summary>The text model; drive it with <see cref="GenericTransformer.ForwardEmbeds"/> and <see cref="GenericTransformer.ProjectLogits"/>.</summary>
    public GenericTransformer Model { get; }

    /// <summary>Opens the decoder of the safetensors checkpoint in <paramref name="checkpointDirectory"/> for <paramref name="backend"/>
    /// (null keeps every tensor on the host as F32). <paramref name="layerLimit"/> loads only layers <c>[0, layerLimit)</c>, for layer-level parity runs.</summary>
    /// <exception cref="InvalidDataException">The checkpoint lacks the embedding or <c>lm_head</c>.</exception>
    public static DeepseekOcrDecoder Open(string checkpointDirectory, DeepseekOcrConfig config, IBackend? backend, int? layerLimit = null)
    {
        int layers = layerLimit ?? config.Text.NumLayers;
        if (layers < 1 || layers > config.Text.NumLayers)
            throw new ArgumentOutOfRangeException(nameof(layerLimit), layerLimit, $"Layer limit must be in [1, {config.Text.NumLayers}].");
        CheckpointSource source = CheckpointSource.OpenShards(HfCheckpointDirectory.WeightFiles(checkpointDirectory));
        List<IDisposable> converted = [];
        GenericTransformer? model = null;
        try
        {
            TransformerConfig text = layers == config.Text.NumLayers ? config.Text : config.Text with { NumLayers = layers };
            bool device = backend is not null and not CpuBackend;
            Dictionary<string, Tensor> w = new(StringComparer.Ordinal);
            foreach (KeyValuePair<string, Tensor> kv in source.Weights)
            {
                string key = Rename(kv.Key);
                if (!IsDecoderKey(key) || IsAboveLimit(key, layers)) continue;
                Tensor stored = Store(key, kv.Value, backend);
                if (!ReferenceEquals(stored, kv.Value)) converted.Add(stored);
                w[key] = stored;
            }
            if (!w.ContainsKey($"{Prefix}.embed_tokens.weight") || !w.ContainsKey(LmHeadKey))
                throw new InvalidDataException($"'{checkpointDirectory}' holds no DeepSeek-OCR text embedding or lm_head.");
            if (FirstMissingKey(w, text) is { } missing)
                throw new InvalidDataException($"'{checkpointDirectory}' lacks the DeepSeek-OCR decoder tensor '{missing}'.");
            if (device) converted.Add(QuantizedWeightPolicy.PrepareForBackend(w, backend!, DType.F16));
            model = new GenericTransformer(text);
            model.LoadWeights(w, Prefix, LmHeadKey);
            return new DeepseekOcrDecoder(text, model, source, converted);
        }
        catch
        {
            model?.Dispose();
            foreach (IDisposable t in converted) t.Dispose();
            source.Dispose();
            throw;
        }
    }

    /// <summary>The first tensor of the decoder the checkpoint does not hold, in layer order (after the final norm), or null when every one is there.</summary>
    internal static string? FirstMissingKey(IReadOnlyDictionary<string, Tensor> weights, TransformerConfig config)
    {
        foreach (string key in ExpectedKeys(config))
        {
            if (!weights.ContainsKey(key)) return key;
        }

        return null;
    }

    private static IEnumerable<string> ExpectedKeys(TransformerConfig config)
    {
        yield return $"{Prefix}.norm.weight";
        MoeConfig moe = config.Moe!;
        for (int l = 0; l < config.NumLayers; l++)
        {
            string p = $"{Prefix}.layers.{l}";
            yield return $"{p}.input_layernorm.weight";
            yield return $"{p}.post_attention_layernorm.weight";
            foreach (string name in new[] { "q_proj", "k_proj", "v_proj", "o_proj" }) yield return $"{p}.self_attn.{name}.weight";
            if (l < moe.FirstDenseLayers)
            {
                foreach (string name in new[] { "gate_proj", "up_proj", "down_proj" }) yield return $"{p}.mlp.{name}.weight";
                continue;
            }

            yield return $"{p}.mlp.gate.weight";
            for (int e = 0; e < moe.NumExperts; e++)
                foreach (string name in new[] { "gate_proj", "up_proj", "down_proj" }) yield return $"{p}.mlp.experts.{e}.{name}.weight";
            if (moe.SharedExpertIntermediateSize > 0)
                foreach (string name in new[] { "gate_proj", "up_proj", "down_proj" }) yield return $"{p}.mlp.shared_expert.{name}.weight";
        }
    }

    /// <summary>The checkpoint key as the engine's mixture-of-experts block names it.</summary>
    internal static string Rename(string key) => key.Replace(".mlp.shared_experts.", ".mlp.shared_expert.", StringComparison.Ordinal);

    /// <summary>True for a key of the text model: not the vision tower, the projector or the layout tokens.</summary>
    internal static bool IsDecoderKey(string key) =>
        key == LmHeadKey || key == $"{Prefix}.embed_tokens.weight" || key == $"{Prefix}.norm.weight"
        || key.StartsWith($"{Prefix}.layers.", StringComparison.Ordinal);

    /// <summary>Rank-2 block projections and <c>lm_head</c> keep their stored precision where the backend runs it; the rest is F32.</summary>
    private static Tensor Store(string key, Tensor t, IBackend? backend)
    {
        bool projection = t.Shape.Rank == 2 && key != $"{Prefix}.embed_tokens.weight" && !key.EndsWith(".mlp.gate.weight", StringComparison.Ordinal)
            && key.EndsWith(".weight", StringComparison.Ordinal) && (key == LmHeadKey || key.Contains(".self_attn.", StringComparison.Ordinal)
                || key.Contains(".mlp.", StringComparison.Ordinal));
        if (!projection) return TensorCasts.EnsureF32(t);
        return backend is null ? TensorCasts.EnsureF32(t) : DenseWeightCasts.ForBackend(t, backend, key);
    }

    private static bool IsAboveLimit(string key, int layers)
    {
        const string LayerPrefix = Prefix + ".layers.";
        if (!key.StartsWith(LayerPrefix, StringComparison.Ordinal)) return false;
        int dot = key.IndexOf('.', LayerPrefix.Length);
        return int.TryParse(key.AsSpan(LayerPrefix.Length, dot - LayerPrefix.Length), out int index) && index >= layers;
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        Model.Dispose();
        foreach (IDisposable t in _converted) t.Dispose();
        _weightOwner.Dispose();
    }
}
