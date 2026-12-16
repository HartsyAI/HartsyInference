using System.Text.Json;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.Checkpoints;

namespace HartsyInference.LLM.Transformer;

/// <summary>Opens a Hugging Face Nanbeige directory: its <see cref="TransformerConfig"/> and the safetensors shards as one <see cref="CheckpointSource"/>, with the matrices widened to F32 for a backend that has no
/// BF16 multiply (the CPU). The caller builds the <see cref="GenericTransformer"/> from <see cref="Weights"/> and disposes this object after it.</summary>
public sealed class NanbeigeHfLoader : IDisposable
{
    private readonly CheckpointSource _source;
    private readonly List<Tensor> _widened;

    private NanbeigeHfLoader(TransformerConfig config, CheckpointSource source, Dictionary<string, Tensor> weights, List<Tensor> widened)
    {
        Config = config;
        _source = source;
        Weights = weights;
        _widened = widened;
    }

    /// <summary>The model the directory describes.</summary>
    public TransformerConfig Config { get; }

    /// <summary>The weights by engine key (<c>model.layers.N.…</c>, <c>model.embed_tokens.weight</c>, <c>lm_head.weight</c>).</summary>
    public IReadOnlyDictionary<string, Tensor> Weights { get; }

    /// <summary>Opens <paramref name="directory"/>.</summary>
    /// <param name="widenToF32">Widen every BF16 weight to F32 (the CPU backend).</param>
    /// <exception cref="HartsyInferenceException">The config is not one the engine runs, or a weight the config needs is missing.</exception>
    public static NanbeigeHfLoader Load(string directory, bool widenToF32)
    {
        string configPath = Path.Combine(directory, "config.json");
        TransformerConfig config;
        using (JsonDocument doc = JsonDocument.Parse(File.ReadAllText(configPath)))
            config = NanbeigeHfConfigReader.FromHuggingFace(doc.RootElement);

        string[] shards = Directory.EnumerateFiles(directory, "*.safetensors").Order(StringComparer.Ordinal).ToArray();
        if (shards.Length == 0) throw new HartsyInferenceException($"'{directory}' has no *.safetensors file.");
        CheckpointSource source = CheckpointSource.OpenShards(shards);
        List<Tensor> widened = [];
        try
        {
            Dictionary<string, Tensor> weights = new(StringComparer.Ordinal);
            foreach (KeyValuePair<string, Tensor> entry in source.Weights)
            {
                Tensor tensor = entry.Value;
                if (widenToF32 && tensor.DType == DType.BF16)
                {
                    tensor = tensor.CastTo(DType.F32);
                    widened.Add(tensor);
                }
                weights[entry.Key] = tensor;
            }
            foreach (string key in RequiredKeys(config))
                if (!weights.ContainsKey(key)) throw new HartsyInferenceException($"Nanbeige checkpoint '{directory}' has no '{key}'.");
            return new NanbeigeHfLoader(config, source, weights, widened);
        }
        catch
        {
            foreach (Tensor t in widened) t.Dispose();
            source.Dispose();
            throw;
        }
    }

    private static IEnumerable<string> RequiredKeys(TransformerConfig config)
    {
        yield return "model.embed_tokens.weight";
        yield return "model.norm.weight";
        if (!config.TieWordEmbeddings) yield return "lm_head.weight";
        for (int i = 0; i < config.NumLayers; i++)
        {
            foreach (string name in new[] { "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj" })
                yield return $"model.layers.{i}.{name}.weight";
            yield return $"model.layers.{i}.input_layernorm.weight";
            yield return $"model.layers.{i}.post_attention_layernorm.weight";
        }
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        foreach (Tensor t in _widened) t.Dispose();
        _widened.Clear();
        _source.Dispose();
    }
}
