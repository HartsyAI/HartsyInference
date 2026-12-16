using System.Collections.Concurrent;
using System.Text.Json;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Core.Backends;
using HartsyInference.LLM.Decision;
using HartsyInference.LLM.Decision.Clef;
using HartsyInference.LLM.Decision.Nemotron;
using HartsyInference.LLM.Ssm;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.Engine.Services;

/// <summary>Typed decisions behind <c>/v1/systemone</c>. A checkpoint is a Hugging Face directory; one pipeline is cached per directory. Cloudflare Clef
/// is a sharded backbone with <c>joint_head.safetensors</c> and <c>tokenizer.json</c>; NVIDIA Nemotron Decision is one <c>model.safetensors</c> whose
/// <c>config.json</c> names <c>NemotronForDecision</c>, with <c>decision.json</c>.</summary>
public sealed class DecisionService : IDecisionService, IDisposable
{
    private readonly InferenceEngine _engine;
    private readonly ConcurrentDictionary<string, Lazy<Loaded>> _models = new(StringComparer.OrdinalIgnoreCase);

    internal DecisionService(InferenceEngine engine) => _engine = engine;

    /// <inheritdoc/>
    public Task<string> DecideAsync(ModelSpec spec, string requestJson, CancellationToken cancel = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(requestJson);
        string? path = spec.LocalPath;
        if (string.IsNullOrEmpty(path))
        {
            throw new HartsyInferenceException($"No checkpoint found for model '{spec.Requested}'. Pass the release directory via the model spec.");
        }
        string dir = Directory.Exists(path) ? path : Path.GetDirectoryName(path)!;
        cancel.ThrowIfCancellationRequested();
        // One load per directory, even when two requests arrive together; a load that fails is not kept, so the next request tries again.
        Lazy<Loaded> entry = _models.GetOrAdd(dir, d => new Lazy<Loaded>(() => Load(d, _engine.Backend), LazyThreadSafetyMode.ExecutionAndPublication));
        Loaded model;
        try
        {
            model = entry.Value;
        }
        catch
        {
            _models.TryRemove(new KeyValuePair<string, Lazy<Loaded>>(dir, entry));
            throw;
        }
        return Task.FromResult(model.Pipeline.Decide(_engine.Backend, requestJson, cancel));
    }

    /// <summary>Releases every cached pipeline and the checkpoint mappings behind it.</summary>
    public void Dispose()
    {
        foreach (Lazy<Loaded> entry in _models.Values)
        {
            if (entry.IsValueCreated) entry.Value.Dispose();
        }
        _models.Clear();
    }

    /// <summary>Picks the backend from the <c>architectures</c> of <c>config.json</c>: <c>NemotronForDecision</c> is Nemotron Decision, a release that carries
    /// <c>joint_head.safetensors</c> is Clef; any other directory is refused, naming its architecture.</summary>
    private static Loaded Load(string dir, IBackend backend)
    {
        string configPath = Path.Combine(dir, "config.json");
        string[] architectures = File.Exists(configPath) ? ReadArchitectures(File.ReadAllText(configPath)) : [];
        if (architectures.Contains(NemotronDecisionConfig.Architecture, StringComparer.Ordinal))
        {
            // The host widens NVFP4 groups and per-tensor FP8 weights to F16. A device that can hold an NVFP4 group packed keeps it packed and unpacks it per GEMM to the
            // same dense weight (exact), which on the RTX 3060 fits the 8B trunk in under 9 GB; a device that cannot keeps the F16 widening. Nothing is re-quantised at load:
            // ForNvfp4Consumer's fp8 fold rounded each weight once more and gave 3.5 times the probability error on the saved requests (2026-12-16).
            CheckpointOpenOptions options = backend.Device == DeviceKind.Cpu ? new CheckpointOpenOptions() : CheckpointOpenOptions.ForResidentNvfp4([backend]);
            return new Loaded(NemotronDecisionPipeline.Open(dir, options), []);
        }
        return LoadClef(dir, architectures);
    }

    private static string[] ReadArchitectures(string configJson)
    {
        using JsonDocument doc = JsonDocument.Parse(configJson);
        return doc.RootElement.TryGetProperty("architectures", out JsonElement arch) && arch.ValueKind == JsonValueKind.Array
            ? [.. arch.EnumerateArray().Where(static a => a.ValueKind == JsonValueKind.String).Select(static a => a.GetString()!)] : [];
    }

    private static Loaded LoadClef(string dir, string[] architectures)
    {
        string head = Path.Combine(dir, "joint_head.safetensors");
        string tokenizerPath = Path.Combine(dir, "tokenizer.json");
        if (!File.Exists(head) || !File.Exists(tokenizerPath) || !File.Exists(Path.Combine(dir, "config.json")))
        {
            throw new HartsyInferenceException($"'{dir}' is not a Clef release (needs config.json, joint_head.safetensors and tokenizer.json); its architecture is '{string.Join(", ", architectures)}', which no decision backend serves.");
        }
        List<SafeTensorsLoader> loaders = [];
        try
        {
            Dictionary<string, Tensor> backbone = new(StringComparer.Ordinal);
            foreach (string shard in Directory.GetFiles(dir, "model-*.safetensors").Order(StringComparer.Ordinal))
            {
                SafeTensorsLoader loader = new();
                loader.Load(shard);
                loaders.Add(loader);
                foreach (string name in loader.Descriptors.Keys)
                {
                    if (name.StartsWith("model.language_model.", StringComparison.Ordinal) || name == "lm_head.weight")
                    {
                        backbone[name] = loader.GetTensor(name);
                    }
                }
            }
            SafeTensorsLoader headLoader = new();
            headLoader.Load(head);
            loaders.Add(headLoader);
            Dictionary<string, Tensor> headWeights = headLoader.Descriptors.Keys.ToDictionary(k => k, headLoader.GetTensor);
            using JsonDocument headJson = JsonDocument.Parse(File.ReadAllText(Path.Combine(dir, "joint_head_config.json")));
            JsonElement hc = headJson.RootElement;
            ClefJointHeadConfig headConfig = new()
            {
                HiddenSize = hc.GetProperty("hidden_size").GetInt32(), Width = hc.GetProperty("width").GetInt32(),
                RoutingLayers = hc.GetProperty("routing_layers").GetInt32(), Layers = hc.GetProperty("layers").GetInt32(),
                Heads = hc.GetProperty("heads").GetInt32(), Feedforward = hc.GetProperty("feedforward").GetInt32(),
            };
            using FileStream tokenizerStream = File.OpenRead(tokenizerPath);
            GgufTokenizer tokenizer = HfTokenizerJson.LoadByteLevelBpe(tokenizerStream);
            Qwen35HfConfig config = Qwen35HfConfig.FromJson(File.ReadAllText(Path.Combine(dir, "config.json")));
            IDecisionPipeline pipeline = ClefDecisionPipeline.Create(backbone, headWeights, config, headConfig, tokenizer);
            return new Loaded(pipeline, loaders);
        }
        catch
        {
            foreach (SafeTensorsLoader l in loaders)
            {
                l.Dispose();
            }
            throw;
        }
    }

    private sealed class Loaded(IDecisionPipeline pipeline, List<SafeTensorsLoader> loaders) : IDisposable
    {
        public IDecisionPipeline Pipeline { get; } = pipeline;

        public void Dispose()
        {
            Pipeline.Dispose();
            foreach (SafeTensorsLoader l in loaders)
            {
                l.Dispose();
            }
        }
    }
}
