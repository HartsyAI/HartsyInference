using System.Text.Json;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.ChatTemplates;
using HartsyInference.LLM.Generation;
using HartsyInference.LLM.Multimodal;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.Gguf;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.LLM.Inkling2;

/// <summary>Owns Inkling 2 Mini's mapped checkpoint, converted tensors and optional embedded vision tower.</summary>
public sealed class Inkling2LanguageModel : IDisposable
{
    private readonly HashSet<Tensor> _owned = new(ReferenceEqualityComparer.Instance);
    private IDisposable? _mapping;

    private Inkling2LanguageModel(string path, IBackend backend)
    {
        try
        {
            Dictionary<string, Tensor> weights;
            if (Directory.Exists(path))
            {
                Config = ReadConfig(path);
                (Tokenizer, Template) = Inkling2ChatTemplate.Load(path);
                SafeTensorsShardLoader shards = new();
                _mapping = shards;
                foreach (string file in HfCheckpointDirectory.WeightFiles(path))
                {
                    if (!Path.GetFileName(file).Equals("mtp.safetensors", StringComparison.OrdinalIgnoreCase)) shards.LoadShard(file);
                }
                Dictionary<string, Tensor> raw = shards.GetAllTensors();
                weights = Inkling2HfWeights.Map(raw, _owned, Config);
                if (raw.ContainsKey("model.visual.proj_in.weight")) Vision = Inkling2VisionEncoder.FromHf(path, raw);
            }
            else
            {
                GgufModelLoader.LoadedGgufModel gguf = GgufModelLoader.Load(path);
                _mapping = gguf;
                Config = Inkling2Config.FromGguf(gguf.Metadata);
                Tokenizer = GgufLanguageModel.BuildTokenizer(gguf.Metadata);
                Template = GgufLanguageModel.BuildTemplate(gguf.Metadata, Tokenizer);
                weights = new Dictionary<string, Tensor>(gguf.Weights.Count, StringComparer.Ordinal);
                foreach ((string key, Tensor source) in gguf.Weights)
                {
                    TensorShape shape = source.Shape;
                    Tensor tensor = shape.Rank switch
                    {
                        2 => source.Reshape(new TensorShape(shape[1], shape[0])),
                        3 => source.Reshape(new TensorShape(shape[2], shape[1], shape[0])),
                        _ => source,
                    };
                    if (!ReferenceEquals(source, tensor)) _owned.Add(tensor);
                    weights.Add(key, tensor);
                }
            }
            PrepareWeights(weights, backend);
            string directory = Directory.Exists(path) ? Path.GetFullPath(path) : Path.GetDirectoryName(Path.GetFullPath(path))!;
            Transformer = new Inkling2Transformer(Config, weights, backend)
            {
                DraftFactory = target => OpenDraft(directory, target),
            };
        }
        catch
        {
            Release();
            throw;
        }
    }

    public Inkling2Config Config { get; }
    public Inkling2Transformer Transformer { get; }
    public ILlmTokenizer Tokenizer { get; }
    public IChatTemplate Template { get; }
    public Inkling2VisionEncoder? Vision { get; }
    public string Architecture => Inkling2Config.Architecture;

    /// <summary>Loads a mainline GGUF or an official safetensors directory. The caller owns the backend.</summary>
    public static Inkling2LanguageModel Load(string path, IBackend backend)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        ArgumentNullException.ThrowIfNull(backend);
        return new Inkling2LanguageModel(path, backend);
    }

    private static Inkling2Dspark? OpenDraft(string directory, Inkling2Transformer target)
    {
        // A draft is optional and sequence-local. Avoid mapping it for ordinary sampled generation.
        string native = Path.Combine(directory, "mtp.safetensors");
        if (File.Exists(Path.Combine(directory, "config.json")) && TryOpen(native) is { } mtp) return mtp;
        foreach (string file in Directory.EnumerateFiles(directory, "*.gguf")
            .Where(static path => Path.GetFileName(path).Contains("dspark", StringComparison.OrdinalIgnoreCase))
            .Order(StringComparer.Ordinal))
        {
            if (TryOpen(file) is { } draft) return draft;
        }
        return null;

        Inkling2Dspark? TryOpen(string path)
        {
            try
            {
                return Inkling2Dspark.Supports(path) ? Inkling2Dspark.Load(path, target) : null;
            }
            catch (Exception ex) when (ex is ArgumentException or InvalidDataException or IOException or JsonException
                or KeyNotFoundException or NotSupportedException or FormatException or OverflowException
                or HartsyInferenceException or InvalidOperationException or UnauthorizedAccessException)
            {
                Logs.Warning($"[Inkling 2] Ignoring incompatible optional draft '{Path.GetFileName(path)}': {ex.Message}");
                return null;
            }
        }
    }

    private void PrepareWeights(Dictionary<string, Tensor> weights, IBackend backend)
    {
        foreach ((string key, Tensor tensor) in weights)
        {
            if (key == "token_embd.weight" || key.Contains("_exps.", StringComparison.Ordinal) ||
                key.Contains(".mlp.experts.", StringComparison.Ordinal)) continue;
            bool matrix = key == "output.weight" || key.Contains("_ctrl_", StringComparison.Ordinal) ||
                key.EndsWith("_conv_proj.weight", StringComparison.Ordinal) ||
                IsAttentionProjection(key);
            if (matrix && tensor.DType.IsQuantized && backend.Capabilities.SupportsQuantized &&
                (backend.Capabilities.QuantizedTypes?.Contains(tensor.DType) ?? GgufLanguageModel.KeepsQuantizedOnGpu(tensor.DType.Name)))
                continue;
            if (matrix && !backend.Device.IsCpu && (tensor.DType == DType.BF16 || tensor.DType == DType.F16)) continue;
            Tensor wide = ProjectionOps.EnsureF32(tensor);
            if (ReferenceEquals(wide, tensor)) continue;
            _owned.Add(wide);
            weights[key] = wide;
        }
    }

    private static bool IsAttentionProjection(string key) =>
        key.EndsWith(".attn_q.weight", StringComparison.Ordinal) || key.EndsWith(".attn_k.weight", StringComparison.Ordinal)
        || key.EndsWith(".attn_v.weight", StringComparison.Ordinal) || key.EndsWith(".attn_gate.weight", StringComparison.Ordinal)
        || key.EndsWith(".attn_output.weight", StringComparison.Ordinal) || key.EndsWith(".attn_rel.weight", StringComparison.Ordinal)
        || key.EndsWith(".attn_sink_proj.weight", StringComparison.Ordinal);

    internal static Inkling2Config ReadConfig(string directory)
    {
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(directory, "config.json")));
        JsonElement root = doc.RootElement;
        if (root.GetProperty("model_type").GetString() != Inkling2Config.Architecture)
            throw new InvalidDataException("Expected the Inkling 2 Mini conditional generation checkpoint.");
        JsonElement t = root.GetProperty("text_config"), loop = t.GetProperty("loop_config");
        int Read(string name) => t.GetProperty(name).GetInt32();
        float Number(string name) => t.GetProperty(name).GetSingle();
        bool[] sliding = new bool[Read("num_hidden_layers")];
        foreach (JsonElement layer in t.GetProperty("local_layer_ids").EnumerateArray())
        {
            int index = layer.GetInt32();
            if ((uint)index >= (uint)sliding.Length) throw new InvalidDataException("Invalid Inkling 2 local layer index.");
            sliding[index] = true;
        }
        if (Read("swa_head_dim") != Read("head_dim") || Read("swa_num_attention_heads") != Read("num_attention_heads") ||
            Read("swa_num_key_value_heads") != Read("num_key_value_heads") || Read("n_shared_experts") != 0 ||
            t.GetProperty("q_bias").GetBoolean() || t.GetProperty("o_bias").GetBoolean() ||
            !t.GetProperty("attn_res_normalize_values").GetBoolean() || !t.GetProperty("use_value_norm_no_gamma").GetBoolean())
            throw new NotSupportedException("Unsupported Inkling 2 attention or MoE configuration.");
        Inkling2Config config = new()
        {
            HiddenSize = Read("hidden_size"), NumHeads = Read("num_attention_heads"), KvHeads = Read("num_key_value_heads"),
            HeadDim = Read("head_dim"), VocabSize = Read("unpadded_vocab_size"), PaddedVocabSize = Read("vocab_size"),
            MaxContext = Read("model_max_length"), ExpertCount = Read("n_routed_experts"), ExpertsUsed = Read("num_experts_per_tok"),
            ExpertSize = Read("intermediate_size"), GateCap = Number("mlp_gate_softcap"), UpCap = Number("mlp_up_softcap"),
            RouteScale = Number("route_scale"), LogitCap = Number("final_logit_softcapping"),
            CoreStart = loop.GetProperty("core_start").GetInt32(), CoreEnd = loop.GetProperty("core_end").GetInt32(),
            Passes = loop.GetProperty("num_passes").GetInt32(), GateRank = loop.GetProperty("gate_rank").GetInt32(),
            VariableLoops = loop.GetProperty("is_varloop").GetBoolean(), BlockSize = Read("n_layers_per_attn_res_block"),
            ConvSize = Read("sconv_kernel_size"), Window = Read("sliding_window_size"), Sliding = sliding,
            RelativeDim = Read("d_rel"), Extent = Read("rel_extent"), QkClip = Number("qk_l2_clip_threshold"),
            RelativeClip = Number("rel_l2_clip_threshold"), Epsilon = Number("rms_norm_eps"),
            ScaleFloor = Read("log_scaling_n_floor"), ScaleAlpha = Number("log_scaling_alpha"),
        };
        config.Validate();
        return config;
    }

    public void Dispose()
    {
        Transformer.Dispose();
        Release();
    }

    private void Release()
    {
        IDisposable? mapping = Interlocked.Exchange(ref _mapping, null);
        if (mapping is null) return;
        try
        {
            Vision?.Dispose();
            foreach (Tensor t in _owned) t.Dispose();
            _owned.Clear();
        }
        finally
        {
            mapping.Dispose();
        }
    }
}
