using System.Text.Json;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Sampling;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.Gguf;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.LLM.Inkling2;

public sealed partial class Inkling2Dspark
{
    /// <summary>Checks the sidecar header for a DSpark draft with the Inkling 2 recurrent context head.</summary>
    public static bool Supports(string path)
    {
        if (!File.Exists(path)) return false;
        if (path.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase))
        {
            using GgufLoader file = new();
            file.Load(path);
            return IsInklingDraft(file.Metadata);
        }
        if (!path.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase)) return false;
        using SafeTensorsLoader loader = new();
        loader.Load(path);
        return loader.Descriptors.ContainsKey("markov_head.dflare_norm.weight") &&
            loader.Descriptors.ContainsKey("markov_head.rnn_proj.weight") && loader.Descriptors.ContainsKey("fuse_weight");
    }

    /// <summary>Loads a dflash GGUF or the release's mtp.safetensors. The target model and backend must outlive the draft.</summary>
    public static Inkling2Dspark Load(string path, Inkling2Transformer target)
    {
        ArgumentNullException.ThrowIfNull(target);
        return new Inkling2Dspark(path, target.Config, target.OutputBackend, target.Embedding, target.EmbeddingNorm, target.Head);
    }

    private static bool IsInklingDraft(GgufMetadata meta) =>
        meta.GetString("general.architecture") == "dflash" && meta.GetBool("dflash.has_markov_context") &&
        !meta.GetBool("dflash.sample_from_anchor", true) && !meta.GetBool("dflash.has_confidence_head");

    private readonly record struct DraftConfig(int Hidden, int Inner, int Heads, int KvHeads, int Dim, int Block, int Window,
        float Eps, float Theta, int[] Layers, bool[] Sliding)
    {
        internal static DraftConfig Gguf(GgufMetadata meta)
        {
            if (!IsInklingDraft(meta)) throw new InvalidDataException("Expected an Inkling 2 DSpark GGUF with Markov context.");
            int Get(string name) => meta.GetInteger("dflash." + name);
            bool[] sliding = meta.GetBoolArray("dflash.attention.sliding_window_pattern") ?? [];
            if (sliding.Length != Get("block_count") || Get("attention.key_length") != Get("attention.value_length")
                || Get("rope.dimension_count") != Get("attention.key_length"))
                throw new InvalidDataException("Invalid Inkling 2 DSpark head size or layer window pattern.");
            return new DraftConfig(Get("embedding_length"), Get("feed_forward_length"), Get("attention.head_count"),
                Get("attention.head_count_kv"), Get("attention.key_length"), Get("block_size"),
                checked(Get("attention.sliding_window") - 1), meta.GetFloat32("dflash.attention.layer_norm_rms_epsilon"),
                meta.GetFloat32("dflash.rope.freq_base"), meta.GetIntegerArray("dflash.target_layers") ?? [], sliding);
        }

        internal static DraftConfig Hf(string path)
        {
            using JsonDocument json = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(Path.GetDirectoryName(path)!, "config.json")));
            HfConfigFields root = new(json.RootElement, "config", "Inkling 2 DSpark");
            HfConfigFields config = root.Object("mtp_config");
            if (config.OptionalString("markov_head_type") != "rnn_hidden" || config.Bool("q_bias", false) || config.Bool("o_bias", false))
                throw new NotSupportedException("Expected Inkling 2 DSpark with rnn_hidden and bias-free attention.");
            int count = config.Int("num_hidden_layers");
            if (count is < 1 or > 64) throw new InvalidDataException("Invalid Inkling 2 draft layer count.");
            bool[] sliding = new bool[count];
            foreach (int index in config.Ints("local_layer_ids"))
            {
                if ((uint)index >= count) throw new InvalidDataException("Invalid Inkling 2 draft local layer.");
                sliding[index] = true;
            }
            return new DraftConfig(config.Int("hidden_size"), config.Int("intermediate_size"), config.Int("num_attention_heads"),
                config.Int("num_key_value_heads"), config.Int("head_dim"), config.Int("block_size"), config.Int("sliding_window_size"),
                (float)config.Double("rms_norm_eps"), (float)config.Double("rope_theta"), config.Ints("target_layer_ids"), sliding);
        }

        internal void Validate(Inkling2Config target)
        {
            if (Hidden != target.HiddenSize || Inner <= 0 || Heads < 1 || KvHeads < 1 || Heads % KvHeads != 0
                || Dim < 2 || Dim % 2 != 0 || Block is < 2 or > Inkling2Sequence.DraftLimit || Window < 1
                || !float.IsFinite(Eps) || Eps <= 0 || !float.IsFinite(Theta) || Theta <= 0 || Sliding.Length is < 1 or > 64
                || Layers.Length < 2 || Layers[0] < 0 || Layers[^1] != target.Visits(target.Passes)
                || !Layers.AsSpan().SequenceEqual(Layers.Distinct().Order().ToArray()))
                throw new InvalidDataException("Inkling 2 draft dimensions or target taps do not match this model.");
        }
    }

    private DraftConfig ReadWeights(string path)
    {
        DraftConfig cfg;
        if (path.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase))
        {
            GgufLoader loader = new();
            _mapping = loader;
            loader.Load(path);
            cfg = DraftConfig.Gguf(loader.Metadata);
            cfg.Validate(_target);
            long length = new FileInfo(path).Length;
            foreach ((string key, GgufTensorDescriptor desc) in loader.Descriptors)
            {
                if (desc.AbsoluteOffset < 0 || desc.AbsoluteOffset > length - desc.DType.ComputeByteCount(desc.Shape.ElementCount))
                    throw new InvalidDataException($"Inkling 2 draft tensor '{key}' extends beyond the file.");
                Tensor tensor = Own(loader.GetTensor(key));
                if (tensor.Shape.Rank == 2) tensor = Own(tensor.Reshape(new TensorShape(tensor.Shape[1], tensor.Shape[0])));
                _weights.Add(key, Own(ProjectionOps.EnsureF32(tensor)));
            }
        }
        else
        {
            SafeTensorsLoader loader = new();
            _mapping = loader;
            loader.Load(path);
            cfg = DraftConfig.Hf(path);
            cfg.Validate(_target);
            foreach (string key in loader.Descriptors.Keys)
            {
                Tensor tensor = Own(ProjectionOps.EnsureF32(Own(loader.GetTensor(key))));
                if (key == "fuse_weight")
                {
                    if (tensor.Shape != new TensorShape(cfg.Sliding.Length + 1, cfg.Layers.Length))
                        throw new InvalidDataException("Inkling 2 draft needs one context mix per layer and one for the Markov head.");
                    int width = cfg.Layers.Length;
                    for (int i = 0; i <= cfg.Sliding.Length; i++)
                    {
                        Tensor row = Own(new Tensor(new TensorShape(width), DType.F32));
                        SamplerMath.Softmax(tensor.AsReadOnlySpan<float>().Slice(i * width, width), row.AsSpan<float>());
                        _weights.Add(i == cfg.Sliding.Length ? "markov_ctx_mix.weight" : $"blk.{i}.ctx_mix.weight", row);
                    }
                }
                else if (key == "mask_embed")
                {
                    if (tensor.Shape != new TensorShape(cfg.Hidden)) throw new InvalidDataException("Invalid mask embedding.");
                    Tensor masks = Own(new Tensor(new TensorShape(cfg.Block - 1, cfg.Hidden), DType.F32));
                    for (int i = 0; i < cfg.Block - 1; i++)
                        tensor.AsReadOnlySpan<float>().CopyTo(masks.AsSpan<float>()[(i * cfg.Hidden)..]);
                    _weights.Add("mask_embd.weight", masks);
                }
                else _weights.Add(DraftKey(key), tensor);
            }
        }
        return cfg;
    }

    private Tensor Own(Tensor tensor)
    {
        _owned.Add(tensor);
        return tensor;
    }

    private static string DraftKey(string key)
    {
        if (key.Split('.', 3) is ["layers", string layer, string suffix])
        {
            string stem = suffix switch
            {
                "dflare_norm.weight" => "ctx_norm",
                "input_layernorm.weight" => "attn_norm",
                "post_attention_layernorm.weight" => "ffn_norm",
                "self_attn.q_proj.weight" => "attn_q",
                "self_attn.k_proj.weight" => "attn_k",
                "self_attn.v_proj.weight" => "attn_v",
                "self_attn.o_proj.weight" => "attn_output",
                "self_attn.q_norm.weight" => "attn_q_norm",
                "self_attn.k_norm.weight" => "attn_k_norm",
                "self_attn.k_proj_ctx.weight" => "attn_k_ctx",
                "self_attn.v_proj_ctx.weight" => "attn_v_ctx",
                "self_attn.k_norm_ctx.weight" => "attn_k_ctx_norm",
                "mlp.gate_proj.weight" => "ffn_gate",
                "mlp.up_proj.weight" => "ffn_up",
                "mlp.down_proj.weight" => "ffn_down",
                _ => throw new NotSupportedException($"Unknown DSpark layer weight '{key}'."),
            };
            return $"blk.{layer}.{stem}.weight";
        }
        return key switch
        {
            "norm.weight" => "output_norm.weight",
            "markov_head.dflare_norm.weight" => "markov_ctx_norm.weight",
            "markov_head.markov_w1.weight" => "markov_w1.weight",
            "markov_head.rnn_proj.weight" => "joint_proj.weight",
            "markov_head.rnn_proj.bias" => "joint_proj.bias",
            "markov_head.hidden_out.weight" => "hidden_out.weight",
            "markov_head.hidden_out.bias" => "hidden_out.bias",
            _ => throw new NotSupportedException($"Unknown DSpark tensor '{key}'."),
        };
    }
}
