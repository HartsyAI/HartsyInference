using System.Text.Json;
using HartsyInference.Core.Tensors;

namespace HartsyInference.LLM.Multimodal;

public sealed partial class Inkling2VisionEncoder
{
    private Inkling2VisionEncoder(JsonElement config, IReadOnlyDictionary<string, Tensor> raw)
    {
        _hf = raw;
        _hidden = config.GetProperty("hidden_size").GetInt32();
        _heads = config.GetProperty("num_attention_heads").GetInt32();
        _intermediate = checked((int)(_hidden * config.GetProperty("mlp_ratio").GetDouble()));
        _layers = config.GetProperty("num_hidden_layers").GetInt32();
        _patch = config.GetProperty("native_patch_size").GetInt32();
        _merge = config.GetProperty("adapter_merge_size").GetInt32();
        _grid = config.GetProperty("posemb_grid_size").GetInt32();
        _adapter = config.GetProperty("projection_hidden_dim").GetInt32();
        _epsilon = config.GetProperty("layer_norm_eps").GetSingle();
        Projection = config.GetProperty("text_hidden_size").GetInt32();
        ImageSize = checked(_grid * _patch);
        ImageMean = [0.5f, 0.5f, 0.5f];
        ImageStd = [0.5f, 0.5f, 0.5f];
        _rope = ValidateAndPlan();
        TokensPerImage = TokenCount(ImageSize, ImageSize);
    }

    /// <summary>Borrows the published model.visual tensors from the loaded language model.</summary>
    internal static Inkling2VisionEncoder FromHf(string directory, IReadOnlyDictionary<string, Tensor> raw)
    {
        using JsonDocument config = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(directory, "config.json")));
        return new Inkling2VisionEncoder(config.RootElement.GetProperty("vision_config"), raw);
    }

    private Tensor ReadHfWeight(string name, TensorShape shape)
    {
        string key = HfKey(name);
        Tensor source = _hf![key];
        if (name == "v.patch_embd.weight")
        {
            // The released linear layer flattens HWC pixels. GGUF has already transposed these to convolutional CHW.
            int area = checked(_patch * _patch);
            if (source.Shape != new TensorShape(_hidden, checked(3 * area)))
                throw new InvalidDataException($"Invalid Inkling 2 vision patch weights {source.Shape}.");
            using Tensor? wide = source.DType == DType.F32 ? null : source.CastTo(DType.F32);
            ReadOnlySpan<float> linear = (wide ?? source).AsReadOnlySpan<float>();
            Tensor conv = new(shape, DType.F32);
            Span<float> target = conv.AsSpan<float>();
            for (int row = 0; row < _hidden; row++)
            for (int c = 0; c < 3; c++)
            for (int i = 0; i < area; i++)
                target[(row * 3 + c) * area + i] = linear[(row * area + i) * 3 + c];
            return conv;
        }
        if (source.Shape != shape)
            throw new InvalidDataException($"Inkling 2 vision tensor {key} has shape {source.Shape}, expected {shape}.");
        return source.DType == DType.F32 ? source.Reshape(shape) : source.CastTo(DType.F32);
    }

    private static string HfKey(string key)
    {
        const string root = "model.visual.";
        const string tower = root + "backbone.";
        if (key.StartsWith("v.blk.", StringComparison.Ordinal))
        {
            string[] parts = key.Split('.');
            string prefix = $"{tower}layers.{parts[2]}.";
            string suffix = parts[3] switch
            {
                "ls1" => "ls_1.gamma",
                "ls2" => "ls_2.gamma",
                "ln1" => "ln_1." + parts[4],
                "ln2" => "ln_2." + parts[4],
                "ffn_up" => "mlp.c_fc." + parts[4],
                "ffn_down" => "mlp.c_proj." + parts[4],
                "attn_q" or "attn_k" or "attn_v" or "attn_out" => $"self_attn.{parts[3][5..]}_proj.{parts[4]}",
                _ => throw new InvalidDataException($"Unknown Inkling 2 vision block weight {key}."),
            };
            return prefix + suffix;
        }
        return key switch
        {
            "v.class_embd" => tower + "embeddings.class_embedding",
            "v.class_position_embd.weight" => tower + "embeddings.cls_position_embedding",
            "v.position_embd.weight" => tower + "embeddings.position_embedding",
            "v.patch_embd.weight" => tower + "embeddings.patch_embedding.weight",
            "v.pre_ln.weight" => tower + "ln_pre.weight",
            "v.pre_ln.bias" => tower + "ln_pre.bias",
            "mm.1.weight" => root + "proj_in.weight",
            "mm.1.bias" => root + "proj_in.bias",
            "mm.2.weight" => root + "proj_out.weight",
            "mm.2.bias" => root + "proj_out.bias",
            _ => throw new InvalidDataException($"Unknown Inkling 2 vision weight {key}."),
        };
    }
}
