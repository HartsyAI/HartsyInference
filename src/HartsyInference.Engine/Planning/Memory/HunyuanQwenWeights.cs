using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.Engine.Planning.Memory;

/// <summary>The text-only Qwen2.5-VL sidecar loaded by HunyuanTextEncoders. The source also
/// contains vision, head and scalar FP8 metadata that LlamaStyleEncoder never preloads.</summary>
internal sealed record HunyuanQwenWeights(long Retained, long Mapped, long PreloadBytes)
{
    internal static HunyuanQwenWeights? Read(string path)
    {
        SafeTensorHeader header = SafeTensorHeaderReader.Read(path);
        string prefix = header.Tensors.ContainsKey("model.embed_tokens.weight") ? "model." : "";
        long retained = 0, preload = 0;
        bool Weight(string name, bool widen = false, bool optional = false)
        {
            if (!header.Tensors.TryGetValue(prefix + name, out SafeTensorDescriptor? tensor)) return optional;
            DType dtype = tensor.DType;
            if (dtype != DType.F32 && dtype != DType.BF16 && dtype != DType.F16 && dtype != DType.F8E4M3) return false;
            // EnsureF32 borrows an existing F32 tensor. Projection matrices and their biases stay at source precision.
            long bytes = widen ? DType.F32.ComputeByteCount(tensor.Shape.ElementCount) : tensor.ByteLength;
            if (widen && dtype != DType.F32) retained = checked(retained + bytes);
            preload = checked(preload + bytes);
            return true;
        }

        if (!Weight("embed_tokens.weight", widen: true) || !Weight("norm.weight", widen: true)) return null;
        int layers = LlamaStyleEncoderConfig.Qwen2_5_VL_7B.NumLayers;
        for (int i = 0; i < layers; i++)
        {
            string layer = $"layers.{i}.";
            if (!Weight(layer + "input_layernorm.weight", widen: true)
                || !Weight(layer + "post_attention_layernorm.weight", widen: true)) return null;
            foreach (string projection in new[] { "q_proj", "k_proj", "v_proj" })
            {
                string key = layer + "self_attn." + projection;
                if (!Weight(key + ".weight") || !Weight(key + ".bias", optional: true)) return null;
            }
            if (!Weight(layer + "self_attn.o_proj.weight") || !Weight(layer + "mlp.gate_proj.weight")
                || !Weight(layer + "mlp.up_proj.weight") || !Weight(layer + "mlp.down_proj.weight")) return null;
        }
        return new HunyuanQwenWeights(retained, header.FileLength, preload);
    }
}
