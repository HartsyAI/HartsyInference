using HartsyInference.Core.Tensors;
using HartsyInference.Vision.Dinov2;

namespace HartsyInference.Vision.Dinov3;

/// <summary>
/// A timm DINOv3 backbone (<c>patch_embed.proj</c>, <c>blocks.i.attn.qkv</c>, <c>gamma_1</c>, <c>mlp.fc1</c> or <c>mlp.fc1_g</c>/<c>fc1_x</c>) renamed to the HF
/// layout <see cref="Dinov3VisionEncoder.LoadWeights"/> reads, the way <see cref="Dinov2HubKeys"/> does for hub DINOv2. Nothing is copied: the fused QKV
/// projection becomes zero-copy <see cref="Tensor.SliceRows"/> views that keep the fused tensor alive, and every other entry is the caller's tensor under its new
/// name. Used by models that embed a timm DINOv3 under a prefix (Depth Pro 2's <c>encoder.</c>).
/// </summary>
public static class Dinov3TimmKeys
{
    private static readonly string[] QkvNames = ["q_proj", "k_proj", "v_proj"];

    /// <summary>The names timm and VGGT-Omega give the same DINOv3 parts: the learned storage (register) tokens and the two LayerScale vectors.</summary>
    /// <param name="RegisterTokens">The storage tokens, <c>[1, n, hidden]</c>.</param>
    /// <param name="LayerScale1">The attention LayerScale under a block, <c>[hidden]</c>.</param>
    /// <param name="LayerScale2">The MLP LayerScale under a block, <c>[hidden]</c>.</param>
    public sealed record Names(string RegisterTokens, string LayerScale1, string LayerScale2)
    {
        /// <summary>timm's names (Depth Pro 2's encoder).</summary>
        public static Names Timm { get; } = new("reg_token", "gamma_1", "gamma_2");

        /// <summary>VGGT-Omega's own DINOv3 code: <c>storage_tokens</c>, <c>ls1.gamma</c>, <c>ls2.gamma</c>.</summary>
        public static Names VggtOmega { get; } = new("storage_tokens", "ls1.gamma", "ls2.gamma");
    }

    /// <summary>The encoder's weights by HF name.</summary>
    /// <param name="weights">The timm tensors by name.</param>
    /// <param name="prefix">Everything before <c>patch_embed.proj.weight</c> and the other keys, such as <c>encoder.</c>; empty for none.</param>
    /// <param name="preset">The network the weights belong to. <see cref="Dinov2Preset.GatedMlp"/> selects <c>fc1_g</c>/<c>fc1_x</c> (SwiGLU) over <c>fc1</c>,
    /// <see cref="Dinov2Preset.AttentionQkvBias"/> whether the query and value biases are read (fused <c>attn.qkv.bias</c> or timm's separate <c>attn.q_bias</c> and
    /// <c>attn.v_bias</c>; a bias in the file with the flag off is refused), <see cref="Dinov2Preset.HasFinalNorm"/> whether <c>norm.*</c> is read (a final norm in the
    /// file with the flag off is ignored: it changes no output).</param>
    /// <exception cref="InvalidOperationException">A weight is missing or has the wrong shape.</exception>
    /// <exception cref="NotSupportedException">A weight is quantized, or a q/k/v bias does not match the preset.</exception>
    /// <param name="names">The tensor names that differ between timm and VGGT-Omega; timm's by default.</param>
    public static Dictionary<string, Tensor> ToHuggingFace(IReadOnlyDictionary<string, Tensor> weights, string prefix, Dinov2Preset preset, Names? names = null)
    {
        ArgumentNullException.ThrowIfNull(weights);
        ArgumentNullException.ThrowIfNull(prefix);
        ArgumentNullException.ThrowIfNull(preset);
        names ??= Names.Timm;
        int d = preset.HiddenSize, patch = preset.PatchSize;
        Tensor Get(string key, params long[] shape) => Require(weights, prefix + key, shape);

        Dictionary<string, Tensor> result = new(StringComparer.Ordinal)
        {
            ["embeddings.patch_embeddings.weight"] = Get("patch_embed.proj.weight", d, 3, patch, patch),
            ["embeddings.patch_embeddings.bias"] = Get("patch_embed.proj.bias", d),
            ["embeddings.cls_token"] = Get("cls_token", 1, 1, d),
            ["embeddings.register_tokens"] = Get(names.RegisterTokens, 1, preset.NumRegisterTokens, d),
        };
        if (preset.HasFinalNorm)
        {
            result["norm.weight"] = Get("norm.weight", d);
            result["norm.bias"] = Get("norm.bias", d);
        }

        for (int i = 0; i < preset.NumLayers; i++)
            AddBlock(result, weights, $"{prefix}blocks.{i}.", $"layer.{i}.", d, preset.IntermediateSize, preset.GatedMlp, preset.AttentionQkvBias, false, names);
        return result;
    }

    /// <summary>One timm-layout block (<c>norm1</c>, <c>attn.qkv</c>, <c>attn.proj</c>, LayerScale, <c>norm2</c>, <c>mlp</c>) under <paramref name="source"/> added to
    /// <paramref name="result"/> in the HF layout <c>Dinov3Layer</c> reads under <paramref name="target"/>. VGGT-Omega builds more blocks than its ViT from this layout: its
    /// frame and inter-frame blocks (with <paramref name="qkNorm"/>: <c>attn.q_norm</c> and <c>attn.k_norm</c>, a per-head LayerNorm) and the camera head's trunk.</summary>
    /// <param name="source">The checkpoint prefix of the block, ending in a dot.</param>
    /// <param name="target">The HF prefix of the block, ending in a dot.</param>
    /// <param name="qkvBias">Whether the query and value projections have a bias; a file's bias with this off is refused.</param>
    /// <exception cref="InvalidOperationException">A weight is missing or has the wrong shape.</exception>
    /// <exception cref="NotSupportedException">A weight is quantized, a bias does not match <paramref name="qkvBias"/>, or the file masks the key bias differently.</exception>
    public static void AddBlock(IDictionary<string, Tensor> result, IReadOnlyDictionary<string, Tensor> weights, string source, string target, int d, int ff,
        bool gated, bool qkvBias, bool qkNorm, Names names)
    {
        ArgumentNullException.ThrowIfNull(result);
        ArgumentNullException.ThrowIfNull(weights);
        ArgumentNullException.ThrowIfNull(names);
        string timm = source, hf = target;
        Tensor Get(string key, params long[] shape) => Require(weights, timm + key, shape);
        result[hf + "norm1.weight"] = Get("norm1.weight", d);
        result[hf + "norm1.bias"] = Get("norm1.bias", d);
        result[hf + "norm2.weight"] = Get("norm2.weight", d);
        result[hf + "norm2.bias"] = Get("norm2.bias", d);
        result[hf + "attention.o_proj.weight"] = Get("attn.proj.weight", d, d);
        result[hf + "attention.o_proj.bias"] = Get("attn.proj.bias", d);
        result[hf + "layer_scale1.lambda1"] = Get(names.LayerScale1, d);
        result[hf + "layer_scale2.lambda1"] = Get(names.LayerScale2, d);
        result[hf + "mlp.down_proj.weight"] = Get("mlp.fc2.weight", d, ff);
        result[hf + "mlp.down_proj.bias"] = Get("mlp.fc2.bias", d);
        if (gated)
        {
            // timm SwiGLU: act(fc1_g(x)) * fc1_x(x), the gate and the up projection of the HF layout.
            result[hf + "mlp.gate_proj.weight"] = Get("mlp.fc1_g.weight", ff, d);
            result[hf + "mlp.gate_proj.bias"] = Get("mlp.fc1_g.bias", ff);
            result[hf + "mlp.up_proj.weight"] = Get("mlp.fc1_x.weight", ff, d);
            result[hf + "mlp.up_proj.bias"] = Get("mlp.fc1_x.bias", ff);
        }
        else
        {
            result[hf + "mlp.up_proj.weight"] = Get("mlp.fc1.weight", ff, d);
            result[hf + "mlp.up_proj.bias"] = Get("mlp.fc1.bias", ff);
        }

        if (qkNorm)
        {
            int headDim = (int)Require(weights, timm + "attn.q_norm.weight", -1).Shape[0];
            foreach (string norm in new[] { "q_norm", "k_norm" })
            {
                result[$"{hf}attention.{norm}.weight"] = Get($"attn.{norm}.weight", headDim);
                result[$"{hf}attention.{norm}.bias"] = Get($"attn.{norm}.bias", headDim);
            }
        }

        Tensor qkvWeight = Get("attn.qkv.weight", 3 * d, d);
        for (int part = 0; part < 3; part++)
            result[$"{hf}attention.{QkvNames[part]}.weight"] = qkvWeight.SliceRows(part * d, d);

        bool fusedBias = weights.ContainsKey(timm + "attn.qkv.bias");
        bool splitBias = weights.ContainsKey(timm + "attn.q_bias") || weights.ContainsKey(timm + "attn.v_bias");
        if (!qkvBias)
        {
            // A bias in the file means the preset is the wrong one; dropping it silently would load and give wrong numbers.
            if (fusedBias || splitBias)
                throw new NotSupportedException($"timm DINOv3 '{timm}attn' has a q/k/v bias but the preset's attention has none; use a preset with AttentionQkvBias.");
        }
        else if (fusedBias)
        {
            // The key bias is masked in the reference and the HF layout has none, so only the query and value slices are kept.
            Tensor qkvBiasTensor = Get("attn.qkv.bias", 3 * d);
            RequireKeyBiasMasked(weights, timm + "attn.qkv.bias_mask", d);
            result[hf + "attention.q_proj.bias"] = qkvBiasTensor.SliceRows(0, d);
            result[hf + "attention.v_proj.bias"] = qkvBiasTensor.SliceRows(2L * d, d);
        }
        else
        {
            // timm's EVA attention keeps the query and value biases as separate parameters (q_bias, v_bias); k_bias is a non-persistent buffer.
            result[hf + "attention.q_proj.bias"] = Get("attn.q_bias", d);
            result[hf + "attention.v_proj.bias"] = Get("attn.v_bias", d);
        }
    }

    // The shape-checked tensor under a key; a -1 dimension (one only) accepts any length and checks the rank.
    private static Tensor Require(IReadOnlyDictionary<string, Tensor> weights, string key, params long[] shape)
    {
        if (!weights.TryGetValue(key, out Tensor? tensor))
            throw new InvalidOperationException($"timm DINOv3 weight '{key}' is missing.");
        bool any = shape.Length == 1 && shape[0] == -1;
        if (!any && !tensor.Shape.Equals(new TensorShape(shape)))
            throw new InvalidOperationException($"timm DINOv3 weight '{key}' has shape {tensor.Shape}, expected {new TensorShape(shape)}.");
        // Refused here, before the fused q/k/v is sliced: a slice does not carry the scales, so the loader could not tell it was quantized.
        if (tensor.DType != DType.F32 && tensor.QuantInfo is { } quant)
            throw new NotSupportedException($"timm DINOv3 weight '{key}' is {tensor.DType} in {quant.Format}; no quantized weight loads.");
        return tensor;
    }

    // VGGT-Omega stores the key-bias mask as a buffer (1 for the query and value thirds, 0 for the key third). The HF layout drops the key bias, which is
    // only the same computation when the mask is exactly that.
    private static unsafe void RequireKeyBiasMasked(IReadOnlyDictionary<string, Tensor> weights, string maskKey, int d)
    {
        if (!weights.TryGetValue(maskKey, out Tensor? mask))
            return;
        if (mask.DType != DType.F32 || mask.ElementCount != 3L * d)
            throw new NotSupportedException($"'{maskKey}' is not a float32 mask of {3 * d} values.");
        float* m = (float*)mask.DataPointer;
        for (int i = 0; i < 3 * d; i++)
        {
            float want = i >= d && i < 2 * d ? 0f : 1f;
            if (m[i] != want)
                throw new NotSupportedException($"'{maskKey}' is not the query/key/value mask 1/0/1 (value {m[i]} at {i}); the key bias cannot be dropped.");
        }
    }
}
