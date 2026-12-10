using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.CheckpointConverters.Utils;

namespace HartsyInference.ModelAssets.CheckpointConverters;

/// <summary>Converts single-file Flux checkpoints (BFL / ComfyUI format) to diffusers-format weight dictionaries. Handles fused QKV splitting for double-stream blocks and fused linear1 splitting for single-stream blocks.</summary>
public sealed class FluxCheckpointConverter
{
    /// <summary>Result of converting a single-file Flux checkpoint into per-component weight dictionaries.</summary>
    public sealed class ConvertedWeights
    {
        /// <summary>Flux transformer weights in diffusers format.</summary>
        public required Dictionary<string, Tensor> Transformer { get; init; }

        /// <summary>CLIP-L text encoder weights.</summary>
        public required Dictionary<string, Tensor> ClipL { get; init; }

        /// <summary>T5-XXL text encoder weights.</summary>
        public required Dictionary<string, Tensor> T5 { get; init; }

        /// <summary>VAE weights in diffusers format.</summary>
        public required Dictionary<string, Tensor> Vae { get; init; }
    }

    /// <summary>Hidden size of Flux.1 (3072), used when the checkpoint carries no <c>img_in.weight</c> to read it from.</summary>
    private const int DefaultHiddenSize = 3072;

    /// <summary>Converts a single-file Flux checkpoint into separate per-component weight dictionaries. Auto-detects BFL vs diffusers format.</summary>
    /// <remarks>Quantization companions are expected to be folded already — <see cref="Checkpoints.CheckpointSource"/>
    /// does it before any converter runs, because this converter renames <c>.weight</c> and splits fused projections
    /// without renaming <c>.weight_scale</c>, so folding after the rename drops the scale silently.</remarks>
    /// <param name="timeEmbedKeyPrefix">Where the timestep embedder lands in the diffusers names: <c>time_text_embed</c> (Flux, Ovis-Image) or <c>time_embed</c> (LongCat-Image).</param>
    public static ConvertedWeights Convert(IReadOnlyDictionary<string, Tensor> allWeights, string timeEmbedKeyPrefix = "time_text_embed")
    {
        CheckpointConvertUtils.RequireFoldedCompanions(allWeights, nameof(FluxCheckpointConverter));
        Dictionary<string, Tensor> transformer = new(4000);
        Dictionary<string, Tensor> clipL = new(200);
        Dictionary<string, Tensor> t5 = new(800);
        Dictionary<string, Tensor> vae = new(250);

        // Detect format: BFL uses "double_blocks", diffusers uses "transformer_blocks"
        bool isBflFormat = false;
        foreach (string key in allWeights.Keys)
        {
            if (key.StartsWith("double_blocks.", StringComparison.Ordinal) ||
                key.StartsWith("model.diffusion_model.double_blocks.", StringComparison.Ordinal))
            {
                isBflFormat = true;
                break;
            }
        }

        int hidden = isBflFormat ? ReadHiddenSize(allWeights) : DefaultHiddenSize;

        foreach (KeyValuePair<string, Tensor> kvp in allWeights)
        {
            string key = kvp.Key;
            Tensor tensor = kvp.Value;

            if (isBflFormat)
            {
                // BFL format: model.diffusion_model.* prefix or bare keys
                string bflKey = key;
                if (key.StartsWith("model.diffusion_model.", StringComparison.Ordinal))
                    bflKey = key["model.diffusion_model.".Length..];

                if (bflKey.StartsWith("double_blocks.", StringComparison.Ordinal) ||
                    bflKey.StartsWith("single_blocks.", StringComparison.Ordinal) ||
                    bflKey.StartsWith("img_in.", StringComparison.Ordinal) ||
                    bflKey.StartsWith("txt_in.", StringComparison.Ordinal) ||
                    bflKey.StartsWith("txt_norm.", StringComparison.Ordinal) ||
                    bflKey.StartsWith("time_in.", StringComparison.Ordinal) ||
                    bflKey.StartsWith("vector_in.", StringComparison.Ordinal) ||
                    bflKey.StartsWith("guidance_in.", StringComparison.Ordinal) ||
                    bflKey.StartsWith("final_layer.", StringComparison.Ordinal))
                {
                    ConvertBflTransformerKey(bflKey, tensor, hidden, transformer, timeEmbedKeyPrefix);
                }
                else if (key.StartsWith("text_encoders.clip_l.", StringComparison.Ordinal) ||
                         key.StartsWith("conditioner.embedders.0.", StringComparison.Ordinal))
                {
                    ConvertClipL(key, tensor, clipL);
                }
                else if (key.StartsWith("text_encoders.t5xxl.", StringComparison.Ordinal))
                {
                    ConvertT5(key, tensor, t5);
                }
                else if (key.StartsWith("vae.", StringComparison.Ordinal) ||
                         key.StartsWith("first_stage_model.", StringComparison.Ordinal))
                {
                    ConvertVae(key, tensor, vae);
                }
            }
            else
            {
                // Diffusers format: keys are already in the expected naming
                if (key.StartsWith("context_embedder_norm.", StringComparison.Ordinal))
                    throw new NotSupportedException(
                        "Ovis-Image checkpoints are read in the BFL / ComfyUI single-file layout (double_blocks.*, txt_norm.scale); the diffusers folder layout with its fused ff.net.0.proj is not supported.");
                if (key.StartsWith("transformer_blocks.", StringComparison.Ordinal) ||
                    key.StartsWith("single_transformer_blocks.", StringComparison.Ordinal) ||
                    key.StartsWith("x_embedder.", StringComparison.Ordinal) ||
                    key.StartsWith("context_embedder.", StringComparison.Ordinal) ||
                    key.StartsWith("time_text_embed.", StringComparison.Ordinal) ||
                    key.StartsWith("time_embed.", StringComparison.Ordinal) ||
                    key.StartsWith("norm_out.", StringComparison.Ordinal) ||
                    key.StartsWith("proj_out.", StringComparison.Ordinal))
                {
                    transformer[key] = tensor;
                }
                else if (key.StartsWith("text_encoder.", StringComparison.Ordinal))
                {
                    clipL[key["text_encoder.".Length..]] = tensor;
                }
                else if (key.StartsWith("text_encoder_2.", StringComparison.Ordinal))
                {
                    t5[key["text_encoder_2.".Length..]] = tensor;
                }
            }
        }

        return new ConvertedWeights
        {
            Transformer = transformer,
            ClipL = clipL,
            T5 = t5,
            Vae = vae,
        };
    }

    /// <summary>The model width, from the image input projection's row count (<c>img_in.weight</c> is <c>[hidden, in_channels]</c>). It sizes every fused-projection split, so a narrower-than-Flux.1 transformer converts too.</summary>
    private static int ReadHiddenSize(IReadOnlyDictionary<string, Tensor> allWeights)
    {
        foreach (KeyValuePair<string, Tensor> kvp in allWeights)
        {
            if (kvp.Key is "img_in.weight" or "model.diffusion_model.img_in.weight")
                return (int)kvp.Value.Shape[0];
        }
        return DefaultHiddenSize;
    }

    // ── BFL Transformer Key Conversion ──────────────────────────────────────────

    private static void ConvertBflTransformerKey(string bflKey, Tensor tensor, int hidden, Dictionary<string, Tensor> output, string timeEmbedKeyPrefix)
    {
        // Ovis-Image: RMSNorm over the text features before txt_in (diffusers name context_embedder_norm).
        if (bflKey.StartsWith("txt_norm.", StringComparison.Ordinal))
        {
            output["context_embedder_norm.weight"] = tensor;
            return;
        }

        if (bflKey.StartsWith("img_in.", StringComparison.Ordinal))
        {
            output["x_embedder." + bflKey["img_in.".Length..]] = tensor;
            return;
        }

        if (bflKey.StartsWith("txt_in.", StringComparison.Ordinal))
        {
            output["context_embedder." + bflKey["txt_in.".Length..]] = tensor;
            return;
        }

        // Timestep embedder
        if (bflKey.StartsWith("time_in.", StringComparison.Ordinal))
        {
            ConvertEmbedderKey(bflKey["time_in.".Length..], timeEmbedKeyPrefix + ".timestep_embedder", tensor, output);
            return;
        }

        // Pooled text (CLIP) embedder
        if (bflKey.StartsWith("vector_in.", StringComparison.Ordinal))
        {
            ConvertEmbedderKey(bflKey["vector_in.".Length..], "time_text_embed.text_embedder", tensor, output);
            return;
        }

        // Guidance embedder (Dev only)
        if (bflKey.StartsWith("guidance_in.", StringComparison.Ordinal))
        {
            ConvertEmbedderKey(bflKey["guidance_in.".Length..], "time_text_embed.guidance_embedder", tensor, output);
            return;
        }

        if (bflKey.StartsWith("final_layer.", StringComparison.Ordinal))
        {
            ConvertFinalLayerKey(bflKey["final_layer.".Length..], tensor, output);
            return;
        }

        if (bflKey.StartsWith("double_blocks.", StringComparison.Ordinal))
        {
            ConvertDoubleBlockKey(bflKey["double_blocks.".Length..], tensor, hidden, output);
            return;
        }

        if (bflKey.StartsWith("single_blocks.", StringComparison.Ordinal))
        {
            ConvertSingleBlockKey(bflKey["single_blocks.".Length..], tensor, hidden, output);
            return;
        }
    }

    /// <summary>Converts BFL embedder key (in_layer/out_layer) to diffusers format (linear_1/linear_2).</summary>
    private static void ConvertEmbedderKey(string rest, string diffusersPrefix, Tensor tensor, Dictionary<string, Tensor> output)
    {
        if (rest.StartsWith("in_layer.", StringComparison.Ordinal))
        {
            output[$"{diffusersPrefix}.linear_1.{rest["in_layer.".Length..]}"] = tensor;
        }
        else if (rest.StartsWith("out_layer.", StringComparison.Ordinal))
        {
            output[$"{diffusersPrefix}.linear_2.{rest["out_layer.".Length..]}"] = tensor;
        }
    }

    private static void ConvertFinalLayerKey(string rest, Tensor tensor, Dictionary<string, Tensor> output)
    {
        if (rest.StartsWith("adaLN_modulation.1.", StringComparison.Ordinal))
        {
            // BFL final-layer chunks the modulation as [shift, scale] (rows 0..H = shift, H..2H = scale)
            // and applies (1 + scale) * norm(x) + shift. Diffusers' AdaLayerNormContinuous chunks as
            // [scale, shift] instead. Our C# transformer's final layer matches the diffusers convention
            // (modParams[0..dim] = scale, modParams[dim..2*dim] = shift), so BFL weights need their
            // halves swapped along dim 0 to match. See diffusers' convert_flux_to_diffusers.py
            // `swap_scale_shift`.
            Tensor swapped = CheckpointConvertUtils.SwapScaleShiftHalves(tensor);
            output["norm_out.linear." + rest["adaLN_modulation.1.".Length..]] = swapped;
            return;
        }
        if (rest.StartsWith("linear.", StringComparison.Ordinal))
        {
            output["proj_out." + rest["linear.".Length..]] = tensor;
            return;
        }
    }

    private static void ConvertDoubleBlockKey(string rest, Tensor tensor, int hidden, Dictionary<string, Tensor> output)
    {
        // Parse block index: "{i}.img_mod.lin.*" etc.
        int firstDot = rest.IndexOf('.');
        if (firstDot < 0) return;
        string blockIdxStr = rest[..firstDot];
        string afterBlockIdx = rest[(firstDot + 1)..];
        string prefix = $"transformer_blocks.{blockIdxStr}";

        // Image modulation
        if (afterBlockIdx.StartsWith("img_mod.lin.", StringComparison.Ordinal))
        {
            output[$"{prefix}.norm1.linear.{afterBlockIdx["img_mod.lin.".Length..]}"] = tensor;
            return;
        }

        // Text modulation
        if (afterBlockIdx.StartsWith("txt_mod.lin.", StringComparison.Ordinal))
        {
            output[$"{prefix}.norm1_context.linear.{afterBlockIdx["txt_mod.lin.".Length..]}"] = tensor;
            return;
        }

        // Image attention
        if (afterBlockIdx.StartsWith("img_attn.", StringComparison.Ordinal))
        {
            ConvertDoubleBlockImgAttn(prefix, afterBlockIdx["img_attn.".Length..], tensor, hidden, output);
            return;
        }

        // Text attention
        if (afterBlockIdx.StartsWith("txt_attn.", StringComparison.Ordinal))
        {
            ConvertDoubleBlockTxtAttn(prefix, afterBlockIdx["txt_attn.".Length..], tensor, hidden, output);
            return;
        }

        // Image MLP: img_mlp.0 → ff.net.0.proj, img_mlp.2 → ff.net.2
        if (afterBlockIdx.StartsWith("img_mlp.", StringComparison.Ordinal))
        {
            ConvertMlpKey(prefix, afterBlockIdx["img_mlp.".Length..], "ff", tensor, output);
            return;
        }

        // Text MLP: txt_mlp.0 → ff_context.net.0.proj, txt_mlp.2 → ff_context.net.2
        if (afterBlockIdx.StartsWith("txt_mlp.", StringComparison.Ordinal))
        {
            ConvertMlpKey(prefix, afterBlockIdx["txt_mlp.".Length..], "ff_context", tensor, output);
            return;
        }
    }

    private static void ConvertDoubleBlockImgAttn(string prefix, string rest, Tensor tensor, int hidden, Dictionary<string, Tensor> output)
    {
        // Fused QKV → split
        if (rest == "qkv.weight")
        {
            CheckpointConvertUtils.SplitQkvWeight(tensor, hidden, prefix, "attn.to_q", "attn.to_k", "attn.to_v", output);
            return;
        }
        if (rest == "qkv.bias")
        {
            CheckpointConvertUtils.SplitQkvBias(tensor, hidden, prefix, "attn.to_q", "attn.to_k", "attn.to_v", output);
            return;
        }

        if (rest.StartsWith("proj.", StringComparison.Ordinal))
        {
            output[$"{prefix}.attn.to_out.0.{rest["proj.".Length..]}"] = tensor;
            return;
        }

        // QK-norm (BFL norm_q.weight, original norm.query_norm.scale, or ComfyUI repacks that name it norm.query_norm.weight, e.g. LongCat-Image)
        if (rest == "norm_q.weight" || rest == "norm.query_norm.scale" || rest == "norm.query_norm.weight")
        {
            output[$"{prefix}.attn.norm_q.weight"] = tensor;
            return;
        }
        if (rest == "norm_k.weight" || rest == "norm.key_norm.scale" || rest == "norm.key_norm.weight")
        {
            output[$"{prefix}.attn.norm_k.weight"] = tensor;
            return;
        }
    }

    private static void ConvertDoubleBlockTxtAttn(string prefix, string rest, Tensor tensor, int hidden, Dictionary<string, Tensor> output)
    {
        // Fused QKV → split
        if (rest == "qkv.weight")
        {
            CheckpointConvertUtils.SplitQkvWeight(tensor, hidden, prefix, "attn.add_q_proj", "attn.add_k_proj", "attn.add_v_proj", output);
            return;
        }
        if (rest == "qkv.bias")
        {
            CheckpointConvertUtils.SplitQkvBias(tensor, hidden, prefix, "attn.add_q_proj", "attn.add_k_proj", "attn.add_v_proj", output);
            return;
        }

        if (rest.StartsWith("proj.", StringComparison.Ordinal))
        {
            output[$"{prefix}.attn.to_add_out.{rest["proj.".Length..]}"] = tensor;
            return;
        }

        // QK-norm (BFL norm_q.weight, original norm.query_norm.scale, or ComfyUI repacks that name it norm.query_norm.weight, e.g. LongCat-Image)
        if (rest == "norm_q.weight" || rest == "norm.query_norm.scale" || rest == "norm.query_norm.weight")
        {
            output[$"{prefix}.attn.norm_added_q.weight"] = tensor;
            return;
        }
        if (rest == "norm_k.weight" || rest == "norm.key_norm.scale" || rest == "norm.key_norm.weight")
        {
            output[$"{prefix}.attn.norm_added_k.weight"] = tensor;
            return;
        }
    }

    private static void ConvertSingleBlockKey(string rest, Tensor tensor, int hidden, Dictionary<string, Tensor> output)
    {
        // Parse block index: "{i}.linear1.weight" etc.
        int firstDot = rest.IndexOf('.');
        if (firstDot < 0) return;
        string blockIdxStr = rest[..firstDot];
        string afterBlockIdx = rest[(firstDot + 1)..];
        string prefix = $"single_transformer_blocks.{blockIdxStr}";

        // Modulation
        if (afterBlockIdx.StartsWith("modulation.lin.", StringComparison.Ordinal))
        {
            output[$"{prefix}.norm.linear.{afterBlockIdx["modulation.lin.".Length..]}"] = tensor;
            return;
        }

        // Fused linear1: [3*hidden + mlp rows, hidden]; SplitSingleLinear1Weight handles the two layouts.
        if (afterBlockIdx == "linear1.weight")
        {
            SplitSingleLinear1Weight(tensor, prefix, hidden, output);
            return;
        }
        if (afterBlockIdx == "linear1.bias")
        {
            SplitSingleLinear1Bias(tensor, prefix, hidden, output);
            return;
        }

        // linear2 → proj_out
        if (afterBlockIdx.StartsWith("linear2.", StringComparison.Ordinal))
        {
            output[$"{prefix}.proj_out.{afterBlockIdx["linear2.".Length..]}"] = tensor;
            return;
        }

        // QK-norm
        if (afterBlockIdx == "norm.query_norm.scale" || afterBlockIdx == "norm.query_norm.weight")
        {
            output[$"{prefix}.attn.norm_q.weight"] = tensor;
            return;
        }
        if (afterBlockIdx == "norm.key_norm.scale" || afterBlockIdx == "norm.key_norm.weight")
        {
            output[$"{prefix}.attn.norm_k.weight"] = tensor;
            return;
        }
    }

    /// <summary>Converts BFL MLP key format to diffusers. BFL: img_mlp.0.weight → ff.net.0.proj.weight, img_mlp.2.weight → ff.net.2.weight.</summary>
    private static void ConvertMlpKey(string prefix, string rest, string ffName, Tensor tensor, Dictionary<string, Tensor> output)
    {
        // Ovis-Image: gated MLP with separate projections (gate_proj / up_proj / down_proj), kept split under their own names.
        if (rest.StartsWith("gate_proj.", StringComparison.Ordinal) || rest.StartsWith("up_proj.", StringComparison.Ordinal)
            || rest.StartsWith("down_proj.", StringComparison.Ordinal))
        {
            output[$"{prefix}.{ffName}.{rest}"] = tensor;
            return;
        }

        // rest is like "0.weight", "0.bias", "2.weight", "2.bias"
        if (rest.StartsWith("0.", StringComparison.Ordinal))
        {
            output[$"{prefix}.{ffName}.net.0.proj.{rest[2..]}"] = tensor;
        }
        else if (rest.StartsWith("2.", StringComparison.Ordinal))
        {
            output[$"{prefix}.{ffName}.net.2.{rest[2..]}"] = tensor;
        }
    }


    // ── QKV Splitting ──────────────────────────────────────────

    /// <summary>Splits the single-stream fused <c>linear1</c> weight into Q, K, V and the MLP input projection(s), carrying the fused tensor's quantization companions onto each. Flux.1's <c>[3*hidden + 4*hidden, hidden]</c> gives one GELU <c>proj_mlp</c>; Ovis-Image's <c>[3*hidden + 2*4*hidden, hidden]</c> gives <c>proj_mlp_up</c> (first half) and <c>proj_mlp_gate</c> (second half). The layout is read from the row count, not assumed.</summary>
    private static void SplitSingleLinear1Weight(Tensor fused, string prefix, int hidden, Dictionary<string, Tensor> output)
        => PublishSplit(fused, prefix, "weight", hidden, output);

    /// <summary>Splits the single-stream fused <c>linear1</c> bias the same way as its weight.</summary>
    private static void SplitSingleLinear1Bias(Tensor fused, string prefix, int hidden, Dictionary<string, Tensor> output)
        => PublishSplit(fused, prefix, "bias", hidden, output);

    private static void PublishSplit(Tensor fused, string prefix, string suffix, int hidden, Dictionary<string, Tensor> output)
    {
        int mlpRows = (int)fused.Shape[0] - 3 * hidden;
        int gelu = 4 * hidden;
        if (mlpRows != gelu && mlpRows != 2 * gelu)
            throw new NotSupportedException(
                $"Flux single-block linear1 '{prefix}.{suffix}' has {fused.Shape[0]} rows: expected 3*{hidden} plus {gelu} (GELU MLP) or {2 * gelu} (gated MLP).");
        bool gated = mlpRows == 2 * gelu;
        string[] keys = gated
            ? [$"{prefix}.attn.to_q.{suffix}", $"{prefix}.attn.to_k.{suffix}", $"{prefix}.attn.to_v.{suffix}",
               $"{prefix}.proj_mlp_up.{suffix}", $"{prefix}.proj_mlp_gate.{suffix}"]
            : [$"{prefix}.attn.to_q.{suffix}", $"{prefix}.attn.to_k.{suffix}", $"{prefix}.attn.to_v.{suffix}",
               $"{prefix}.proj_mlp.{suffix}"];
        int[] rows = gated ? [hidden, hidden, hidden, gelu, gelu] : [hidden, hidden, hidden, gelu];
        Tensor[] pieces = CheckpointConvertUtils.SplitRows(fused, rows, keys);
        for (int i = 0; i < keys.Length; i++) output[keys[i]] = pieces[i];
    }


    // ── CLIP-L Key Conversion ──────────────────────────────────────────

    private static void ConvertClipL(string key, Tensor tensor, Dictionary<string, Tensor> clipL)
    {
        // ComfyUI: text_encoders.clip_l.transformer.text_model.* → text_model.*
        if (key.StartsWith("text_encoders.clip_l.transformer.", StringComparison.Ordinal))
        {
            string rest = key["text_encoders.clip_l.transformer.".Length..];
            if (rest.EndsWith("position_ids", StringComparison.Ordinal)) return;
            clipL[rest] = tensor;
            return;
        }

        // Stability: conditioner.embedders.0.transformer.text_model.* → text_model.*
        if (key.StartsWith("conditioner.embedders.0.transformer.", StringComparison.Ordinal))
        {
            string rest = key["conditioner.embedders.0.transformer.".Length..];
            if (rest.EndsWith("position_ids", StringComparison.Ordinal)) return;
            clipL[rest] = tensor;
        }
    }


    // ── T5 Key Conversion ──────────────────────────────────────────

    private static void ConvertT5(string key, Tensor tensor, Dictionary<string, Tensor> t5)
    {
        // text_encoders.t5xxl.transformer.* → *
        string prefix = "text_encoders.t5xxl.transformer.";
        if (!key.StartsWith(prefix, StringComparison.Ordinal)) return;
        string rest = key[prefix.Length..];
        t5[rest] = tensor;
    }


    // ── VAE Key Conversion ──────────────────────────────────────────

    private static void ConvertVae(string key, Tensor tensor, Dictionary<string, Tensor> vae)
    {
        string ldmKey;
        if (key.StartsWith("first_stage_model.", StringComparison.Ordinal))
            ldmKey = key["first_stage_model.".Length..];
        else if (key.StartsWith("vae.", StringComparison.Ordinal))
            ldmKey = key["vae.".Length..];
        else
            return;

        string? diffusersKey = CheckpointConvertUtils.ConvertVaeKey(ldmKey);
        if (diffusersKey is not null)
            vae[diffusersKey] = tensor;
    }


    /// <summary>Auto-detects model depth from transformer weights by counting block prefixes.</summary>
    public static (int doubleBlocks, int singleBlocks, bool hasGuidance) DetectArchitecture(
        Dictionary<string, Tensor> transformerWeights)
    {
        int maxDouble = -1;
        int maxSingle = -1;
        bool hasGuidance = false;

        foreach (string key in transformerWeights.Keys)
        {
            if (key.StartsWith("transformer_blocks.", StringComparison.Ordinal))
            {
                string afterPrefix = key["transformer_blocks.".Length..];
                int dot = afterPrefix.IndexOf('.');
                if (dot > 0 && int.TryParse(afterPrefix[..dot], out int blockIdx) && blockIdx > maxDouble)
                    maxDouble = blockIdx;
            }
            else if (key.StartsWith("single_transformer_blocks.", StringComparison.Ordinal))
            {
                string afterPrefix = key["single_transformer_blocks.".Length..];
                int dot = afterPrefix.IndexOf('.');
                if (dot > 0 && int.TryParse(afterPrefix[..dot], out int blockIdx) && blockIdx > maxSingle)
                    maxSingle = blockIdx;
            }
            else if (key.StartsWith("time_text_embed.guidance_embedder", StringComparison.Ordinal))
            {
                hasGuidance = true;
            }
        }

        return (maxDouble + 1, maxSingle + 1, hasGuidance);
    }
}
