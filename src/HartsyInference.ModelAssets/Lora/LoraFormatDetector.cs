using HartsyInference.ModelAssets.Lora.Mappers;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.ModelAssets.Lora;

/// <summary>Detects which LoRA naming format a safetensors file uses by inspecting key prefixes. The precedence rules are the return order at the bottom of <see cref="Detect"/>, strongest marker first: a file carrying a recognized wrapper prefix belongs to that wrapper's format, and only a file carrying none of them falls through to the roots-are-canonical bare-DiT reading.</summary>
public static class LoraFormatDetector
{
    /// <summary>Every wrapper prefix an earlier precedence arm claims. A key carrying one of these is that format's business, never the bare-root fallback's — without this exclusion a kohya file whose block roots aren't in any recognized shape would fall through to bare-root and derive `lora_unet_*` keys the converted dict never has.</summary>
    private static readonly string[] _knownWrapperPrefixes =
    [
        "transformer.", "text_encoder.", "diffusion_model.",
        "lora_transformer_", "lora_unet_", "lora_te_", "lora_te1_", "lora_te2_",
    ];

    /// <summary>Returns the detected format, or LoraFormat.Unknown if no rule matches. Rules are checked in fixed precedence order.</summary>
    public static LoraFormat Detect(IReadOnlyDictionary<string, SafeTensorDescriptor> descriptors)
    {
        bool hasDiffusersFlux = false;
        bool hasAiToolkitFlux = false;
        bool hasKohyaFluxBlocks = false;
        bool hasKohyaUnetBlocks = false;
        bool hasKohyaWan = false;
        bool hasDiffusersWan = false;
        bool hasTe2 = false;
        bool hasBareDit = false;
        bool hasComfyBfl = false;
        bool hasZImage = false;
        bool hasDiffusersMiniMaxH3 = false;
        bool hasFlux3 = false;
        bool hasMossImage = false;
        bool hasFibo2 = false;
        bool hasAnima = false;
        bool hasKrea2 = false;
        bool hasAiToolkitMiniMaxH3 = false;
        bool hasIdol = false;
        bool hasLongCat = false;
        bool hasKohyaGeneric = false;
        bool hasYue2 = false;

        foreach (string key in descriptors.Keys)
        {
            // YuE2's fused ComfyUI modules, its nar_ and vae2llm names, and the bare .lora_A suffix: the bare-root arm below would otherwise claim
            // the text_encoders. spelling, and the others have no arm at all.
            if (Yue2LoraMapper.IsDistinctive(key))
            {
                hasYue2 = true;
            }
            // FLUX.3 in any spelling. Its joint stack shares Flux's `single_blocks` / `single_transformer_blocks`
            // roots and wrappers, so the arms below would route it to a Flux mapper whose names it does not have;
            // its own modules (per-mode blocks, stream modulations, embedders) are what claim it, ahead of all of them.
            if (HasLoraSuffix(key) && Flux3LoraMapper.IsDistinctive(key))
            {
                hasFlux3 = true;
            }
            // MOSS-Image in any spelling. Its ComfyUI wrapper (diffusion_model.layers.N…) would otherwise fall to no arm at
            // all, and its kohya names to none either; its own modules claim it ahead of the generic arms.
            if (HasLoraSuffix(key) && MossImageLoraMapper.IsDistinctive(key))
            {
                hasMossImage = true;
            }
            // Fibo 2.0 in either spelling. Its Comfy-wrapped `diffusion_model.layers.N…` roots would otherwise be claimed by the
            // Z-Image arm and its `transformer.` roots by the generic passthrough, which does not rename `to_out.0`.
            if (HasLoraSuffix(key) && Fibo2LoraMapper.IsDistinctive(key))
            {
                hasFibo2 = true;
            }
            // Anima in its dotted spellings. Its `diffusion_model.blocks.N.` roots would otherwise be claimed by the Wan arm, whose
            // rename table mangles the self_attn.q_proj / output_proj / adaln_modulation names Anima uses.
            if (HasLoraSuffix(key) && AnimaLoraMapper.IsDistinctive(key))
            {
                hasAnima = true;
            }
            // LongCat's own state dict. Its prefix is unique, and its lora_up.blocks.N keys carry no suffix the generic arms know.
            if (LongCatLoraMapper.IsDistinctive(key))
            {
                hasLongCat = true;
            }
            // Idol's block modules. Bare `blocks.N.attn.qkv.lora_down.weight` roots would otherwise reach the bare-checkpoint arm below,
            // whose PEFT-only suffix list does not even carry the kohya matrices these files use.
            if (HasLoraSuffix(key) && IdolLoraMapper.IsDistinctive(key))
            {
                hasIdol = true;
            }
            // Krea 2 under its ComfyUI / ai-toolkit wrapper. Its `diffusion_model.blocks.N.` roots would otherwise be claimed by the
            // Wan arm, whose rename table has no attn.wq / attn.gate, so every module would match 0 weights and the LoRA would be refused.
            if (HasLoraSuffix(key) && Krea2LoraMapper.IsDistinctive(key))
            {
                hasKrea2 = true;
            }
            // MiniMax-H3 under ai-toolkit's `diffusion_model.` wrapper. Its `diffusion_model.blocks.N.` roots would otherwise be claimed
            // by the Wan arm below, which labels the file DiffusersWan. The H3-only module names (`attn.qkv_proj`, `mlp.fc1`) claim it.
            if (HasLoraSuffix(key) && MiniMaxH3AiToolkitLoraMapper.IsDistinctive(key))
            {
                hasAiToolkitMiniMaxH3 = true;
            }
            // No wrapper prefix at all — the root IS the checkpoint's own key (MiniMax-H3's published Turbo LoRA:
            // `blocks.0.attn.qkv_proj.lora_A.weight`, `token_refiner.blocks.0.mlp.fc1.lora_B.weight`). Recorded
            // rather than returned so it stays LAST in the precedence list below: "carries a LoRA suffix and no
            // recognized wrapper" is the weakest marker there is and must never win over a real prefix.
            //
            // This used to be an allow-list of block roots (`blocks.`, `transformer_blocks.`, `token_refiner.`,
            // `final_layer.`, `single_transformer_blocks.`), which silently excluded every family that names its
            // blocks something else — `layers.{i}` (Ideogram 4 / ERNIE-Image / Lance), `text_transformer_blocks.` +
            // `visual_transformer_blocks.` (Kandinsky 5), `joint_transformer_blocks.` (AuraFlow),
            // `double_stream_layers.` / `noise_refiner.` / `context_refiner.` (Boogu-Image). A bare-root LoRA for
            // any of those was rejected as Unknown at load. The rule is now the general one the allow-list was
            // approximating, so a family added later needs no detector change at all.
            if (!HasKnownWrapperPrefix(key) && HasLoraSuffix(key))
            {
                hasBareDit = true;
            }
            if (key.StartsWith("token_refiner.refiner_blocks.", StringComparison.Ordinal)
                && key.Contains(".attn.to_", StringComparison.Ordinal) && HasLoraSuffix(key))
            {
                hasDiffusersMiniMaxH3 = true;
            }
            // HuggingFace PEFT diffusers format — the `transformer.`-wrapped counterpart of the bare-root arm
            // above, and the format most community LoRAs actually ship in. The mapper is architecture-agnostic:
            // it strips `transformer.` and passes the body through as the canonical key, so the block root is
            // irrelevant to it and matching on one is a needless narrowing. This was a hard-coded list of three
            // roots (`transformer_blocks.` / `single_transformer_blocks.` / `blocks.`), which rejected — as an
            // undetectable format, at load — every LoRA for a family naming its blocks anything else:
            // `transformer.layers.{i}.*` (Ideogram 4 / ERNIE-Image / Lance), `transformer.text_transformer_blocks.{i}.*`
            // (Kandinsky 5), `transformer.joint_transformer_blocks.{i}.*` (AuraFlow), and so on.
            //
            // The `text_encoder.` arm is the mapper's other recognized wrapper (routed to LoraTarget.ClipL), and
            // belongs to the same format.
            // Comfy Tatami wraps canonical Qwen transformer_blocks in diffusion_model. Keep the more
            // specific Wan, BFL and NextDiT wrappers on their existing mappers.
            if ((key.StartsWith("transformer.", StringComparison.Ordinal)
                    || key.StartsWith("diffusion_model.transformer_blocks.", StringComparison.Ordinal)
                    || key.StartsWith("text_encoder.", StringComparison.Ordinal)) && HasLoraSuffix(key))
            {
                hasDiffusersFlux = true;
            }
            // ComfyUI-style Wan repacks: dotted original-Wan naming under a diffusion_model. prefix
            // (e.g. lightx2v distill LoRAs, Kijai's WanVideo conversions).
            else if (key.StartsWith("diffusion_model.double_blocks.", StringComparison.Ordinal)
                || key.StartsWith("diffusion_model.single_blocks.", StringComparison.Ordinal))
            {
                hasComfyBfl = true;
            }
            else if (key.StartsWith("diffusion_model.blocks.", StringComparison.Ordinal))
            {
                hasDiffusersWan = true;
            }
            // Z-Image / Lumina2 NextDiT under a Comfy wrapper: its three block roots plus the Tongyi
            // attention/FFN vocabulary. Ideogram 4 shares `layers.{i}.feed_forward.w*`, but its own spellings
            // (`attention.o`, `attention.norm_q`) pass through the mapper untouched, so an overlap is inert.
            else if ((key.StartsWith("diffusion_model.layers.", StringComparison.Ordinal)
                    || key.StartsWith("diffusion_model.context_refiner.", StringComparison.Ordinal)
                    || key.StartsWith("diffusion_model.noise_refiner.", StringComparison.Ordinal))
                && (key.Contains(".attention.to_", StringComparison.Ordinal)
                    || key.Contains(".feed_forward.w", StringComparison.Ordinal)))
            {
                hasZImage = true;
            }
            // Bare original-Wan naming (no wrapper prefix): the osantinello Wan-Animate relight conversion.
            // self_attn/cross_attn segments distinguish it from the generic bare-DiT fallback, whose
            // roots-are-canonical rule would derive keys the converted (diffusers-named) dict never has.
            else if (key.StartsWith("blocks.", StringComparison.Ordinal)
                && (key.Contains(".self_attn.", StringComparison.Ordinal) || key.Contains(".cross_attn.", StringComparison.Ordinal)))
            {
                hasDiffusersWan = true;
            }
            else if (key.StartsWith("lora_transformer_", StringComparison.Ordinal))
            {
                hasAiToolkitFlux = true;
            }
            else if (key.StartsWith("lora_unet_double_blocks_", StringComparison.Ordinal)
                || key.StartsWith("lora_unet_single_blocks_", StringComparison.Ordinal))
            {
                hasKohyaFluxBlocks = true;
            }
            // Anima's kohya spelling shares the Wan block root and attention names; its own module names (`self_attn_q_proj`,
            // `mlp_layer1`) claim it first, for the generic kohya mapper that resolves names against the target weights.
            else if (AnimaLoraMapper.IsKohyaSpelling(key))
            {
                hasKohyaGeneric = true;
            }
            // Kohya/musubi-tuner Wan: flat `blocks_{i}` (no down/up/mid/double/single) with the Wan
            // attention names as the distinguishing marker.
            else if (key.StartsWith("lora_unet_blocks_", StringComparison.Ordinal)
                && (key.Contains("self_attn", StringComparison.Ordinal) || key.Contains("cross_attn", StringComparison.Ordinal)))
            {
                hasKohyaWan = true;
            }
            else if (key.StartsWith("lora_unet_down_blocks_", StringComparison.Ordinal)
                || key.StartsWith("lora_unet_up_blocks_", StringComparison.Ordinal)
                || key.StartsWith("lora_unet_mid_block_", StringComparison.Ordinal))
            {
                hasKohyaUnetBlocks = true;
            }
            // sd-scripts emits these LDM block names for most SD1.5/SDXL LoRAs; the diffusers spellings above are the minority.
            else if (key.StartsWith("lora_unet_input_blocks_", StringComparison.Ordinal)
                || key.StartsWith("lora_unet_output_blocks_", StringComparison.Ordinal)
                || key.StartsWith("lora_unet_middle_block_", StringComparison.Ordinal))
            {
                hasKohyaUnetBlocks = true;
            }
            // Any other `lora_unet_` module: only the target model's weight names can say what it is (see KohyaUnderscoreIndex).
            else if (key.StartsWith("lora_unet_", StringComparison.Ordinal) && HasLoraSuffix(key))
            {
                hasKohyaGeneric = true;
            }

            if (key.StartsWith("lora_te2_", StringComparison.Ordinal))
            {
                hasTe2 = true;
            }
        }

        if (hasLongCat) return LoraFormat.LongCat;
        if (hasYue2) return LoraFormat.Yue2;
        if (hasFlux3) return LoraFormat.Flux3;
        // FLUX.2 shares FLUX.1's wrappers and most of its names; the Flux arms below would cut its 9·H linear1 as FLUX.1's 7·H.
        if (Flux2LoraMapper.IsFlux2(descriptors)) return LoraFormat.Flux2;
        if (hasMossImage) return LoraFormat.MossImage;
        if (hasFibo2) return LoraFormat.Fibo2;
        if (hasAnima) return LoraFormat.Anima;
        if (hasIdol) return LoraFormat.Idol;
        if (hasKrea2) return LoraFormat.Krea2;
        if (hasAiToolkitMiniMaxH3) return LoraFormat.AiToolkitMiniMaxH3;
        if (hasDiffusersFlux) return LoraFormat.DiffusersFlux;
        if (hasComfyBfl) return LoraFormat.ComfyBflDit;
        if (hasZImage) return LoraFormat.ComfyZImageDit;
        if (hasDiffusersWan) return LoraFormat.DiffusersWan;
        if (hasKohyaWan) return LoraFormat.KohyaWan;
        if (hasAiToolkitFlux) return LoraFormat.AiToolkitFlux;
        if (hasKohyaFluxBlocks) return LoraFormat.KohyaFlux;
        if (hasKohyaUnetBlocks && hasTe2) return LoraFormat.KohyaSdxl;
        if (hasKohyaUnetBlocks) return LoraFormat.KohyaSd15;
        if (hasDiffusersMiniMaxH3) return LoraFormat.DiffusersMiniMaxH3;
        if (hasBareDit) return LoraFormat.DiffusersBareDit;
        if (hasKohyaGeneric) return LoraFormat.KohyaGeneric;

        return LoraFormat.Unknown;
    }

    /// <summary>Whether <paramref name="key"/> starts with any prefix an earlier-precedence format owns.</summary>
    private static bool HasKnownWrapperPrefix(string key)
    {
        foreach (string prefix in _knownWrapperPrefixes)
        {
            if (key.StartsWith(prefix, StringComparison.Ordinal))
            {
                return true;
            }
        }
        return false;
    }

    /// <summary>Whether <paramref name="key"/> ends with a decomposition-matrix suffix — PEFT (<c>.lora_A</c>/<c>.lora_B</c>), kohya (<c>.lora_down</c>/<c>.lora_up</c>) or LyCORIS (<c>.hada_*</c>/<c>.lokr_*</c>). Routing through <see cref="LoraRoleSuffix"/> is what makes a LyCORIS file detectable for every family here: the prefix arms above decide the family, and the suffix vocabulary decides only whether the key is a LoRA matrix at all.</summary>
    /// <remarks>Scalar companions (<c>.alpha</c>, <c>.dora_scale</c>) and full-weight diffs are deliberately excluded:
    /// a file whose only marker on a root is a scalar is not evidence that the root carries an adapter, and the
    /// bare-root arm below would otherwise claim it.</remarks>
    private static bool HasLoraSuffix(string key) =>
        LoraRoleSuffix.TryStrip(key, out _, out LoraRole role) && LoraRoleSuffix.IsDecompositionMatrix(role);
}
