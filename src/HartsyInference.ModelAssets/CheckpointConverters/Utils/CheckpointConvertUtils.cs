using System.Runtime.CompilerServices;
using System.Text;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Numerics;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.BlockScale;
using HartsyInference.ModelAssets.Nvfp4;
using HartsyInference.ModelAssets.Quant;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.ModelAssets.CheckpointConverters.Utils;

/// <summary>Shared utilities for converting LDM/CompVis checkpoint keys to diffusers format. Used by model-specific converters.</summary>
public static unsafe class CheckpointConvertUtils
{
    /// <summary>Rewrites split diffusers-style attention in place: row-concats <c>{p}.to_q/to_k/to_v.weight</c> into
    /// <c>{p}.qkv.weight</c> and renames <c>to_out.0</c>, <c>norm_q</c> and <c>norm_k</c> to <c>out</c>, <c>q_norm</c> and
    /// <c>k_norm</c>, the fused layout <c>ZImageTransformer</c> loads. Every key ending in <c>.attention.to_q.weight</c> is
    /// fused, so pass a dictionary that holds only the transformer's layers. Quantized or mixed-dtype Q/K/V are refused here.</summary>
    /// <param name="weights">The transformer's weights, rewritten in place.</param>
    /// <param name="outputName">What the fused layout calls the output projection.</param>
    /// <param name="queryNormName">What the fused layout calls the query norm.</param>
    /// <param name="keyNormName">What the fused layout calls the key norm.</param>
    /// <returns>The fused weights this allocated, for the caller to dispose.</returns>
    public static IReadOnlyList<Tensor> FuseSplitAttention(Dictionary<string, Tensor> weights, string outputName = "out",
        string queryNormName = "q_norm", string keyNormName = "k_norm")
    {
        List<Tensor> created = new();
        List<string> qKeys = new();
        foreach (string key in weights.Keys)
            if (key.EndsWith(".attention.to_q.weight", StringComparison.Ordinal))
                qKeys.Add(key);

        foreach (string qKey in qKeys)
        {
            string prefix = qKey[..^"to_q.weight".Length];
            Tensor q = weights[qKey];
            Tensor k = weights[prefix + "to_k.weight"];
            Tensor v = weights[prefix + "to_v.weight"];
            // Refused before anything is allocated: an int8_tensorwise weight's scales are indexed by output row, so
            // a concatenation along dim 0 would need its scales concatenated too, and keeping only Q's would run K
            // and V at the wrong magnitude with no symptom until the image comes out as noise.
            if (q.QuantInfo is not null || k.QuantInfo is not null || v.QuantInfo is not null)
            {
                throw new NotSupportedException(
                    $"'{prefix}' ships split attention in {q.QuantInfo?.Format ?? "a per-row quantized"} "
                    + "format, whose per-row scales cannot be fused here. Use a build with fused qkv weights.");
            }
            if (q.Fp8ScaleFactor != k.Fp8ScaleFactor || q.Fp8ScaleFactor != v.Fp8ScaleFactor)
            {
                throw new NotSupportedException(
                    $"'{prefix}' has per-tensor fp8 scales that differ across Q/K/V "
                    + $"({q.Fp8ScaleFactor}/{k.Fp8ScaleFactor}/{v.Fp8ScaleFactor}); one fused weight carries only one.");
            }
            if (q.DType != k.DType || q.DType != v.DType)
            {
                throw new NotSupportedException(
                    $"'{prefix}' stores Q/K/V in three different dtypes "
                    + $"({q.DType.Name}/{k.DType.Name}/{v.DType.Name}); one fused weight declares one encoding, so "
                    + "concatenating their bytes would produce a tensor nothing can decode.");
            }
            // Block quants pack fixed-size blocks that never span a row, so the concatenation is byte-exact only
            // while each row is a whole number of blocks — which SliceByteCount validates.
            long qBytes = SliceByteCount(q, q.ElementCount);
            long kBytes = SliceByteCount(k, k.ElementCount);
            long vBytes = SliceByteCount(v, v.ElementCount);
            Tensor fused = new Tensor(new TensorShape(q.Shape[0] + k.Shape[0] + v.Shape[0], q.Shape[1]), q.DType);
            fused.Fp8ScaleFactor = q.Fp8ScaleFactor;
            fused.Fp8InputScaleFactor = q.Fp8InputScaleFactor;
            // One fused weight takes one route: if any part is kept off the native fp8 GEMM, all of it is.
            fused.SkipNativeFp8Gemm = q.SkipNativeFp8Gemm || k.SkipNativeFp8Gemm || v.SkipNativeFp8Gemm;
            long fusedBytes = SliceByteCount(fused, fused.ElementCount);
            byte* dst = (byte*)fused.DataPointer;
            Buffer.MemoryCopy((void*)q.DataPointer, dst, fusedBytes, qBytes);
            Buffer.MemoryCopy((void*)k.DataPointer, dst + qBytes, fusedBytes - qBytes, kBytes);
            Buffer.MemoryCopy((void*)v.DataPointer, dst + qBytes + kBytes, fusedBytes - qBytes - kBytes, vBytes);
            created.Add(fused);
            weights[prefix + "qkv.weight"] = fused;
            weights.Remove(qKey);
            weights.Remove(prefix + "to_k.weight");
            weights.Remove(prefix + "to_v.weight");

            if (weights.Remove(prefix + "to_out.0.weight", out Tensor? outW)) weights[$"{prefix}{outputName}.weight"] = outW;
            if (weights.Remove(prefix + "norm_q.weight", out Tensor? nq)) weights[$"{prefix}{queryNormName}.weight"] = nq;
            if (weights.Remove(prefix + "norm_k.weight", out Tensor? nk)) weights[$"{prefix}{keyNormName}.weight"] = nk;
        }
        return created;
    }

    // ── UNet Shared ──────────────────────────────────────────

    /// <summary>Converts LDM ResNet sub-keys to diffusers format. Shared across all Stable Diffusion variants.</summary>
    /// <remarks>in_layers.0→norm1, in_layers.2→conv1, emb_layers.1→time_emb_proj, out_layers.0→norm2, out_layers.3→conv2, skip_connection→conv_shortcut.</remarks>
    public static string ConvertResNetSubKey(string ldmSubKey)
    {
        if (ldmSubKey.StartsWith("in_layers.0."))
            return "norm1." + ldmSubKey["in_layers.0.".Length..];
        if (ldmSubKey.StartsWith("in_layers.2."))
            return "conv1." + ldmSubKey["in_layers.2.".Length..];
        if (ldmSubKey.StartsWith("emb_layers.1."))
            return "time_emb_proj." + ldmSubKey["emb_layers.1.".Length..];
        if (ldmSubKey.StartsWith("out_layers.0."))
            return "norm2." + ldmSubKey["out_layers.0.".Length..];
        if (ldmSubKey.StartsWith("out_layers.3."))
            return "conv2." + ldmSubKey["out_layers.3.".Length..];
        if (ldmSubKey.StartsWith("skip_connection."))
            return "conv_shortcut." + ldmSubKey["skip_connection.".Length..];
        return ldmSubKey;
    }

    /// <summary>Converts LDM time_embed keys to diffusers time_embedding format.</summary>
    /// <remarks>time_embed.0→time_embedding.linear_1, time_embed.2→time_embedding.linear_2.</remarks>
    public static string ConvertTimeEmbedKey(string ldmKey)
    {
        string rest = ldmKey["time_embed.".Length..];
        if (rest.StartsWith("0."))
            return "time_embedding.linear_1." + rest[2..];
        if (rest.StartsWith("2."))
            return "time_embedding.linear_2." + rest[2..];
        return "time_embedding." + rest;
    }

    /// <summary>Converts LDM out keys to diffusers conv_norm_out/conv_out format.</summary>
    /// <remarks>out.0→conv_norm_out, out.2→conv_out.</remarks>
    public static string ConvertOutKey(string ldmKey)
    {
        string rest = ldmKey["out.".Length..];
        if (rest.StartsWith("0."))
            return "conv_norm_out." + rest[2..];
        if (rest.StartsWith("2."))
            return "conv_out." + rest[2..];
        return "conv_out." + rest;
    }

    /// <summary>Converts LDM middle_block keys to diffusers mid_block format.</summary>
    /// <remarks>middle_block.0→mid_block.resnets.0, middle_block.1→mid_block.attentions.0, middle_block.2→mid_block.resnets.1.</remarks>
    public static string? ConvertMiddleBlockKey(string ldmKey)
    {
        string afterPrefix = ldmKey["middle_block.".Length..];
        int firstDot = afterPrefix.IndexOf('.');
        if (firstDot < 0) return null;

        int subIdx = int.Parse(afterPrefix[..firstDot]);
        string rest = afterPrefix[(firstDot + 1)..];

        return subIdx switch
        {
            0 => "mid_block.resnets.0." + ConvertResNetSubKey(rest),
            1 => "mid_block.attentions.0." + rest,
            2 => "mid_block.resnets.1." + ConvertResNetSubKey(rest),
            _ => null,
        };
    }


    // ── DiT Key Shared ──────────────────────────────────────────

    /// <summary>Strips an optional Comfy/diffusers wrapper prefix (<c>model.diffusion_model.</c> / <c>diffusion_model.</c> / <c>transformer.</c>) off a transformer key.</summary>
    public static string StripTransformerPrefix(string key)
    {
        if (key.StartsWith("model.diffusion_model.", StringComparison.Ordinal))
            return key["model.diffusion_model.".Length..];
        if (key.StartsWith("diffusion_model.", StringComparison.Ordinal))
            return key["diffusion_model.".Length..];
        if (key.StartsWith("transformer.", StringComparison.Ordinal))
            return key["transformer.".Length..];
        return key;
    }

    /// <summary>Maps a Qwen3-VL language-tower key to the <c>LlamaStyleEncoder</c> convention (<c>model.embed_tokens</c>, <c>model.layers.{i}.*</c>, <c>model.norm</c>), re-rooting the HF <c>language_model.</c> tower at <c>model.</c>; returns null to drop the vision tower, <c>lm_head</c>, and other non-encoder trees.</summary>
    public static string? RemapQwenLanguageKey(string key)
    {
        if (key.Contains(".visual.", StringComparison.Ordinal) || key.StartsWith("visual.", StringComparison.Ordinal)) return null;
        if (key.Contains("lm_head", StringComparison.Ordinal)) return null;

        int lm = key.LastIndexOf("language_model.", StringComparison.Ordinal);
        string suffix = lm >= 0 ? key[(lm + "language_model.".Length)..] : key;
        if (suffix.StartsWith("model.", StringComparison.Ordinal))
            suffix = suffix["model.".Length..];

        if (suffix.StartsWith("layers.", StringComparison.Ordinal)
            || suffix.StartsWith("embed_tokens.", StringComparison.Ordinal) || suffix == "norm.weight")
        {
            return "model." + suffix;
        }
        return null;
    }


    // ── Shard Loading ──────────────────────────────────────────

    /// <summary>Every checkpoint container directly under <paramref name="directory"/>, in ordinal order, identified by its leading bytes rather than by its extension.</summary>
    /// <remarks><para>The extension decides nothing for the same reason it decides nothing in
    /// <see cref="Checkpoints.CheckpointSource.Sniff"/>: a GGUF repack of a diffusers component is published under
    /// whatever name its author chose, and a glob for <c>*.safetensors</c> makes it invisible rather than refusing it.
    /// Configs, tokenizers and index files in the same folder sniff as neither container and drop out.</para>
    /// <para>A file that carries a checkpoint extension and still fails to sniff is refused rather than dropped. That
    /// is an LFS pointer or a truncated download, and skipping it would load the rest of a shard set as if it were
    /// whole — half a model, no error.</para></remarks>
    public static string[] DiscoverContainerFiles(string directory)
    {
        ArgumentException.ThrowIfNullOrEmpty(directory);
        if (!Directory.Exists(directory))
            return [];
        string[] candidates = Directory.GetFiles(directory, "*", SearchOption.TopDirectoryOnly);
        Array.Sort(candidates, StringComparer.Ordinal);
        List<string> containers = new List<string>(candidates.Length);
        foreach (string candidate in candidates)
        {
            if (Checkpoints.CheckpointSource.TrySniff(candidate, out _))
            {
                containers.Add(candidate);
                continue;
            }
            string extension = Path.GetExtension(candidate);
            if (extension.Equals(".safetensors", StringComparison.OrdinalIgnoreCase)
                || extension.Equals(".gguf", StringComparison.OrdinalIgnoreCase))
            {
                Checkpoints.CheckpointSource.Sniff(candidate);
            }
        }
        return [.. containers];
    }

    /// <summary>Finds the checkpoint containers in <paramref name="preferredDir"/>, falling back to files directly under <paramref name="rootPath"/> whose lowercase name contains <paramref name="what"/>. <paramref name="modelName"/> only labels the not-found error.</summary>
    public static string[] DiscoverShards(string preferredDir, string rootPath, string what, string modelName)
    {
        string[] preferred = DiscoverContainerFiles(preferredDir);
        if (preferred.Length > 0)
            return preferred;
        string[] all = DiscoverContainerFiles(rootPath);
        string[] match = Array.FindAll(all, f => Path.GetFileName(f).ToLowerInvariant().Contains(what));
        if (match.Length == 0)
            throw new FileNotFoundException($"No {modelName} {what} checkpoint found under {preferredDir} or {rootPath}.");
        return match;
    }

    /// <summary>Opens every shard as one <see cref="Checkpoints.CheckpointSource"/> and maps each key through <paramref name="keyMap"/> (a null result drops the key), skipping <c>scaled_fp8</c> markers. On failure the source is disposed.</summary>
    /// <remarks><para>The container folds the quantization companions across the merged set, before
    /// <paramref name="keyMap"/> renames anything. Both halves of that order matter: safetensors sharding makes no
    /// promise that a weight and its <c>.weight_scale</c> land in the same file, and a key map that renames
    /// <c>.weight</c> has no rule for <c>.weight_scale</c>, so folding last would drop the scale and run the weight at
    /// <c>1/scale</c> — noise at the end of a generation rather than a failure at load.</para>
    /// <para>It also means a GGUF or a quantized repack of a sharded folder loads, which a raw safetensors merge
    /// could not read at all.</para></remarks>
    public static (Dictionary<string, Tensor> Weights, Checkpoints.CheckpointSource Source) LoadShards(
        string[] shards, int capacity, Func<string, string?> keyMap)
    {
        ArgumentNullException.ThrowIfNull(shards);
        ArgumentNullException.ThrowIfNull(keyMap);
        Checkpoints.CheckpointSource source = Checkpoints.CheckpointSource.OpenShards(shards);
        try
        {
            Dictionary<string, Tensor> merged = new(capacity);
            foreach (KeyValuePair<string, Tensor> kvp in source.Weights)
            {
                if (kvp.Key.EndsWith(".scaled_fp8") || kvp.Key == "scaled_fp8") continue;
                string? mapped = keyMap(kvp.Key);
                if (mapped is not null) merged[mapped] = kvp.Value;
            }
            return (merged, source);
        }
        catch
        {
            source.Dispose();
            throw;
        }
    }


    // ── VAE Shared ──────────────────────────────────────────

    /// <summary>Converts LDM VAE keys (after stripping first_stage_model. prefix) to diffusers format. Shared across all Stable Diffusion variants.</summary>
    /// <param name="ldmKey">Key after stripping "first_stage_model." prefix.</param>
    /// <param name="numUpLevels">Number of up block levels (4 for SD1.5/SDXL).</param>
    public static string? ConvertVaeKey(string ldmKey, int numUpLevels = 4, bool reverseUpIndices = true)
    {
        // post_quant_conv / quant_conv — keep as-is
        if (ldmKey.StartsWith("post_quant_conv.") || ldmKey.StartsWith("quant_conv."))
            return ldmKey;

        if (ldmKey.StartsWith("encoder."))
            return ConvertVaeEncoderKey(ldmKey["encoder.".Length..], numUpLevels);

        if (ldmKey.StartsWith("decoder."))
            return ConvertVaeDecoderKey(ldmKey["decoder.".Length..], numUpLevels, reverseUpIndices);

        return null;
    }

    private static string? ConvertVaeDecoderKey(string decoderKey, int numUpLevels, bool reverseUpIndices = true)
    {
        if (decoderKey.StartsWith("conv_in."))
            return "decoder.conv_in." + decoderKey["conv_in.".Length..];
        if (decoderKey.StartsWith("conv_out."))
            return "decoder.conv_out." + decoderKey["conv_out.".Length..];
        if (decoderKey.StartsWith("norm_out."))
            return "decoder.conv_norm_out." + decoderKey["norm_out.".Length..];

        if (decoderKey.StartsWith("mid."))
            return ConvertVaeMidKey("decoder", decoderKey["mid.".Length..]);

        if (decoderKey.StartsWith("up."))
            return ConvertVaeUpKey(decoderKey["up.".Length..], numUpLevels, reverseUpIndices);

        return "decoder." + decoderKey;
    }

    private static string? ConvertVaeEncoderKey(string encoderKey, int numDownLevels)
    {
        if (encoderKey.StartsWith("conv_in."))
            return "encoder.conv_in." + encoderKey["conv_in.".Length..];
        if (encoderKey.StartsWith("conv_out."))
            return "encoder.conv_out." + encoderKey["conv_out.".Length..];
        if (encoderKey.StartsWith("norm_out."))
            return "encoder.conv_norm_out." + encoderKey["norm_out.".Length..];

        if (encoderKey.StartsWith("mid."))
            return ConvertVaeMidKey("encoder", encoderKey["mid.".Length..]);

        if (encoderKey.StartsWith("down."))
            return ConvertVaeDownKey(encoderKey["down.".Length..], numDownLevels);

        return "encoder." + encoderKey;
    }

    // Mid block layout is identical between encoder and decoder.
    private static string? ConvertVaeMidKey(string section, string midKey)
    {
        if (midKey.StartsWith("block_1."))
            return $"{section}.mid_block.resnets.0." + midKey["block_1.".Length..];
        if (midKey.StartsWith("block_2."))
            return $"{section}.mid_block.resnets.1." + midKey["block_2.".Length..];
        if (midKey.StartsWith("attn_1."))
            return ConvertVaeAttentionKey($"{section}.mid_block.attentions.0", midKey["attn_1.".Length..]);
        return null;
    }

    private static string? ConvertVaeUpKey(string upKey, int numUpLevels, bool reverseUpIndices = true)
    {
        int firstDot = upKey.IndexOf('.');
        if (firstDot < 0) return null;

        int ldmLevel = int.Parse(upKey[..firstDot]);
        // Diffusers indexes up_blocks deepest-first; classic SD-LDM indexes shallowest-first (reverse).
        // HunyuanImage 2.1's VAE stores up.0 = deepest already — pass reverseUpIndices=false there.
        int diffusersLevel = reverseUpIndices ? (numUpLevels - 1) - ldmLevel : ldmLevel;
        string rest = upKey[(firstDot + 1)..];

        if (rest.StartsWith("block."))
        {
            string blockRest = rest["block.".Length..];
            int nextDot = blockRest.IndexOf('.');
            if (nextDot < 0) return null;
            string resIdxStr = blockRest[..nextDot];
            string param = blockRest[(nextDot + 1)..];

            if (param.StartsWith("nin_shortcut."))
                param = "conv_shortcut." + param["nin_shortcut.".Length..];

            return $"decoder.up_blocks.{diffusersLevel}.resnets.{resIdxStr}.{param}";
        }

        if (rest.StartsWith("upsample.conv."))
            return $"decoder.up_blocks.{diffusersLevel}.upsamplers.0.conv." + rest["upsample.conv.".Length..];

        return null;
    }

    private static string? ConvertVaeDownKey(string downKey, int numDownLevels)
    {
        int firstDot = downKey.IndexOf('.');
        if (firstDot < 0) return null;

        // Encoder down levels run shallow → deep in both LDM and diffusers, so no reversal.
        int level = int.Parse(downKey[..firstDot]);
        if (level < 0 || level >= numDownLevels) return null;
        string rest = downKey[(firstDot + 1)..];

        if (rest.StartsWith("block."))
        {
            string blockRest = rest["block.".Length..];
            int nextDot = blockRest.IndexOf('.');
            if (nextDot < 0) return null;
            string resIdxStr = blockRest[..nextDot];
            string param = blockRest[(nextDot + 1)..];

            if (param.StartsWith("nin_shortcut."))
                param = "conv_shortcut." + param["nin_shortcut.".Length..];

            return $"encoder.down_blocks.{level}.resnets.{resIdxStr}.{param}";
        }

        if (rest.StartsWith("downsample.conv."))
            return $"encoder.down_blocks.{level}.downsamplers.0.conv." + rest["downsample.conv.".Length..];

        return null;
    }

    /// <summary>Converts LDM VAE attention keys to diffusers format (norm→group_norm, q→to_q, etc.).</summary>
    public static string ConvertVaeAttentionKey(string prefix, string attnKey)
    {
        if (attnKey.StartsWith("norm."))
            return $"{prefix}.group_norm.{attnKey["norm.".Length..]}";
        if (attnKey.StartsWith("q."))
            return $"{prefix}.to_q.{attnKey["q.".Length..]}";
        if (attnKey.StartsWith("k."))
            return $"{prefix}.to_k.{attnKey["k.".Length..]}";
        if (attnKey.StartsWith("v."))
            return $"{prefix}.to_v.{attnKey["v.".Length..]}";
        if (attnKey.StartsWith("proj_out."))
            return $"{prefix}.to_out.0.{attnKey["proj_out.".Length..]}";
        return $"{prefix}.{attnKey}";
    }


    // ── Tensor Splitting ──────────────────────────────────────────

    /// <summary>Byte count for a row-aligned slice of a fused tensor. GGUF block quants (Q4_K etc.) pack fixed-size blocks that never span rows, so any split along dim 0 is byte-exact as long as the row length is a whole number of blocks — which this validates.</summary>
    public static long SliceByteCount(Tensor fused, long elementCount)
    {
        DType d = fused.DType;
        if (d.IsQuantized && fused.Shape.Rank == 2 && fused.Shape[1] % d.BlockElementCount != 0)
            throw new NotSupportedException(
                $"Cannot split {d.Name} tensor with row length {fused.Shape[1]}: not a multiple of the {d.BlockElementCount}-element quant block.");
        return d.ComputeByteCount(elementCount);
    }

    /// <summary>Refuses a weight dictionary whose quantization companions have not been folded yet.</summary>
    /// <remarks><para>Converters take their input from <see cref="Checkpoints.CheckpointSource"/>, which folds
    /// companions before any renaming happens — it has to, because a converter renames <c>.weight</c> and has no rule
    /// for <c>.weight_scale</c>, so folding afterwards pairs nothing and drops the scale.</para>
    /// <para>A caller that hands over a raw loader dictionary instead gets this refusal rather than a model whose
    /// weights are quietly <c>real/scale</c>. That failure has no symptom at load and renders as noise at the end of a
    /// generation, which is the whole reason the fold moved.</para></remarks>
    public static void RequireFoldedCompanions(IReadOnlyDictionary<string, Tensor> weights, string converterName)
    {
        ArgumentNullException.ThrowIfNull(weights);
        foreach (string key in weights.Keys)
        {
            if (!key.EndsWith(WeightScaleSuffix, StringComparison.Ordinal)
                && !key.EndsWith(".scale_weight", StringComparison.Ordinal)
                && !key.EndsWith(ComfyQuantDescriptor.Suffix, StringComparison.Ordinal))
            {
                continue;
            }
            throw new NotSupportedException(
                $"{converterName} was given a checkpoint dictionary that still contains '{key}'. Quantization "
                + "companions must be folded onto their weights before conversion — open the checkpoint with "
                + "CheckpointSource.Open, which does it. Folding after conversion silently drops the scale, and a "
                + "weight without its scale renders as noise rather than failing.");
        }
    }

    /// <summary>Narrows a fused tensor's quantization companions to each of the row ranges a split will produce, BEFORE any output tensor is allocated.</summary>
    /// <remarks><para>The narrowing can refuse — NVFP4's block scales are padded and swizzled, so a row range of the
    /// weight is not a row range of the scales. Doing it first means that refusal costs nothing; doing it after the
    /// outputs were allocated would strand every one of them, since they are not yet in the caller's dictionary and
    /// nothing else holds a reference. On a fused QKV of a real DiT that is hundreds of megabytes per refusal.</para>
    /// <para>The two fp8 scalars are per-tensor and apply to every row unchanged.</para></remarks>
    private static QuantWeightInfo?[] NarrowCompanionsForSplit(Tensor fused, long innerDim, string prefix,
        params string[] sliceKeys)
    {
        QuantWeightInfo?[] narrowed = new QuantWeightInfo?[sliceKeys.Length];
        if (fused.QuantInfo is null)
        {
            return narrowed;
        }
        for (int i = 0; i < sliceKeys.Length; i++)
        {
            narrowed[i] = fused.QuantInfo.SliceRows(i * innerDim, innerDim, $"{prefix}.{sliceKeys[i]}");
        }
        return narrowed;
    }

    /// <summary>Puts the pre-narrowed companions onto one split output.</summary>
    private static void CarryQuantCompanions(Tensor fused, Tensor slice, QuantWeightInfo? narrowed)
    {
        slice.Fp8ScaleFactor = fused.Fp8ScaleFactor;
        slice.Fp8InputScaleFactor = fused.Fp8InputScaleFactor;
        slice.SkipNativeFp8Gemm = fused.SkipNativeFp8Gemm;
        slice.QuantInfo = narrowed;
    }

    /// <summary>Splits a fused QKV weight [3*innerDim, inDim] into three [innerDim, inDim] weights under <c>{prefix}.{qName}.weight</c> etc. Quant-aware via <see cref="SliceByteCount"/>; the fused tensor's per-tensor fp8 scales and its per-row <see cref="Tensor.QuantInfo"/> companions are carried onto every split.</summary>
    public static void SplitQkvWeight(Tensor fused, int innerDim, string prefix,
        string qName, string kName, string vName, Dictionary<string, Tensor> output)
    {
        int inDim = (int)fused.Shape[1];
        long chunkBytes = SliceByteCount(fused, (long)innerDim * inDim);
        TensorShape splitShape = new TensorShape(innerDim, inDim);

        // The raw fp8 bytes alone are real_value/scale — dropping the factor runs every attention projection
        // dozens of times too large → saturated softmax → pure-noise output. An int8_tensorwise weight has the
        // same exposure through QuantInfo, and its per-row scale has to be split with the rows it indexes.
        // Narrowed first because it can refuse, and a refusal after allocating strands all three outputs.
        QuantWeightInfo?[] companions = NarrowCompanionsForSplit(fused, innerDim, prefix,
            $"{qName}.weight", $"{kName}.weight", $"{vName}.weight");

        Tensor qWeight = new Tensor(splitShape, fused.DType);
        Tensor kWeight = new Tensor(splitShape, fused.DType);
        Tensor vWeight = new Tensor(splitShape, fused.DType);
        CarryQuantCompanions(fused, qWeight, companions[0]);
        CarryQuantCompanions(fused, kWeight, companions[1]);
        CarryQuantCompanions(fused, vWeight, companions[2]);

        byte* src = (byte*)fused.DataPointer;
        Buffer.MemoryCopy(src, (void*)qWeight.DataPointer, chunkBytes, chunkBytes);
        Buffer.MemoryCopy(src + chunkBytes, (void*)kWeight.DataPointer, chunkBytes, chunkBytes);
        Buffer.MemoryCopy(src + 2 * chunkBytes, (void*)vWeight.DataPointer, chunkBytes, chunkBytes);

        output[$"{prefix}.{qName}.weight"] = qWeight;
        output[$"{prefix}.{kName}.weight"] = kWeight;
        output[$"{prefix}.{vName}.weight"] = vWeight;
    }

    /// <summary>Splits a fused QKV bias [3*innerDim] into three [innerDim] biases under <c>{prefix}.{qName}.bias</c> etc. Quant-aware via <see cref="SliceByteCount"/> (identical to <c>innerDim * SizeInBytes</c> for the plain dtypes biases ship in).</summary>
    public static void SplitQkvBias(Tensor fused, int innerDim, string prefix,
        string qName, string kName, string vName, Dictionary<string, Tensor> output)
    {
        long chunkBytes = SliceByteCount(fused, innerDim);
        TensorShape splitShape = new TensorShape(innerDim);

        // Propagate fp8_scaled per-tensor scale — biases aren't fp8-scaled in practice, but a non-1 factor must follow the bytes.
        QuantWeightInfo?[] companions = NarrowCompanionsForSplit(fused, innerDim, prefix,
            $"{qName}.bias", $"{kName}.bias", $"{vName}.bias");

        Tensor qBias = new Tensor(splitShape, fused.DType);
        Tensor kBias = new Tensor(splitShape, fused.DType);
        Tensor vBias = new Tensor(splitShape, fused.DType);
        CarryQuantCompanions(fused, qBias, companions[0]);
        CarryQuantCompanions(fused, kBias, companions[1]);
        CarryQuantCompanions(fused, vBias, companions[2]);

        byte* src = (byte*)fused.DataPointer;
        Buffer.MemoryCopy(src, (void*)qBias.DataPointer, chunkBytes, chunkBytes);
        Buffer.MemoryCopy(src + chunkBytes, (void*)kBias.DataPointer, chunkBytes, chunkBytes);
        Buffer.MemoryCopy(src + 2 * chunkBytes, (void*)vBias.DataPointer, chunkBytes, chunkBytes);

        output[$"{prefix}.{qName}.bias"] = qBias;
        output[$"{prefix}.{kName}.bias"] = kBias;
        output[$"{prefix}.{vName}.bias"] = vBias;
    }

    /// <summary>Splits a fused tensor along dim 0 into row ranges of the given sizes, carrying its quantization companions onto every piece.</summary>
    /// <remarks><para>The general form of <see cref="SplitQkvWeight"/>, for the fused projections that are not three
    /// equal thirds — Chroma's 4-way <c>linear1</c>, a QKV whose K and V are grouped smaller than Q. Byte offsets come
    /// from <see cref="SliceByteCount"/>, never from <c>DType.SizeInBytes</c>, which is 0 for every block quant and
    /// would copy nothing at all while the dense path stayed correct.</para>
    /// <para>Companions are narrowed before the first allocation, because that narrowing can refuse and a refusal
    /// afterwards would strand every piece allocated so far.</para></remarks>
    /// <param name="fused">The fused tensor; rank 1 (a bias) or rank 2 (a weight).</param>
    /// <param name="rowCounts">Row counts per piece, in order, summing to <c>fused.Shape[0]</c>.</param>
    /// <param name="sliceKeys">The engine key each piece will be published under, used in the refusal message.</param>
    public static Tensor[] SplitRows(Tensor fused, IReadOnlyList<int> rowCounts, IReadOnlyList<string> sliceKeys)
    {
        ArgumentNullException.ThrowIfNull(fused);
        ArgumentNullException.ThrowIfNull(rowCounts);
        ArgumentNullException.ThrowIfNull(sliceKeys);
        if (rowCounts.Count != sliceKeys.Count)
            throw new ArgumentException($"{rowCounts.Count} row counts but {sliceKeys.Count} keys.", nameof(sliceKeys));
        if (fused.Shape.Rank is not (1 or 2))
            throw new NotSupportedException($"Cannot row-split a rank-{fused.Shape.Rank} tensor ('{sliceKeys[0]}').");

        long innerDim = fused.Shape.Rank == 2 ? fused.Shape[1] : 1;
        long totalRows = 0;
        for (int i = 0; i < rowCounts.Count; i++) totalRows += rowCounts[i];
        if (totalRows != fused.Shape[0])
            throw new InvalidOperationException(
                $"Split of '{sliceKeys[0]}' asks for {totalRows} rows but the fused tensor has {fused.Shape[0]}.");

        QuantWeightInfo?[] narrowed = new QuantWeightInfo?[rowCounts.Count];
        if (fused.QuantInfo is not null)
        {
            long rowOffset = 0;
            for (int i = 0; i < rowCounts.Count; i++)
            {
                narrowed[i] = fused.QuantInfo.SliceRows(rowOffset, rowCounts[i], sliceKeys[i]);
                rowOffset += rowCounts[i];
            }
        }

        Tensor?[] pieces = new Tensor?[rowCounts.Count];
        try
        {
            byte* src = (byte*)fused.DataPointer;
            long byteOffset = 0;
            for (int i = 0; i < rowCounts.Count; i++)
            {
                long chunkBytes = SliceByteCount(fused, rowCounts[i] * innerDim);
                TensorShape shape = fused.Shape.Rank == 2
                    ? new TensorShape(rowCounts[i], innerDim) : new TensorShape(rowCounts[i]);
                Tensor piece = new Tensor(shape, fused.DType);
                pieces[i] = piece;
                CarryQuantCompanions(fused, piece, narrowed[i]);
                Buffer.MemoryCopy(src + byteOffset, (void*)piece.DataPointer, chunkBytes, chunkBytes);
                byteOffset += chunkBytes;
            }
        }
        catch
        {
            foreach (Tensor? piece in pieces) piece?.Dispose();
            throw;
        }
        Tensor[] result = new Tensor[pieces.Length];
        for (int i = 0; i < pieces.Length; i++) result[i] = pieces[i]!;
        return result;
    }

    /// <summary>Narrows, in place, every weight whose row count exceeds what <paramref name="rowsFor"/> says the model uses,
    /// to its leading rows. ComfyUI's nvfp4 quantizer pads a weight's rows to a multiple of 16 (Boogu's 840-row K/V
    /// projections ship as 848) and records the true size nowhere in the file, so only the model knows it.</summary>
    /// <remarks>The narrowed weight is a view over the same bytes; a resident one keeps its block scales.</remarks>
    public static void TrimPaddedRows(IDictionary<string, Tensor> weights, Func<string, long?> rowsFor)
    {
        ArgumentNullException.ThrowIfNull(weights);
        ArgumentNullException.ThrowIfNull(rowsFor);
        foreach (string key in weights.Keys.ToList())
        {
            Tensor weight = weights[key];
            if (rowsFor(key) is not long rows || weight.Shape.Rank != 2 || weight.Shape[0] == rows) continue;
            if (weight.Shape[0] < rows || weight.Shape[0] - rows >= 16)
                throw new InvalidOperationException(
                    $"'{key}' has {weight.Shape[0]} rows where the model expects {rows}; that is not quantizer padding.");
            Tensor narrowed = weight.SliceRows(0, rows);
            narrowed.QuantInfo = weight.QuantInfo?.SliceRows(0, rows, key);
            weights[key] = narrowed;
        }
    }

    /// <summary>The dense weight a resident nvfp4 weight stands in for (<see cref="QuantWeightInfo.DenseDType"/>), unpacked
    /// exactly as the eager open would have; the caller owns it.</summary>
    public static Tensor UnpackResidentNvfp4(Tensor resident, DType denseDType)
    {
        QuantWeightInfo info = resident.QuantInfo
            ?? throw new ArgumentException("The weight carries no nvfp4 companions.", nameof(resident));
        if (resident.DType != DType.F4E2M1 || resident.Shape.Rank != 2 || info.BlockScale is null || info.GlobalScale is null)
            throw new ArgumentException($"Expected a resident nvfp4 weight, got {resident.DType} {resident.Shape}.", nameof(resident));
        using Tensor packed = resident.ReinterpretAs(DType.U8, new TensorShape(resident.Shape[0], resident.Shape[1] / 2));
        Tensor f16 = DequantNvfp4ToF16(packed, info.BlockScale, ((float*)info.GlobalScale.DataPointer)[0]);
        if (denseDType == DType.F16) return f16;
        using (f16) return f16.CastTo(denseDType);
    }

    /// <summary>Swaps the two halves of a tensor along dim 0 — the BFL/Tencent <c>[shift, scale]</c> ↔ diffusers <c>[scale, shift]</c> modulation reorder. Works for 2D weights and 1D biases; quant-aware via <see cref="SliceByteCount"/>. The swap is a row permutation, so the source's per-tensor fp8 scale is carried.</summary>
    /// <param name="castToF32">Returns the swapped tensor as F32 (HunyuanVideo's final Modulate reads F32). The cast folds any fp8 scale into the values, so the result carries no scale factor.</param>
    public static Tensor SwapScaleShiftHalves(Tensor input, bool castToF32 = false)
    {
        long firstDim = input.Shape[0];
        if (firstDim % 2 != 0)
            throw new InvalidOperationException($"SwapScaleShiftHalves: first dim must be even, got {firstDim}");

        // A resident nvfp4 weight swaps as the dense twin the eager open would have made.
        if (input.QuantInfo is { Format: "nvfp4", DenseDType: { } dense, BlockScale: not null, GlobalScale: not null })
        {
            using Tensor twin = UnpackResidentNvfp4(input, dense);
            twin.Fp8ScaleFactor = input.Fp8ScaleFactor;
            twin.SkipNativeFp8Gemm = input.SkipNativeFp8Gemm;
            return SwapScaleShiftHalves(twin, castToF32);
        }

        // The swap permutes rows, so a per-row scale would have to be permuted with them. Modulation tables are never
        // shipped int8_tensorwise, and silently keeping the unpermuted scale is worse than a refusal. Checked before
        // anything is allocated, so the refusal costs nothing.
        if (input.QuantInfo is not null)
        {
            throw new NotSupportedException(
                $"SwapScaleShiftHalves cannot reorder a {input.QuantInfo.Format} weight: its per-row quantization "
                + "scales are indexed by the rows this swaps. Dequantize it first.");
        }

        Tensor source = castToF32 && input.DType != DType.F32 ? input.CastTo(DType.F32) : input;
        try
        {
            long halfBytes = SliceByteCount(source, source.ElementCount / 2);
            Tensor swapped = new Tensor(source.Shape, source.DType);
            if (!castToF32)
            {
                swapped.Fp8ScaleFactor = input.Fp8ScaleFactor;
                swapped.Fp8InputScaleFactor = input.Fp8InputScaleFactor;
                swapped.SkipNativeFp8Gemm = input.SkipNativeFp8Gemm;
            }
            byte* src = (byte*)source.DataPointer;
            byte* dst = (byte*)swapped.DataPointer;
            Buffer.MemoryCopy(src + halfBytes, dst, halfBytes, halfBytes);
            Buffer.MemoryCopy(src, dst + halfBytes, halfBytes, halfBytes);
            return swapped;
        }
        finally
        {
            if (!ReferenceEquals(source, input)) source.Dispose();
        }
    }

    /// <summary>Splits a fused in_proj_weight [3*H, H] into separate q_proj, k_proj, v_proj weights [H, H] each.</summary>
    public static void SplitInProjWeight(Tensor inProj, int hiddenSize, string layerPrefix, Dictionary<string, Tensor> output)
    {
        // Through SliceByteCount, never DType.SizeInBytes: that is 0 for every block quant (Q4_K, Q8_0, …), so the
        // copies below would move nothing and hand back three uninitialized projections — silent, and indistinguishable
        // from a working load until the text conditioning comes out wrong.
        long chunkBytes = SliceByteCount(inProj, (long)hiddenSize * hiddenSize);
        TensorShape splitShape = new TensorShape(hiddenSize, hiddenSize);

        // Propagate fp8_scaled per-tensor scale — the raw fp8 bytes are real_value/scale; splits keep the fused tensor's factor.
        QuantWeightInfo?[] companions = NarrowCompanionsForSplit(inProj, hiddenSize, layerPrefix,
            "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight");

        Tensor qWeight = new Tensor(splitShape, inProj.DType);
        Tensor kWeight = new Tensor(splitShape, inProj.DType);
        Tensor vWeight = new Tensor(splitShape, inProj.DType);
        CarryQuantCompanions(inProj, qWeight, companions[0]);
        CarryQuantCompanions(inProj, kWeight, companions[1]);
        CarryQuantCompanions(inProj, vWeight, companions[2]);

        byte* src = (byte*)inProj.DataPointer;

        Buffer.MemoryCopy(src, (void*)qWeight.DataPointer, chunkBytes, chunkBytes);
        Buffer.MemoryCopy(src + chunkBytes, (void*)kWeight.DataPointer, chunkBytes, chunkBytes);
        Buffer.MemoryCopy(src + 2 * chunkBytes, (void*)vWeight.DataPointer, chunkBytes, chunkBytes);

        output[$"{layerPrefix}.self_attn.q_proj.weight"] = qWeight;
        output[$"{layerPrefix}.self_attn.k_proj.weight"] = kWeight;
        output[$"{layerPrefix}.self_attn.v_proj.weight"] = vWeight;
    }

    /// <summary>Splits a fused in_proj_bias [3*H] into separate q_proj, k_proj, v_proj biases [H] each.</summary>
    public static void SplitInProjBias(Tensor inProj, int hiddenSize, string layerPrefix, Dictionary<string, Tensor> output)
    {
        long chunkBytes = SliceByteCount(inProj, hiddenSize);
        TensorShape splitShape = new TensorShape(hiddenSize);

        // Propagate fp8_scaled per-tensor scale — biases aren't fp8-scaled in practice, but a non-1 factor must follow the bytes.
        QuantWeightInfo?[] companions = NarrowCompanionsForSplit(inProj, hiddenSize, layerPrefix,
            "self_attn.q_proj.bias", "self_attn.k_proj.bias", "self_attn.v_proj.bias");

        Tensor qBias = new Tensor(splitShape, inProj.DType);
        Tensor kBias = new Tensor(splitShape, inProj.DType);
        Tensor vBias = new Tensor(splitShape, inProj.DType);
        CarryQuantCompanions(inProj, qBias, companions[0]);
        CarryQuantCompanions(inProj, kBias, companions[1]);
        CarryQuantCompanions(inProj, vBias, companions[2]);

        byte* src = (byte*)inProj.DataPointer;

        Buffer.MemoryCopy(src, (void*)qBias.DataPointer, chunkBytes, chunkBytes);
        Buffer.MemoryCopy(src + chunkBytes, (void*)kBias.DataPointer, chunkBytes, chunkBytes);
        Buffer.MemoryCopy(src + 2 * chunkBytes, (void*)vBias.DataPointer, chunkBytes, chunkBytes);

        output[$"{layerPrefix}.self_attn.q_proj.bias"] = qBias;
        output[$"{layerPrefix}.self_attn.k_proj.bias"] = kBias;
        output[$"{layerPrefix}.self_attn.v_proj.bias"] = vBias;
    }


    // ── ComfyUI int8_tensorwise ──────────────────────────────────────────

    /// <summary>Suffix of ComfyUI's per-output-row int8 dequant scale (the same suffix fp8 builds use for their per-tensor scalar; the weight's dtype is what tells the two apart).</summary>
    private const string WeightScaleSuffix = ".weight_scale";

    /// <summary>The layer's <c>full_precision_matrix_mult</c> policy as ComfyUI resolves it: its own blob when it has one, else the file-level config.</summary>
    private static bool FullPrecisionPolicy(IReadOnlyDictionary<string, Tensor> source, string baseKey, Lazy<HashSet<string>?> fileLevel)
    {
        if (source.TryGetValue(baseKey + ComfyQuantDescriptor.Suffix, out Tensor? blob))
            return TryReadComfyQuant(blob)?.FullPrecisionMatMul == true;
        return fileLevel.Value?.Contains(baseKey) == true;
    }

    /// <summary>Parses a <c>.comfy_quant</c> descriptor tensor, tolerating the trailing NUL padding a fixed-width U8 tensor can carry. Returns null when the tensor is not a descriptor or its JSON is unreadable.</summary>
    public static ComfyQuantDescriptor? TryReadComfyQuant(Tensor blob)
    {
        ArgumentNullException.ThrowIfNull(blob);
        if (blob.DType != DType.U8 || blob.ElementCount is <= 0 or > 4096)
            return null;
        ReadOnlySpan<byte> bytes = blob.AsReadOnlySpan<byte>();
        int end = bytes.Length;
        while (end > 0 && bytes[end - 1] == 0) end--;
        return ComfyQuantDescriptor.TryParse(bytes[..end]);
    }

    /// <summary>Decodes every ComfyUI <c>asym_w4a8_int8</c> (4- or 6-bit) and <c>w6a8_int8</c> layer (<see cref="W4A8ConvRotCodec"/>;
    /// a <c>w6a8_int8</c> layer whose width is not 6-bit refuses) and drops its
    /// companions (<c>.weight_s_rel</c>, <c>.weight_s_channel</c>, <c>.weight_codebook</c>, <c>.weight_correction</c>,
    /// <c>.comfy_quant</c>). A layer without a correction term becomes the INT8 grid it multiplies on, an I8 <c>.weight</c>
    /// carrying <c>int8_tensorwise</c> <see cref="Tensor.QuantInfo"/> with <c>s_channel</c> as the row scale and the same
    /// ConvRot group: that is the format's own weight at 1 byte per parameter, which a backend runs packed or widens like
    /// any other int8 layer. A layer with a correction term has no int8 form and decodes to dense BF16. A dictionary
    /// without such layers comes back unchanged.</summary>
    /// <param name="allocated">Receives each decoded weight as it is created, so a caller can free what was built before a
    /// later layer refused. Without it, this pass frees its own decodes when it throws.</param>
    public static Dictionary<string, Tensor> DequantW4A8(Dictionary<string, Tensor> source, List<Tensor>? allocated = null)
    {
        ArgumentNullException.ThrowIfNull(source);
        List<(string BaseKey, ComfyQuantDescriptor Descriptor)> layers = [];
        foreach ((string key, Tensor blob) in source)
        {
            if (key.EndsWith(ComfyQuantDescriptor.Suffix, StringComparison.Ordinal)
                && TryReadComfyQuant(blob) is { } descriptor && W4A8ConvRotCodec.IsFormat(descriptor.Format))
            {
                layers.Add((key[..^ComfyQuantDescriptor.Suffix.Length], descriptor));
            }
        }
        if (layers.Count == 0)
            return source;

        Dictionary<string, Tensor> result = new(source, StringComparer.Ordinal);
        List<Tensor> decoded = [];
        try
        {
            foreach ((string baseKey, ComfyQuantDescriptor descriptor) in layers)
            {
                string weightKey = baseKey + ".weight";
                if (!result.TryGetValue(weightKey, out Tensor? packed)
                    || !result.TryGetValue(weightKey + "_s_rel", out Tensor? sRel)
                    || !result.TryGetValue(weightKey + "_s_channel", out Tensor? sChannel))
                {
                    throw new InvalidDataException(
                        $"'{baseKey}' declares {descriptor.Format} but lacks its weight, weight_s_rel or weight_s_channel.");
                }
                result.TryGetValue(weightKey + "_codebook", out Tensor? codebook);
                result.TryGetValue(weightKey + "_correction", out Tensor? correction);
                int groupSize = descriptor.GroupSize > 0 ? descriptor.GroupSize : 16;
                int declaredBits = W4A8ConvRotCodec.DeclaredBits(descriptor.Format);
                if (declaredBits > 0 && (packed.Shape.Rank != 2 || sRel.Shape.Rank != 2
                    || W4A8ConvRotCodec.TryBitsFor(packed.Shape[1], sRel.Shape[1] * groupSize) != declaredBits))
                {
                    throw new InvalidDataException(
                        $"'{baseKey}' declares {descriptor.Format} with group {groupSize}, but its packed weight {packed.Shape} "
                        + $"and s_rel {sRel.Shape} do not hold {declaredBits}-bit codes.");
                }
                Tensor dense = correction is null && sChannel.DType == DType.F32
                    ? DecodeW4A8ToInt8(baseKey, packed, sRel, sChannel, codebook, groupSize, descriptor)
                    : W4A8ConvRotCodec.DequantToBf16(packed, sRel, sChannel, codebook, correction, groupSize,
                        descriptor.ConvRotGroupSize);
                decoded.Add(dense);
                allocated?.Add(dense);
                result[weightKey] = dense;
                foreach (string suffix in (string[])["_s_rel", "_s_channel", "_codebook", "_correction"])
                    result.Remove(weightKey + suffix);
                result.Remove(baseKey + ComfyQuantDescriptor.Suffix);
            }
        }
        catch
        {
            // A malformed layer can follow gigabytes of decoded ones. A caller that passed `allocated` frees them with
            // the rest of what it owns; otherwise nothing else holds them.
            if (allocated is null)
            {
                foreach (Tensor tensor in decoded)
                    tensor.Dispose();
            }
            throw;
        }
        return result;
    }

    /// <summary>One correction-free W4A8 layer as the I8 grid with <c>int8_tensorwise</c> metadata. The row scale borrows
    /// <paramref name="sChannel"/>, which lives as long as the checkpoint it came from, as every int8 layer's scale does.</summary>
    private static Tensor DecodeW4A8ToInt8(string baseKey, Tensor packed, Tensor sRel, Tensor sChannel, Tensor? codebook,
        int groupSize, ComfyQuantDescriptor descriptor)
    {
        if (sChannel.ElementCount != packed.Shape[0])
        {
            throw new InvalidDataException(
                $"'{baseKey}.weight_s_channel' holds {sChannel.ElementCount} scales for {packed.Shape[0]} rows.");
        }
        Tensor grid = W4A8ConvRotCodec.DecodeToInt8(packed, sRel, codebook, groupSize);
        int rotation = descriptor.ConvRotGroupSize;
        if (rotation > 0 && (!Int8ConvRotCodec.IsValidGroupSize(rotation) || grid.Shape[1] % rotation != 0))
        {
            grid.Dispose();
            throw new InvalidDataException($"'{baseKey}' declares ConvRot group {rotation}, which does not fit {grid.Shape[1]} columns.");
        }
        grid.QuantInfo = new QuantWeightInfo
        {
            Format = "int8_tensorwise",
            RowScale = sChannel,
            ConvRotGroupSize = rotation,
            FullPrecisionMatMul = descriptor.FullPrecisionMatMul,
        };
        return grid;
    }

    /// <summary>Moves ComfyUI's <c>int8_tensorwise</c> companions — the <c>.weight_scale</c> per-output-row scale and the <c>.comfy_quant</c> descriptor — onto <see cref="Tensor.QuantInfo"/> of the I8 weight they belong to, and returns a dictionary without those companion keys. The weight itself is left <b>packed</b>: dequantizing here would turn LTX 2.5's 21.5 GB int8 DiT back into 42 GB, which is the whole reason the format exists.</summary>
    /// <remarks><para><see cref="ApplyFp8ScaledDequant"/> calls this first, because that pass drops <c>.weight_scale</c>/<c>.comfy_quant</c> unconditionally — an int8 weight that skipped this step would reach the backend as raw int8 with no scale at all. Every converter funnels through it, so no caller can lose the companions by forgetting a call.</para>
    /// <para>Idempotent: a weight that already carries <see cref="Tensor.QuantInfo"/> is skipped. The companion tensors are <b>borrowed</b> — the loader that produced them still owns their lifetime.</para></remarks>
    public static Dictionary<string, Tensor> AttachInt8QuantInfo(Dictionary<string, Tensor> source)
    {
        ArgumentNullException.ThrowIfNull(source);
        List<string>? int8Weights = null;
        foreach (KeyValuePair<string, Tensor> kvp in source)
        {
            if (kvp.Value.DType == DType.I8 && kvp.Value.QuantInfo is null
                && kvp.Key.EndsWith(".weight", StringComparison.Ordinal))
            {
                (int8Weights ??= new List<string>()).Add(kvp.Key);
            }
        }
        if (int8Weights is null)
            return source;

        HashSet<string> companions = new HashSet<string>(StringComparer.Ordinal);
        foreach (string key in int8Weights)
        {
            string baseKey = key[..^".weight".Length];
            string scaleKey = baseKey + WeightScaleSuffix;
            string descriptorKey = baseKey + ComfyQuantDescriptor.Suffix;
            Tensor weight = source[key];
            if (weight.Shape.Rank != 2)
            {
                throw new NotSupportedException(
                    $"int8 weight '{key}' has shape {weight.Shape}; only rank-2 int8_tensorwise Linear weights are supported.");
            }
            if (!source.TryGetValue(scaleKey, out Tensor? rowScale))
            {
                throw new NotSupportedException(
                    $"int8 weight '{key}' has no '{scaleKey}' companion, so its dequant scale is unrecoverable. Every "
                    + "ComfyUI int8_tensorwise build ships one per quantized Linear — re-download the checkpoint, or "
                    + "use a BF16/fp8_scaled build instead.");
            }
            // A BF16 scalar read through (float*) is garbage, and a silently wrong scale is far worse than a refusal;
            // no shipped int8 build stores anything but F32 here.
            if (rowScale.DType != DType.F32)
                throw new NotSupportedException($"'{scaleKey}' must be F32; got {rowScale.DType}.");
            long rows = weight.Shape[0];
            if (rowScale.ElementCount != rows && rowScale.ElementCount != 1)
            {
                throw new NotSupportedException(
                    $"'{scaleKey}' must hold {rows} per-row scales or a single per-tensor scale; got {rowScale.ElementCount}.");
            }

            ComfyQuantDescriptor? descriptor = source.TryGetValue(descriptorKey, out Tensor? blob)
                ? TryReadComfyQuant(blob) : null;
            // Only the per-layer descriptor says whether the rows were ConvRot-rotated (the file-level
            // __metadata__ mirror can't be trusted — re-quants skip different layers), and consuming a rotated
            // weight as unrotated produces plausible-looking garbage instead of an error.
            if (descriptor is null)
            {
                throw new NotSupportedException(
                    $"int8 weight '{key}' has no readable '{descriptorKey}' descriptor, so whether it was ConvRot-rotated "
                    + "is unknowable and the weight cannot be consumed safely.");
            }
            int groupSize = descriptor.ConvRotGroupSize;
            if (groupSize > 0)
            {
                if (!Int8ConvRotCodec.IsValidGroupSize(groupSize))
                {
                    throw new NotSupportedException(
                        $"'{descriptorKey}' declares ConvRot group size {groupSize}, which is not a power of four.");
                }
                if (weight.Shape[1] % groupSize != 0)
                {
                    throw new NotSupportedException(
                        $"'{key}' has in_features {weight.Shape[1]}, which ConvRot group size {groupSize} does not divide.");
                }
            }

            weight.QuantInfo = new QuantWeightInfo
            {
                Format = descriptor.Format,
                RowScale = rowScale,
                ConvRotGroupSize = groupSize,
                FullPrecisionMatMul = descriptor.FullPrecisionMatMul,
            };
            companions.Add(scaleKey);
            companions.Add(descriptorKey);
        }

        Dictionary<string, Tensor> result = new Dictionary<string, Tensor>(source.Count);
        foreach (KeyValuePair<string, Tensor> kvp in source)
        {
            if (!companions.Contains(kvp.Key))
                result[kvp.Key] = kvp.Value;
        }
        return result;
    }


    // ── FP8 Scaled ──────────────────────────────────────────

    /// <summary>Widens, in place, every rank-0/1 FP8 tensor (biases, norm affines) to F32, folding any <see cref="Tensor.Fp8ScaleFactor"/>, and returns the tensors it replaced so the caller can dispose the ones it owns.</summary>
    /// <remarks>Some repacks cast every tensor to fp8, not just the GEMM weights: the Comfy-Org HunyuanImage 2.1 file
    /// stores each bias and every LayerNorm/RMSNorm affine as raw F8_E4M3. Only a GEMM has an fp8 path; the norm kernels
    /// read their affine at the activation's precision, and the CUDA F32 LayerNorm read those 1-byte values as floats —
    /// garbage text conditioning and an out-of-bounds read. ComfyUI never meets this because it casts every weight and
    /// bias to the compute dtype per op. Widening here costs a few MB and matches what a GGUF delivers for the same
    /// tensors, so no backend op has to learn F8 vectors.</remarks>
    public static List<Tensor> WidenFp8Vectors(Dictionary<string, Tensor> weights)
    {
        List<Tensor> replaced = new();
        foreach (string key in weights.Keys.ToList())
        {
            Tensor t = weights[key];
            if (t.Shape.Rank > 1 || (t.DType != DType.F8E4M3 && t.DType != DType.F8E5M2) || t.QuantInfo is not null)
                continue;
            // CastTo folds Fp8ScaleFactor into the values, so the widened vector carries the 1.0 factor.
            weights[key] = t.CastTo(DType.F32);
            replaced.Add(t);
        }
        return replaced;
    }

    /// <summary>Folds per-tensor FP8 scale companions into <see cref="Tensor.Fp8ScaleFactor"/> on the matching weight tensors and drops the companions. Supports three companion formats:
    /// <list type="bullet">
    /// <item>ComfyUI <c>fp8_scaled</c>: <c>.scale_weight</c>/<c>.scale_input</c> (F32 scalar).</item>
    /// <item>BFL Mistral / Flux.2 Dev mixed-fp8: <c>.weight_scale</c>/<c>.input_scale</c> (F32 scalar).</item>
    /// <item>ComfyUI <c>comfy_quant</c>: <c>.comfy_quant</c> (U8 JSON blob like <c>{"format":"float8_e4m3fn"}</c>) — newer format used by Chroma1-HD-fp8mixed and similar. There's no separately-stored scalar; fp8 values are used at identity scale (the model is trained with the natural fp8 dynamic range). The companion is dropped so it does not pollute the weight dictionary; when the caller opts in, a <c>full_precision_matrix_mult</c> in it first marks the weight <see cref="Tensor.SkipNativeFp8Gemm"/>.</item>
    /// </list>
    /// The input-side scale is folded into <see cref="Tensor.Fp8InputScaleFactor"/> so the backend can quantize the activation with a constant rather than a per-call absmax; weights without one keep 0 and take the dynamic path. Marker tensors like <c>scaled_fp8</c> are also dropped.</summary>
    /// <param name="source">Raw checkpoint dictionary (mutated; companion keys removed).</param>
    /// <param name="nvfp4ToFp8">When true, NVFP4 weights are dequantized to <b>fp8 (1 byte/param)</b> with the block scale folded into the value and the global scale carried on <see cref="Tensor.Fp8ScaleFactor"/>, instead of the default F16 (2 byte/param). Halves the resident footprint of an all-nvfp4 model (Ideogram 4: two 9.3B DiTs, 35.9 GB at F16 → 18.6 GB at fp8, the difference between "won't fit a 24 GB card" and "fits"). Leave false for small nvfp4 text encoders (Z-Image's Qwen3-4B) where F16 is free and avoids fp8's smaller range.</param>
    /// <returns>A new dictionary without companion keys, with <c>Fp8ScaleFactor</c> populated on FP8 weights.</returns>
    /// <param name="residentNvfp4">Keep nvfp4 weights PACKED — relabelled <c>F4E2M1 [N, K]</c> with their scales on <see cref="Tensor.QuantInfo"/> — instead of unpacking them here. Opt-in, unlike int8: the eager path works and is what the CPU/Vulkan backends need, so only a caller that knows a CUDA backend will consume the weights should ask for it. AWQ layers carrying <c>pre_quant_scale</c> refuse and take the eager path regardless.</param>
    /// <param name="keepNvfp4Companions">Leave nvfp4 weights packed AND leave their <c>.weight_scale</c>/<c>.weight_scale_2</c> companions in the dictionary, for a consumer that dequantizes the format itself rather than reading <see cref="Tensor.QuantInfo"/>. Unlike <paramref name="residentNvfp4"/> this also covers AWQ layers, which is the point: <see cref="Tensor.QuantInfo"/> cannot express <c>pre_quant_scale</c>, so those layers have no resident representation and would otherwise be widened. Everything else — fp8, int8, NF4 — folds exactly as it does with this off.</param>
    /// <param name="nvfp4DenseDType">With <paramref name="residentNvfp4"/>, the <see cref="QuantWeightInfo.DenseDType"/> each resident weight carries — the dtype it stands in for.</param>
    /// <param name="honourFullPrecisionPolicy">Whether a layer's <c>full_precision_matrix_mult</c> mark keeps a resident nvfp4 group off the native block-scaled GEMM.</param>
    /// <param name="honourFp8FullPrecision">Whether the same mark keeps a per-tensor fp8 weight off the native fp8 GEMM (<see cref="Tensor.SkipNativeFp8Gemm"/>). Off by default; see <see cref="HartsyInference.ModelAssets.Checkpoints.CheckpointOpenOptions.HonourFp8FullPrecision"/>.</param>
    public static unsafe Dictionary<string, Tensor> ApplyFp8ScaledDequant(Dictionary<string, Tensor> source,
        bool nvfp4ToFp8 = false, bool residentNvfp4 = false, bool keepNvfp4Companions = false,
        Action<Tensor, Tensor>? onNvfp4Unpacked = null, DType? nvfp4DenseDType = null,
        IReadOnlyDictionary<string, string>? fileMetadata = null, bool honourFullPrecisionPolicy = true,
        bool honourFp8FullPrecision = false)
    {
        Lazy<HashSet<string>?> fileFullPrecision = new(() => Nvfp4LayoutNormalizer.FileLevelFullPrecisionLayers(fileMetadata));
        // The fp8 branch reads the same file-level config, but an unreadable one must not stop an fp8 file loading: the
        // nvfp4 layout decision keeps its refusal, while here the layers are treated as undeclared, with one warning.
        Lazy<HashSet<string>?> fp8FileFullPrecision = new(() =>
        {
            try
            {
                return fileFullPrecision.Value;
            }
            // Parse refusals arrive as HartsyInferenceException; materializing the JsonNode can still throw its own types
            // (a duplicate layer key is an ArgumentException, a non-object entry an InvalidOperationException).
            catch (Exception error) when (error is HartsyInferenceException or System.Text.Json.JsonException
                or ArgumentException or InvalidOperationException)
            {
                Logs.Warning($"The checkpoint's file-level quantization config is unreadable, so no fp8 layer is read as "
                    + $"full_precision_matrix_mult from it: {error.Message}");
                return null;
            }
        });
        // W4A8/W6A8 layers decode to dense BF16 first: their .comfy_quant names a format the passes below do not
        // know, and their companions would otherwise be dropped as unknown scales.
        source = DequantW4A8(source);
        // int8_tensorwise uses the same companion suffixes this pass drops, so its scales have to move onto the
        // weight before anything here can strip them.
        source = AttachInt8QuantInfo(source);

        // First pass: gather scale companions keyed by the base name (the part before the suffix).
        // `.weight_scale_2` is nvfp4's global scalar (block scales live in `.weight_scale`); note that
        // ".weight_scale_2".EndsWith(".weight_scale") is FALSE, so the two never collide in the buckets.
        Dictionary<string, Tensor> weightScales = new();
        Dictionary<string, Tensor> weightScale2s = new();
        Dictionary<string, Tensor> inputScales = new();
        bool sawAnyScale = false;
        foreach (KeyValuePair<string, Tensor> kvp in source)
        {
            string key = kvp.Key;
            string? baseKey = null;
            if (key.EndsWith(".scale_weight", StringComparison.Ordinal))
                baseKey = key[..^".scale_weight".Length];
            else if (key.EndsWith(".weight_scale", StringComparison.Ordinal))
                baseKey = key[..^".weight_scale".Length];
            if (baseKey is not null)
            {
                weightScales[baseKey] = kvp.Value;
                sawAnyScale = true;
            }
            else if (key.EndsWith(".weight_scale_2", StringComparison.Ordinal))
            {
                weightScale2s[key[..^".weight_scale_2".Length]] = kvp.Value;
                sawAnyScale = true;
            }
            else if (key.EndsWith(".scale_input", StringComparison.Ordinal))
            {
                inputScales[key[..^".scale_input".Length]] = kvp.Value;
                sawAnyScale = true;
            }
            else if (key.EndsWith(".input_scale", StringComparison.Ordinal))
            {
                inputScales[key[..^".input_scale".Length]] = kvp.Value;
                sawAnyScale = true;
            }
            else if (key.EndsWith(".comfy_quant", StringComparison.Ordinal) || key == "scaled_fp8")
            {
                sawAnyScale = true; // dropped, but flags the format as scaled (or fp8-declared, for comfy_quant)
            }
        }
        if (!sawAnyScale)
            return source;

        // The base names whose companions this pass must NOT drop, because the caller reads the packed format
        // itself. Collected before the drop loop because the decision is per-weight (does this base name name an
        // nvfp4 group?) while the loop sees companion keys, which carry no dtype evidence of their own.
        HashSet<string>? keptNvfp4 = keepNvfp4Companions
            ? CollectNvfp4Groups(source, weightScales, weightScale2s) : null;

        // Which way each nvfp4 group went, reported once below: the native block-scaled GEMM can only ever see a
        // group that stayed resident, so "the knob was on and nothing engaged" is usually answered right here.
        int nvfp4Resident = 0, nvfp4Fp8 = 0, nvfp4F16 = 0, nvfp4Kept = 0, fp8RowScaled = 0;

        Dictionary<string, Tensor> result = new(source.Count);
        foreach (KeyValuePair<string, Tensor> kvp in source)
        {
            string key = kvp.Key;
            // Drop companions and format-flag tensors.
            if (key.EndsWith(".scale_weight", StringComparison.Ordinal) ||
                key.EndsWith(".scale_input", StringComparison.Ordinal) ||
                key.EndsWith(".weight_scale", StringComparison.Ordinal) ||
                key.EndsWith(".weight_scale_2", StringComparison.Ordinal) ||
                key.EndsWith(".input_scale", StringComparison.Ordinal) ||
                key.EndsWith(".comfy_quant", StringComparison.Ordinal) ||
                key == "scaled_fp8")
            {
                if (keptNvfp4 is not null && IsKeptNvfp4Companion(key, keptNvfp4))
                {
                    result[key] = kvp.Value;
                }
                continue;
            }

            // For FP8 weight tensors with a matching scalar scale, fold into Fp8ScaleFactor so
            // CudaBackend can apply it via cuBLAS alpha at GEMM time. Weights without a scale
            // companion (e.g. comfy_quant format) keep the default Fp8ScaleFactor of 1.0 — the
            // model was trained with fp8's natural dynamic range and no per-tensor rescaling.
            if (kvp.Value.DType.IsFp8 && key.EndsWith(".weight", StringComparison.Ordinal))
            {
                string baseKey = key[..^".weight".Length];
                // The scalar scale companion is F32 in the original Wan/Comfy fp8_scaled files, but BF16 in some
                // repackages (Kijai WanVideo_comfy_fp8_scaled v2 — e.g. wan2.2_animate_14B). Reading a BF16 [1] scalar
                // through (float*) reinterprets two BF16 halves as one F32 = garbage, so the `== F32` guard used to
                // silently DROP the scale → the raw fp8 weight (±448) ran ~5× hot → the block activations exploded
                // and every token collapsed to the dominant direction (the Wan-Animate checkerboard). Read the scalar
                // as F32 for any real-valued scalar companion (F32 pass-through, else cast).
                // One F32 scale per row (Ideogram 4.6's fp8 release): no backend has an fp8 GEMM with row scales, so it widens here. The shape has to
                // say so, [rows] or [rows, 1]: a grid of block scales can hold as many values as the weight has rows.
                if (weightScales.TryGetValue(baseKey, out Tensor? rowScaleT) && rowScaleT.DType == DType.F32
                    && kvp.Value.DType == DType.F8E4M3 && kvp.Value.Shape.Rank == 2
                    && rowScaleT.ElementCount > 1 && rowScaleT.Shape[0] == kvp.Value.Shape[0]
                    && (rowScaleT.Shape.Rank == 1 || (rowScaleT.Shape.Rank == 2 && rowScaleT.Shape[1] == 1)))
                {
                    result[key] = DequantFp8RowScaledToBf16(kvp.Value, rowScaleT);
                    fp8RowScaled++;
                    continue;
                }
                // A block scale is not a scalar: folding it away would run the raw fp8 weight unscaled.
                if (weightScales.TryGetValue(baseKey, out Tensor? blockScaleT)
                    && blockScaleT.Shape.ElementCount > 1)
                    throw new HartsyInferenceException(
                        $"fp8 weight '{key}' has a non-scalar scale {blockScaleT.Shape}; only scalar scales fold into "
                        + "Fp8ScaleFactor. Bind block scales with QuantCompanionBinder instead of dropping them.");
                if (weightScales.TryGetValue(baseKey, out Tensor? scaleT) && scaleT.Shape.ElementCount == 1
                    && (scaleT.DType == DType.F32 || scaleT.DType == DType.F16 || scaleT.DType == DType.BF16))
                {
                    if (scaleT.DType == DType.F32)
                        kvp.Value.Fp8ScaleFactor = ((float*)scaleT.DataPointer)[0];
                    else
                    {
                        using Tensor scaleF32 = scaleT.CastTo(DType.F32);
                        kvp.Value.Fp8ScaleFactor = ((float*)scaleF32.DataPointer)[0];
                    }
                }
                // A layer whose comfy_quant (or the file-level config) declares "full_precision_matrix_mult" stores
                // its weight in fp8 but multiplies with an unquantized input, as ComfyUI does: keep it off the native
                // fp8 GEMM, which would quantize that input to e4m3. MiniMax-H3's mlp.fc2 is the known case.
                if (honourFp8FullPrecision && FullPrecisionPolicy(source, baseKey, fp8FileFullPrecision))
                    kvp.Value.SkipNativeFp8Gemm = true;
                // The activation-side scalar, when the file ships one. Carrying it lets the backend quantize with a
                // constant instead of computing a per-call absmax over the whole activation. A full-precision layer
                // ships none, since its input is never quantized.
                if (inputScales.TryGetValue(baseKey, out Tensor? inScaleT) && inScaleT.Shape.ElementCount == 1
                    && (inScaleT.DType == DType.F32 || inScaleT.DType == DType.F16 || inScaleT.DType == DType.BF16))
                {
                    if (inScaleT.DType == DType.F32)
                        kvp.Value.Fp8InputScaleFactor = ((float*)inScaleT.DataPointer)[0];
                    else
                    {
                        using Tensor inScaleF32 = inScaleT.CastTo(DType.F32);
                        kvp.Value.Fp8InputScaleFactor = ((float*)inScaleF32.DataPointer)[0];
                    }
                }
            }

            // NVFP4 (ComfyUI comfy_quant "nvfp4"): U8 weight packing two e2m1 values per byte, with per-16-element
            // F8-E4M3 block scales in `.weight_scale` and a global F32 scalar in `.weight_scale_2`. Identified
            // structurally (that companion combination exists for no other format) and dequantized to F16 host-side
            // at load — there is no per-block-scale GEMM path in the backends.
            if (kvp.Value.DType == DType.U8 && key.EndsWith(".weight", StringComparison.Ordinal))
            {
                string baseKey = key[..^".weight".Length];
                // Asked to leave this group alone: the packed U8 weight passes through beside the companions the
                // drop loop above kept, which together are the form the caller's own dequantizer reads.
                if (keptNvfp4 is not null && keptNvfp4.Contains(baseKey))
                {
                    result[key] = kvp.Value;
                    nvfp4Kept++;
                    continue;
                }
                if (weightScales.TryGetValue(baseKey, out Tensor? blockScales) && blockScales.DType == DType.F8E4M3
                    && blockScales.Shape.Rank == 2
                    && weightScale2s.TryGetValue(baseKey, out Tensor? scale2T) && scale2T.DType == DType.F32)
                {
                    // Resident: relabel to F4E2M1 [N, K] and hang the scales off QuantInfo rather than unpacking.
                    // Refuses AWQ pre_quant_scale layers, which fall through to the eager dequant below.
                    if (residentNvfp4 && Nvfp4Codec.TryAttachResident(kvp.Value, blockScales, scale2T,
                            source.ContainsKey($"{baseKey}.pre_quant_scale"), out Tensor residentWeight, nvfp4DenseDType,
                            honourFullPrecisionPolicy && FullPrecisionPolicy(source, baseKey, fileFullPrecision)))
                    {
                        result[key] = residentWeight;
                        nvfp4Resident++;
                        continue;
                    }

                    float globalScale = ((float*)scale2T.DataPointer)[0];
                    result[key] = nvfp4ToFp8 ? DequantNvfp4ToFp8(kvp.Value, blockScales, globalScale)
                        : DequantNvfp4ToF16(kvp.Value, blockScales, globalScale);
                    if (nvfp4ToFp8) nvfp4Fp8++; else nvfp4F16++;
                    onNvfp4Unpacked?.Invoke(kvp.Value, blockScales);
                    continue;
                }
            }

            result[key] = kvp.Value;
        }
        if (fp8RowScaled > 0)
            Logs.Info($"Fp8: widened {fp8RowScaled} weights with per-row scales to BF16 (2 bytes per parameter in host memory).");
        int nvfp4Total = nvfp4Resident + nvfp4Fp8 + nvfp4F16 + nvfp4Kept;
        if (nvfp4Total > 0)
        {
            Logs.Info($"Nvfp4 groups: {nvfp4Total} — resident {nvfp4Resident}, companions kept {nvfp4Kept}, "
                + $"unpacked to fp8 {nvfp4Fp8}, unpacked to F16 {nvfp4F16}."
                + (nvfp4Resident > 0 || nvfp4Kept > 0 ? string.Empty
                    : " Every group was unpacked at open, so a backend's native block-scaled GEMM cannot see this "
                      + "checkpoint at all — CheckpointOpenOptions.ResidentNvfp4 is what leaves them packed."));
        }
        return result;
    }

    /// <summary>An e4m3 weight <c>[rows, cols]</c> with one F32 scale per row as BF16, each value the BF16 product of the stored value and
    /// the scale rounded to BF16, which is what the reference's <c>Fp8Linear</c> multiplies by on every call.</summary>
    public static Tensor DequantFp8RowScaledToBf16(Tensor weight, Tensor rowScale)
    {
        ArgumentNullException.ThrowIfNull(weight);
        ArgumentNullException.ThrowIfNull(rowScale);
        long rows = weight.Shape[0], columns = weight.Shape[1];
        if (weight.DType != DType.F8E4M3 || rowScale.DType != DType.F32 || rowScale.ElementCount != rows)
            throw new ArgumentException($"Expected an F8_E4M3 matrix and {rows} F32 row scales; got {weight.DType.Name} and {rowScale.ElementCount} {rowScale.DType.Name}.");
        float[] decoded = new float[256];
        using (Tensor codes = new(new TensorShape(256), DType.F8E4M3))
        {
            Span<byte> bytes = codes.AsSpan<byte>();
            for (int i = 0; i < 256; i++) bytes[i] = (byte)i;
            using Tensor values = codes.CastTo(DType.F32);
            values.AsReadOnlySpan<float>().CopyTo(decoded);
        }
        Tensor result = new(weight.Shape, DType.BF16);
        nint source = (nint)weight.DataPointer, scales = (nint)rowScale.DataPointer, target = (nint)result.DataPointer;
        CpuParallel.ForRanges(rows, 64, 1, (start, length) =>
        {
            for (long row = start; row < start + length; row++)
            {
                float scale = BFloat16Bits.ToFloat(BFloat16Bits.FromFloat(((float*)scales)[row]));
                byte* from = (byte*)source + row * columns;
                ushort* to = (ushort*)target + row * columns;
                for (long column = 0; column < columns; column++) to[column] = BFloat16Bits.FromFloat(decoded[from[column]] * scale);
            }
        });
        return result;
    }

    /// <summary>The base names in <paramref name="source"/> that form a complete nvfp4 group: a U8 <c>.weight</c> with
    /// a rank-2 F8E4M3 <c>.weight_scale</c> and an F32 scalar <c>.weight_scale_2</c>. That combination exists for no
    /// other format, which is what makes it a safe structural test.</summary>
    /// <remarks>Deliberately the same three conditions the eager branch checks, so a group this set names is exactly a
    /// group that branch would otherwise have unpacked — a weight failing any of them keeps its normal handling
    /// (including the U8 passthrough at the end of the loop) rather than being silently stranded with companions.</remarks>
    private static HashSet<string> CollectNvfp4Groups(Dictionary<string, Tensor> source,
        Dictionary<string, Tensor> weightScales, Dictionary<string, Tensor> weightScale2s)
    {
        HashSet<string> groups = new HashSet<string>(StringComparer.Ordinal);
        foreach (KeyValuePair<string, Tensor> kvp in source)
        {
            if (kvp.Value.DType != DType.U8 || !kvp.Key.EndsWith(".weight", StringComparison.Ordinal))
                continue;
            string baseKey = kvp.Key[..^".weight".Length];
            if (weightScales.TryGetValue(baseKey, out Tensor? blockScales) && blockScales.DType == DType.F8E4M3
                && blockScales.Shape.Rank == 2
                && weightScale2s.TryGetValue(baseKey, out Tensor? scale2T) && scale2T.DType == DType.F32)
            {
                groups.Add(baseKey);
            }
        }
        return groups;
    }

    /// <summary>True when <paramref name="key"/> is one of the two nvfp4 scale companions of a base name in
    /// <paramref name="keptNvfp4"/>. Only those two suffixes qualify: an fp8 <c>.scale_weight</c> or a
    /// <c>.comfy_quant</c> blob sharing the base name is still a companion this pass consumes and drops.</summary>
    private static bool IsKeptNvfp4Companion(string key, HashSet<string> keptNvfp4)
    {
        // `.weight_scale_2` is tested first: ".weight_scale_2".EndsWith(".weight_scale") is false, but stripping the
        // shorter suffix from the longer key would still yield a wrong base name if the order were reversed.
        if (key.EndsWith(".weight_scale_2", StringComparison.Ordinal))
            return keptNvfp4.Contains(key[..^".weight_scale_2".Length]);
        if (key.EndsWith(".weight_scale", StringComparison.Ordinal))
            return keptNvfp4.Contains(key[..^".weight_scale".Length]);
        return false;
    }

    /// <summary>In-place: quantizes the large 2-D Linear weights under <paramref name="blockKeyMarker"/> from BF16/F16 to fp8 e4m3, ADDING a <c>.scale_weight</c> [1] F32 companion for each (the ComfyUI <c>fp8_scaled</c> layout). Because the scale rides in a companion tensor — not the un-persisted <see cref="Tensor.Fp8ScaleFactor"/> — the result round-trips through safetensors: write it once with <c>SafeTensorsWriter</c> to build a persistent fp8 <b>repack</b>, then every future load reads it back and <see cref="ApplyFp8ScaledDequant"/> folds the companions in. This halves the DiT's resident footprint (2 → 1 byte/param; the LTX-2.3 22B goes ~35 → ~18 GB, fitting a 24 GB card fully resident and killing the per-step streaming). Only weights with ≥ <paramref name="minElements"/> elements are touched (norms, scale-shift tables, timestep-MLP and projections stay BF16); the VAE/TE and already-fp8 tensors are skipped.</summary>
    public static void QuantizeDitBlocksToFp8(Dictionary<string, Tensor> weights, string blockKeyMarker,
        long minElements = 1L << 20)
    {
        foreach (string key in weights.Keys.ToList())
        {
            if (!key.Contains(blockKeyMarker, StringComparison.Ordinal)) continue;
            TryQuantizeWeightToFp8(weights, key, weights[key], minElements);
        }
    }

    /// <summary>The per-tensor half of <see cref="QuantizeDitBlocksToFp8"/>: same eligibility gate (rank-2 BF16/F16 with at least <paramref name="minElements"/> elements, key ending in <c>.weight</c>) and same emitted bytes, but for ONE tensor, so a converter can requantize each weight the moment it is produced and free the wide intermediate before taking the next. Writes the fp8 tensor plus its <c>.scale_weight</c> [1] F32 companion into <paramref name="output"/> and returns true; returns false (writing nothing) when the tensor is not eligible. Does NOT dispose <paramref name="tensor"/> — the caller owns it and knows whether it is a borrowed mmap view.</summary>
    public static unsafe bool TryQuantizeWeightToFp8(Dictionary<string, Tensor> output, string key, Tensor tensor,
        long minElements = 1L << 20)
    {
        if (!key.EndsWith(".weight", StringComparison.Ordinal) || tensor.Shape.Rank != 2
            || tensor.ElementCount < minElements || (tensor.DType != DType.BF16 && tensor.DType != DType.F16))
        {
            return false;
        }
        Tensor fp8 = QuantizeToFp8Scaled(tensor);
        Tensor scale = new Tensor(new TensorShape(1), DType.F32);
        ((float*)scale.DataPointer)[0] = fp8.Fp8ScaleFactor;
        output[key] = fp8;
        output[key[..^".weight".Length] + ".scale_weight"] = scale;
        return true;
    }

    /// <summary>BF16/F16 weight → fp8 e4m3 with a per-tensor scale = absmax/448 (E4M3's max magnitude), folded onto <see cref="Tensor.Fp8ScaleFactor"/> so the GEMM computes <c>fp8_decoded · scale ≈ w</c> via cuBLAS alpha. Uses the engine's tested F32→F8E4M3 cast on a transient F32 copy (the source is left untouched).</summary>
    private static unsafe Tensor QuantizeToFp8Scaled(Tensor w)
    {
        Tensor f32 = w.CastTo(DType.F32);        // BF16/F16 → fresh F32 (source unmodified)
        Tensor fp8 = QuantizeF32ToFp8Scaled(f32);
        f32.Dispose();
        return fp8;
    }

    /// <summary>The same <c>absmax/448</c> per-tensor scheme as <see cref="QuantizeDitBlocksToFp8"/>, but entered with the wide values already in hand: a LoRA merge dequantizes an fp8 weight, adds its delta in F32, and hands the accumulator straight back here, so no second quantizer exists. <b>Overwrites <paramref name="f32"/>'s contents</b> (scaled in place) but does NOT dispose it — the caller owns it. Emits no <c>.scale_weight</c> companion; the scale rides on <see cref="Tensor.Fp8ScaleFactor"/> only, which is what an in-memory weight dict consumes.</summary>
    /// <param name="stochasticSeedKey">Tensor key seeding stochastic rounding, mirroring ComfyUI's <c>string_to_seed</c>; null keeps the plain round-to-nearest cast.</param>
    public static unsafe Tensor QuantizeF32ToFp8Scaled(Tensor f32, string? stochasticSeedKey = null)
    {
        ArgumentNullException.ThrowIfNull(f32);
        if (f32.DType != DType.F32)
            throw new ArgumentException($"An F32 accumulator is required, got {f32.DType}.", nameof(f32));

        long n = f32.ElementCount;
        float* p = (float*)f32.DataPointer;
        float absmax = AbsMax(p, n);
        float scale = absmax > 0f ? absmax / 448f : 1f;
        ScaleInPlace(p, n, 1f / scale);
        if (stochasticSeedKey is not null)
        {
            StochasticPreRoundToFp8Grid(p, n, Crc32(stochasticSeedKey));
        }
        Tensor fp8 = f32.CastTo(DType.F8E4M3);
        fp8.Fp8ScaleFactor = scale;
        return fp8;
    }

    /// <summary>Snaps each value onto an exactly-representable e4m3 grid point, picking between the two neighbours with probability proportional to distance. The engine's F32→F8E4M3 cast is round-to-nearest, which biases a weight systematically when many tensors are requantized; ComfyUI rounds stochastically instead (<c>comfy/float.py</c> <c>manual_stochastic_round_to_float8</c>), and this reproduces that mantissa-domain <c>floor(scaled + U[0,1))</c>. Pre-rounding rather than writing a second encoder keeps the tested cast as the only encoder — the values it then sees are already on the grid, so it is lossless.</summary>
    private static unsafe void StochasticPreRoundToFp8Grid(float* p, long n, uint seed)
    {
        if (n < ParallelPassMinElements)
        {
            StochasticPreRoundRange(p, n, seed, 0);
            return;
        }
        nint basePtr = (nint)p;
        CpuParallel.ForRanges(n, ParallelPassChunkElements, 16, (start, length) =>
            StochasticPreRoundRange((float*)(basePtr + (nint)(start * sizeof(float))), length, seed, start));
    }

    /// <summary>Values are drawn from the global element index, so chunking cannot perturb the result.</summary>
    private static unsafe void StochasticPreRoundRange(float* p, long n, uint seed, long indexOffset)
    {
        for (long i = 0; i < n; i++)
        {
            uint bits = BitConverter.SingleToUInt32Bits(p[i]);
            float absX = BitConverter.UInt32BitsToSingle(bits & 0x7FFFFFFFu);
            // Zero, NaN and out-of-range already land on a grid point (the cast saturates at ±448).
            if (!(absX > 0f) || absX > 448f) continue;

            // The float exponent field IS floor(log2|x|), so no transcendental is needed; a subnormal F32 reads
            // as -127 and clamps into the e4m3 subnormal branch, which is correct.
            int e = (int)((bits >> 23) & 0xFFu) - 127 + 7;
            if (e < 0) e = 0;
            else if (e > 15) e = 15;
            float pw = BitConverter.UInt32BitsToSingle((uint)((e - 7 + 127) << 23));
            float mantissa = e != 0 ? (absX / pw - 1f) * 8f : absX * 512f;
            mantissa = MathF.Floor(mantissa + NextUniform(seed, indexOffset + i));
            float rounded = e != 0 ? pw * (1f + mantissa * 0.125f) : mantissa * (1f / 512f);
            if (rounded > 448f) rounded = 448f;
            p[i] = BitConverter.UInt32BitsToSingle(BitConverter.SingleToUInt32Bits(rounded) | (bits & 0x80000000u));
        }
    }

    /// <summary>Uniform in [0,1) from a counter-based splitmix64 mix, so a draw depends only on its element index.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float NextUniform(uint seed, long index)
    {
        ulong z = seed + (ulong)index * 0x9E3779B97F4A7C15UL;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;
        z ^= z >> 31;
        return (z >> 40) * (1f / 16777216f);
    }

    /// <summary>ComfyUI's <c>string_to_seed</c> verbatim — CRC-32 (reflected, poly 0xEDB88320) over the key's bytes.</summary>
    private static uint Crc32(string text)
    {
        uint crc = 0xFFFFFFFFu;
        foreach (byte b in Encoding.UTF8.GetBytes(text))
        {
            crc ^= b;
            for (int bit = 0; bit < 8; bit++)
            {
                crc = (crc & 1u) != 0u ? (crc >> 1) ^ 0xEDB88320u : crc >> 1;
            }
        }
        return crc ^ 0xFFFFFFFFu;
    }

    /// <summary>Element count at or above which the fp8 absmax/scale passes fan out across cores. Once vectorized these passes are memory-bound, so a fan-out dispatch (measured at 22µs for 16 chunks on this box) only pays for itself on a fairly large buffer: the measured crossover is 2^19 elements (vector-serial 91µs vs parallel 84µs; at 2^18 serial still wins 43µs vs 66µs). Everything reaching <see cref="QuantizeToFp8Scaled"/> is already ≥ <c>minElements</c> (2^20), so this is a guard for any future caller with smaller tensors.</summary>
    private const long ParallelPassMinElements = 1L << 19;

    /// <summary>Elements per range of a split pass, so a barely-over-threshold pass fans out to a few fat ranges instead of slivers that cost more to dispatch than to run. The ranges depend on the length alone, so every pass gives the same bits at any cap.</summary>
    private const long ParallelPassChunkElements = 1L << 17;

    /// <summary>Largest <c>|x|</c> over <paramref name="n"/> floats, ignoring NaN.</summary>
    /// <remarks>Bit-identical to the scalar <c>if (MathF.Abs(p[i]) &gt; absmax) absmax = …</c> it replaces, including under NaN: the lane update uses <c>GreaterThan</c> + <c>ConditionalSelect</c>, NOT <see cref="Vector.Max{T}"/>, which lowers to <c>maxps</c> and would let a NaN lane win. Max is order-independent, so chunking across cores cannot perturb the result the way a sum reduction would.</remarks>
    private static unsafe float AbsMax(float* p, long n)
    {
        if (n < ParallelPassMinElements)
            return AbsMaxRange(p, n);

        float[] partials = new float[(n + ParallelPassChunkElements - 1) / ParallelPassChunkElements];
        nint basePtr = (nint)p;
        CpuParallel.ForRanges(n, ParallelPassChunkElements, 2, (start, length) =>
            partials[start / ParallelPassChunkElements] = AbsMaxRange((float*)(basePtr + (nint)(start * sizeof(float))), length));
        float absmax = 0f;
        foreach (float partial in partials)
        {
            if (partial > absmax) absmax = partial;
        }
        return absmax;
    }

    private static unsafe float AbsMaxRange(float* p, long n)
    {
        int width = Vector<float>.Count;
        Vector<float> acc = Vector<float>.Zero;
        long i = 0;
        for (; i <= n - width; i += width)
        {
            Vector<float> a = Vector.Abs(Vector.Load(p + i));
            acc = Vector.ConditionalSelect(Vector.GreaterThan(a, acc), a, acc);
        }
        float absmax = 0f;
        for (int lane = 0; lane < width; lane++)
        {
            if (acc[lane] > absmax) absmax = acc[lane];
        }
        for (; i < n; i++)
        {
            float a = MathF.Abs(p[i]);
            if (a > absmax) absmax = a;
        }
        return absmax;
    }

    /// <summary>Multiplies <paramref name="n"/> floats in place by <paramref name="inv"/>.</summary>
    /// <remarks>Bit-identical to the scalar loop: IEEE multiply is exact per element and every element is independent, so neither vector width nor chunk boundaries can change a result.</remarks>
    private static unsafe void ScaleInPlace(float* p, long n, float inv)
    {
        if (n < ParallelPassMinElements)
        {
            ScaleRange(p, n, inv);
            return;
        }
        nint basePtr = (nint)p;
        CpuParallel.ForRanges(n, ParallelPassChunkElements, 1, (start, length) =>
            ScaleRange((float*)(basePtr + (nint)(start * sizeof(float))), length, inv));
    }

    private static unsafe void ScaleRange(float* p, long n, float inv)
    {
        int width = Vector<float>.Count;
        Vector<float> factor = new Vector<float>(inv);
        long i = 0;
        for (; i <= n - width; i += width)
        {
            Vector.Store(Vector.Load(p + i) * factor, p + i);
        }
        for (; i < n; i++)
        {
            p[i] *= inv;
        }
    }

    /// <summary>The 8 magnitudes representable by FP4 E2M1, indexed by bits [e1 e0 m]: exp==0 → {0, 0.5} (subnormal), exp>0 → 2^(exp-1) · (1 + m/2). Bit 3 of the nibble is the sign.</summary>
    private static readonly float[] E2M1Magnitudes = [0f, 0.5f, 1f, 1.5f, 2f, 3f, 4f, 6f];

    /// <summary>The power of two <see cref="DequantNvfp4ToFp8"/> divides out of every value: 6 · 448 / 8 = 336 fits e4m3.</summary>
    private const float Fp8FoldPrescale = 8f;

    /// <summary>256-entry FP8-E4M3FN decode table (built once). Index = raw byte. E4M3FN: bias 7, no infinities, exp=15/man=7 is NaN, max ±448. Shared with <see cref="HartsyInference.ModelAssets.Nvfp4.Nvfp4Codec"/>.</summary>
    internal static readonly float[] E4M3Table = BuildE4M3Table();

    private static float[] BuildE4M3Table()
    {
        float[] table = new float[256];
        for (int b = 0; b < 256; b++)
        {
            int sign = (b >> 7) & 1;
            int exp = (b >> 3) & 0xF;
            int man = b & 7;
            float value;
            if (exp == 15 && man == 7)
                value = float.NaN;
            else if (exp == 0)
                value = man / 8f * MathF.Pow(2f, -6f);          // subnormal
            else
                value = MathF.Pow(2f, exp - 7) * (1f + man / 8f); // normal
            table[b] = sign == 1 ? -value : value;
        }
        return table;
    }

    /// <summary>A block-scale tensor covers the weight exactly or up to the blocked layout's padding, and no further.</summary>
    private static bool BlockScaleShapeFits(long rows, long cols, long scaleRows, long scaleCols)
    {
        long blockCols = cols / 16;
        if (cols % 16 != 0 || rows == 0 || blockCols == 0 || scaleRows < rows || scaleRows > (rows + 127) / 128 * 128
            || scaleCols < blockCols || scaleCols > (blockCols + 3) / 4 * 4)
        {
            return false;
        }
        // The stored column count is the swizzle stride: below a whole column tile it only works inside one row tile,
        // because a second row tile lands on the first one's offsets.
        if (scaleCols % 4 != 0 && (rows > 128 || blockCols > 4))
            return false;
        // Each dimension can sit inside its padding while the pair is still too small for the blocked indexing, so
        // the largest index has to fit. It falls in the last row tile and last column tile, where the index grows.
        long last = 0;
        for (long r = Math.Max(0, rows - 128); r < rows; r++)
        {
            for (long c = Math.Max(0, blockCols - 4); c < blockCols; c++)
                last = Math.Max(last, BlockScaleSwizzle.SwizzledIndex(r, c, scaleCols));
        }
        return last < scaleRows * scaleCols;
    }

    /// <summary>Dequantizes an NVFP4 weight to F16. <paramref name="packed"/> is U8 <c>[rows, cols/2]</c> with two e2m1 values per byte — element <c>2j</c> in the HIGH nibble, <c>2j+1</c> in the LOW nibble (comfy_kitchen <c>hi_first=True</c>, its default for both quantize and dequantize; verified against <c>float_utils.unpack_uint4</c>). <paramref name="blockScales"/> is F8-E4M3 <c>[rows, cols/16]</c> — one scale per 16 consecutive input-dim elements. The full value is <c>e2m1 · block_scale · globalScale</c>. Rows are dequantized in parallel (pure per-row writes).</summary>
    public static Tensor DequantNvfp4ToF16(Tensor packed, Tensor blockScales, float globalScale)
    {
        if (packed.DType != DType.U8 || packed.Shape.Rank != 2)
            throw new ArgumentException($"NVFP4 packed weight must be U8 rank-2; got {packed.DType} {packed.Shape}.");
        long rows = packed.Shape[0];
        long packedCols = packed.Shape[1];
        long cols = packedCols * 2;
        long scaleCols = blockScales.Shape[1];
        // The blocked layout may be padded to 128 rows and 4 block columns; the stored column count is the swizzle stride.
        if (!BlockScaleShapeFits(rows, cols, blockScales.Shape[0], scaleCols))
            throw new ArgumentException(
                $"NVFP4 block-scale shape [{blockScales.Shape[0]}, {scaleCols}] does not cover packed weight [{rows}, {packedCols}] (need [rows, cols/16], up to the 128-row and 4-column padding, with cols a multiple of 16).");

        Tensor result = new Tensor(new TensorShape(rows, cols), DType.F16);
        unsafe
        {
            byte* src = (byte*)packed.DataPointer;
            byte* scales = (byte*)blockScales.DataPointer;
            Half* dst = (Half*)result.DataPointer;
            float[] e2m1 = E2M1Magnitudes;
            float[] e4m3 = E4M3Table;
            CpuParallel.For((int)rows, rows * cols * 4, r =>
            {
                byte* rowSrc = src + (long)r * packedCols;
                Half* rowDst = dst + (long)r * cols;
                for (long j = 0; j < packedCols; j++)
                {
                    // 8 packed bytes per 16-element scale block → block column = j/8. The scale for that
                    // (row, blockColumn) is NOT at [row * scaleCols + blockColumn]: ComfyUI stores these in
                    // NVIDIA's blocked layout, so the index goes through the one definition of the permutation.
                    float scale = e4m3[scales[BlockScaleSwizzle.SwizzledIndex(r, j >> 3, scaleCols)]] * globalScale;
                    byte b = rowSrc[j];
                    int hi = b >> 4, lo = b & 0xF;
                    float hiVal = e2m1[hi & 7] * scale;
                    float loVal = e2m1[lo & 7] * scale;
                    rowDst[j * 2] = (Half)((hi & 8) != 0 ? -hiVal : hiVal);
                    rowDst[j * 2 + 1] = (Half)((lo & 8) != 0 ? -loVal : loVal);
                }
            });
        }
        return result;
    }

    /// <summary>Dequantizes an NVFP4 weight to <b>fp8 e4m3 (1 byte/param)</b> instead of F16, so an all-nvfp4 model keeps
    /// an fp8 footprint: each value stores <c>e2m1 · block_scale / 8</c> and <see cref="Tensor.Fp8ScaleFactor"/> carries
    /// <c>8 · globalScale</c>, which the fp8 GEMM applies as its alpha. The ÷8 is what keeps the fold unclipped:
    /// <c>e2m1 · block_scale</c> reaches 6 · 448 = 2688 against e4m3's 448, and a power of two moves no normal-range bit.
    /// Per value the error is at most half an e4m3 ulp (2⁻⁴ relative) where the product needs more than e4m3's four
    /// significant bits, and 2⁻⁷ · globalScale where <c>e2m1 · block_scale</c> is below 2⁻³ (e4m3's subnormals after the
    /// ÷8). Nibble order and block layout match <see cref="DequantNvfp4ToF16"/>.</summary>
    public static Tensor DequantNvfp4ToFp8(Tensor packed, Tensor blockScales, float globalScale)
    {
        if (packed.DType != DType.U8 || packed.Shape.Rank != 2)
            throw new ArgumentException($"NVFP4 packed weight must be U8 rank-2; got {packed.DType} {packed.Shape}.");
        long rows = packed.Shape[0];
        long packedCols = packed.Shape[1];
        long cols = packedCols * 2;
        long scaleCols = blockScales.Shape[1];
        if (!BlockScaleShapeFits(rows, cols, blockScales.Shape[0], scaleCols))
            throw new ArgumentException(
                $"NVFP4 block-scale shape [{blockScales.Shape[0]}, {scaleCols}] does not cover packed weight [{rows}, {packedCols}] (need [rows, cols/16], up to the 128-row and 4-column padding, with cols a multiple of 16).");

        // Build the dequantized values (e2m1 · block_scale / 8) as F32, then cast to fp8 via the engine's TESTED
        // F32→F8E4M3 path (Tensor.CastTo) rather than a hand-rolled quantizer. The F32 intermediate is per-tensor
        // transient (freed below).
        Tensor f32 = new Tensor(new TensorShape(rows, cols), DType.F32);
        unsafe
        {
            byte* src = (byte*)packed.DataPointer;
            byte* scales = (byte*)blockScales.DataPointer;
            float* dst = (float*)f32.DataPointer;
            float[] e2m1 = E2M1Magnitudes;
            float[] e4m3 = E4M3Table;
            CpuParallel.For((int)rows, rows * cols * 4, r =>
            {
                byte* rowSrc = src + (long)r * packedCols;
                float* rowDst = dst + (long)r * cols;
                for (long j = 0; j < packedCols; j++)
                {
                    // Fold ONLY the block scale (÷8) into the value; the global scale rides on Fp8ScaleFactor.
                    // Swizzled index for the same reason as DequantNvfp4ToF16: the stored scale matrix is blocked.
                    float scale = e4m3[scales[BlockScaleSwizzle.SwizzledIndex(r, j >> 3, scaleCols)]] * (1f / Fp8FoldPrescale);
                    byte b = rowSrc[j];
                    int hi = b >> 4, lo = b & 0xF;
                    float hiVal = e2m1[hi & 7] * scale;
                    float loVal = e2m1[lo & 7] * scale;
                    rowDst[j * 2] = (hi & 8) != 0 ? -hiVal : hiVal;
                    rowDst[j * 2 + 1] = (lo & 8) != 0 ? -loVal : loVal;
                }
            });
        }
        Tensor result = f32.CastTo(DType.F8E4M3);
        f32.Dispose();
        result.Fp8ScaleFactor = globalScale * Fp8FoldPrescale;
        return result;
    }

    /// <summary>Requantizes a group of fp8_scaled (E4M3) tensors IN PLACE to one common per-tensor scale — the enabler for concat-fusing separately-scaled projections (Q/K/V, FFN w1/w3) into a single GEMM, which was previously ruled out because one cuBLAS <c>alpha</c> cannot represent N different <see cref="Tensor.Fp8ScaleFactor"/>s. Picks <c>s* = max(sᵢ)</c>, decodes each tensor's bytes at its own scale, and re-encodes at <c>s*</c> — values only shrink (<c>sᵢ ≤ s*</c>), so nothing saturates.
    ///
    /// <para><b>Precision:</b> E4M3 is floating-point, so relative error is scale-invariant for values that stay in the NORMAL range after rescaling — those weights round-trip within half an E4M3 ulp (rel ≤ 1/16). Only weights whose real magnitude falls below <c>s*·2⁻⁶</c> (E4M3 min normal) enter the subnormal range and lose precision progressively, bounded by the group's scale ratio; weights below <c>s*·2⁻¹⁰</c> (half min subnormal) flush to zero. Both populations carry negligible GEMM energy at typical fp8_scaled ratios (≤ ~8×), but callers fusing groups with extreme ratios should A/B output quality. Returns the largest introduced decode error across the group, normalized per tensor to its own amax (<c>max |Δreal| / amax(real)</c> — the metric that bounds the GEMM contribution); 0 when all scales already match (nothing rewritten).</para></summary>
    public static float RequantizeToCommonFp8Scale(params Tensor[] tensors)
    {
        if (tensors is null || tensors.Length < 2)
            throw new ArgumentException("RequantizeToCommonFp8Scale needs at least two tensors to unify.", nameof(tensors));
        float commonScale = 0f;
        foreach (Tensor t in tensors)
        {
            if (t.DType != DType.F8E4M3)
                throw new ArgumentException($"RequantizeToCommonFp8Scale requires F8E4M3 tensors; got {t.DType}.");
            commonScale = Math.Max(commonScale, t.Fp8ScaleFactor);
        }

        float maxError = 0f;
        foreach (Tensor t in tensors)
        {
            if (t.Fp8ScaleFactor == commonScale) continue;

            // CastTo(F32) folds Fp8ScaleFactor → true weight values. Dividing by s* and re-encoding puts the
            // bytes on the common scale; the rewrite is in place so weight-dictionary references stay valid.
            // Load-time-only cost.
            Tensor real = t.CastTo(DType.F32);
            long n = real.ElementCount;
            float* rp = (float*)real.DataPointer;

            Tensor scaled = new Tensor(real.Shape, DType.F32);
            float* sp = (float*)scaled.DataPointer;
            float inv = 1.0f / commonScale;
            float amax = 0f;
            for (long i = 0; i < n; i++)
            {
                sp[i] = rp[i] * inv;
                amax = Math.Max(amax, Math.Abs(rp[i]));
            }
            Tensor requantized = scaled.CastTo(DType.F8E4M3);
            scaled.Dispose();

            Buffer.MemoryCopy((byte*)requantized.DataPointer, (byte*)t.DataPointer, n, n);
            requantized.Dispose();
            t.Fp8ScaleFactor = commonScale;

            // Introduced error vs the original decode, normalized to this tensor's amax.
            if (amax > 0f)
            {
                Tensor newReal = t.CastTo(DType.F32);
                float* np = (float*)newReal.DataPointer;
                float invAmax = 1.0f / amax;
                for (long i = 0; i < n; i++)
                    maxError = Math.Max(maxError, Math.Abs(np[i] - rp[i]) * invAmax);
                newReal.Dispose();
            }
            real.Dispose();
        }
        return maxError;
    }

    /// <summary>Row-concatenates two rank-2 weight tensors <c>[r1, C]</c> + <c>[r2, C]</c> → <c>[r1+r2, C]</c> (host memcpy — row-major rows are contiguous). Same dtype and column count required; for fp8 tensors the caller must have unified the scales first (<see cref="RequantizeToCommonFp8Scale"/>) — the concat carries <paramref name="a"/>'s <see cref="Tensor.Fp8ScaleFactor"/> and throws if <paramref name="b"/>'s differs.</summary>
    public static unsafe Tensor ConcatRowsHost(Tensor a, Tensor b)
    {
        if (a.Shape.Rank != 2 || b.Shape.Rank != 2)
            throw new ArgumentException($"ConcatRowsHost needs rank-2 tensors; got {a.Shape} and {b.Shape}.");
        if (a.Shape[1] != b.Shape[1])
            throw new ArgumentException($"ConcatRowsHost column mismatch: {a.Shape} vs {b.Shape}.");
        if (a.DType != b.DType)
            throw new ArgumentException($"ConcatRowsHost dtype mismatch: {a.DType} vs {b.DType}.");
        if (a.DType == DType.F8E4M3 && a.Fp8ScaleFactor != b.Fp8ScaleFactor)
            throw new ArgumentException("ConcatRowsHost: fp8 scales differ — call RequantizeToCommonFp8Scale first.");

        // Row-concatenating two packed weights would need their per-row scales concatenated too; the fusion paths
        // that call this unify fp8 scales first and have no int8/nvfp4 equivalent, so this refuses rather than drops.
        if (a.QuantInfo is not null || b.QuantInfo is not null)
            throw new ArgumentException("ConcatRowsHost cannot fuse weights carrying per-row quantization companions.");

        // SliceByteCount, not DType.SizeInBytes, which is 0 for every block quant and would copy nothing at all.
        long aBytes = SliceByteCount(a, a.ElementCount);
        long bBytes = SliceByteCount(b, b.ElementCount);
        Tensor fused = new Tensor(new TensorShape(a.Shape[0] + b.Shape[0], a.Shape[1]), a.DType);
        Buffer.MemoryCopy((void*)a.DataPointer, (void*)fused.DataPointer, aBytes + bBytes, aBytes);
        Buffer.MemoryCopy((void*)b.DataPointer, (byte*)fused.DataPointer + aBytes, bBytes, bBytes);
        fused.Fp8ScaleFactor = a.Fp8ScaleFactor;
        // One fused weight takes one route: if either part is kept off the native fp8 GEMM, all of it is.
        fused.SkipNativeFp8Gemm = a.SkipNativeFp8Gemm || b.SkipNativeFp8Gemm;
        return fused;
    }

    /// <summary>Fuses SwiGLU FFN weight pairs (<c>…w1Suffix</c> gate + <c>…w3Suffix</c> up) into single row-concatenated <c>…fusedSuffix</c> tensors — one GEMM instead of two (INFERENCE_ACCEL_GRIND §H3). fp8_scaled pairs are first unified via <see cref="RequantizeToCommonFp8Scale"/>; a pair whose introduced requant error exceeds <paramref name="maxRequantError"/> is left UNFUSED (per-block fallback — extreme scale ratios would visibly perturb output). Mixed-dtype or mismatched-shape pairs are skipped. Returns (fused count, worst accepted requant error).</summary>
    public static (int Fused, float WorstError) FuseSwiGluPairs(Dictionary<string, Tensor> weights,
        string w1Suffix, string w3Suffix, string fusedSuffix, float maxRequantError = 1f / 16f)
    {
        List<string> w1Keys = new();
        foreach (string k in weights.Keys)
            if (k.EndsWith(w1Suffix, StringComparison.Ordinal)) w1Keys.Add(k);

        int fusedCount = 0;
        float worst = 0f;
        foreach (string w1Key in w1Keys)
        {
            string baseKey = w1Key.Substring(0, w1Key.Length - w1Suffix.Length);
            string w3Key = baseKey + w3Suffix;
            if (!weights.TryGetValue(w3Key, out Tensor? w3)) continue;
            // comfy_quant checkpoints carry per-key quant descriptors the fused tensor cannot inherit —
            // fusing them produced correct F32 output but DEGENERATE F16 output (Ideogram4, 2026-07-22).
            // Skip until the fusion understands the blocked-quant layout end to end.
            string w1Head = w1Key.Substring(0, w1Key.Length - ".weight".Length);
            if (weights.ContainsKey(w1Head + ".comfy_quant") || weights.ContainsKey(w1Head + ".weight_scale")) continue;
            Tensor w1 = weights[w1Key];
            // Once AttachInt8QuantInfo has consumed the companion KEYS the check above can't see an int8 pair any
            // more; the row scale and rotation now ride on the tensor, and a concat would silently drop both.
            if (w1.QuantInfo is not null || w3.QuantInfo is not null) continue;
            if (w1.DType != w3.DType || w1.Shape.Rank != 2 || w3.Shape.Rank != 2 || w1.Shape[1] != w3.Shape[1]) continue;

            float err = 0f;
            if (w1.DType == DType.F8E4M3 && w1.Fp8ScaleFactor != w3.Fp8ScaleFactor)
            {
                err = RequantizeToCommonFp8Scale(w1, w3);
                if (err > maxRequantError) continue;   // leave this block unfused rather than degrade it
            }
            weights[baseKey + fusedSuffix] = ConcatRowsHost(w1, w3);
            weights.Remove(w1Key);
            weights.Remove(w3Key);
            fusedCount++;
            worst = Math.Max(worst, err);
        }
        return (fusedCount, worst);
    }
}
