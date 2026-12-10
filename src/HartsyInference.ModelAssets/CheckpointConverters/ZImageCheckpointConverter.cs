using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.CheckpointConverters.Utils;

namespace HartsyInference.ModelAssets.CheckpointConverters;

/// <summary>Converter for Z-Image (Tongyi Lab) single-file safetensors checkpoints. The SwarmUI single-file FP8Mix format uses ComfyUI's <c>fp8_scaled</c> layout with per-tensor <c>.weight_scale</c> companions and <c>.comfy_quant</c> metadata blobs. The transformer key naming is the official Z-Image / Tongyi naming (NOT diffusers): <c>x_embedder.{weight,bias}</c>, <c>final_layer.{adaLN_modulation.1,linear}.*</c>, <c>cap_pad_token</c>, <c>x_pad_token</c>, <c>layers.{i}.attention.qkv.weight</c> (fused), <c>layers.{i}.attention.out.weight</c>, <c>layers.{i}.attention.{q_norm,k_norm}</c>. This converter is mostly passthrough — its job is to fold weight scales into <see cref="Tensor.Fp8ScaleFactor"/>, drop quantization metadata, and partition transformer/VAE/text-encoder buckets.</summary>
public sealed class ZImageCheckpointConverter
{
    /// <summary>Result of partitioning a Z-Image single-file safetensors checkpoint.</summary>
    public sealed class ConvertedWeights
    {
        /// <summary>Z-Image transformer weights — pass directly to <c>ZImageTransformer.LoadWeights</c>.</summary>
        public required Dictionary<string, Tensor> Transformer { get; init; }

        /// <summary>VAE weights (Flux VAE; usually empty in transformer-only checkpoints like SwarmUI's FP8Mix).</summary>
        public required Dictionary<string, Tensor> Vae { get; init; }

        /// <summary>Qwen3-4B text encoder weights (usually empty — text encoder ships separately).</summary>
        public required Dictionary<string, Tensor> TextEncoder { get; init; }

        /// <summary>True if any transformer linear weight is FP8 — pipeline should preload via the FP8 path.</summary>
        public required bool IsFp8Mix { get; init; }

    }

    /// <summary>Embedder names the bf16 Ming-Image DiT ships with (<c>all_x_embedder.2-1.*</c>, <c>all_final_layer.2-1.*</c>)
    /// and the canonical Z-Image names they map to. The int8 file uses the canonical names.</summary>
    private static readonly (string Alias, string Canonical)[] EmbedderAliases =
    [
        ("all_x_embedder.2-1.", "x_embedder."),
        ("all_final_layer.2-1.", "final_layer."),
    ];

    /// <summary>Partitions a flat dict of Z-Image safetensors keys.</summary>
    /// <remarks>Quantization companions are expected to be folded already — <see cref="Checkpoints.CheckpointSource"/>
    /// does it before any converter runs, because a converter strips key prefixes that its <c>.weight_scale</c>
    /// companion does not share, and folding after that pairs nothing and drops the scale silently.</remarks>
    public static ConvertedWeights Convert(IReadOnlyDictionary<string, Tensor> allWeights)
    {
        CheckpointConvertUtils.RequireFoldedCompanions(allWeights, nameof(ZImageCheckpointConverter));
        ValidateEmbedderLayouts(allWeights);

        Dictionary<string, Tensor> transformer = new(allWeights.Count);
        Dictionary<string, Tensor> vae = new();
        Dictionary<string, Tensor> textEncoder = new();

        foreach (KeyValuePair<string, Tensor> kvp in allWeights)
        {
            string key = kvp.Key;
            Tensor tensor = kvp.Value;

            string transformerKey = UnwrapTransformerKey(key);
            transformerKey = RenameEmbedderAlias(transformerKey);

            if (IsTransformerKey(transformerKey))
            {
                transformer[transformerKey] = tensor;
                continue;
            }

            if (key.StartsWith("vae.", StringComparison.Ordinal) ||
                key.StartsWith("first_stage_model.", StringComparison.Ordinal))
            {
                vae[key] = tensor;
                continue;
            }

            if (key.StartsWith("text_encoder.", StringComparison.Ordinal) ||
                key.StartsWith("text_encoders.", StringComparison.Ordinal))
            {
                textEncoder[key] = tensor;
            }
        }

        // Zeta-Chroma shares this partitioner but has its own embedder width and a dec_net head in place of final_layer,
        // so its layout is checked by its own converter, not against the Z-Image shapes below.
        if (!ZetaChromaCheckpointConverter.IsZetaChroma(transformer))
            ValidateEmbedderShapes(transformer);
        bool isFp8Mix = DetectFp8Mix(transformer);

        return new ConvertedWeights
        {
            Transformer = transformer,
            Vae = vae,
            TextEncoder = textEncoder,
            IsFp8Mix = isFp8Mix,
        };
    }

    /// <summary>Auto-detects layer counts and FP8 status from a transformer dict.</summary>
    public static (int numLayers, int numRefinerLayers, int hidden, int ffnDim, bool isFp8Mix) DetectArchitecture(
        IReadOnlyDictionary<string, Tensor> transformerWeights)
    {
        int maxLayer = -1;
        int maxNoiseRefiner = -1;
        int maxContextRefiner = -1;

        foreach (string key in transformerWeights.Keys)
        {
            if (key.StartsWith("layers.", StringComparison.Ordinal))
            {
                int dot = key.IndexOf('.', 7);
                if (dot > 0 && int.TryParse(key.AsSpan(7, dot - 7), out int idx) && idx > maxLayer)
                    maxLayer = idx;
            }
            else if (key.StartsWith("noise_refiner.", StringComparison.Ordinal))
            {
                int dot = key.IndexOf('.', 14);
                if (dot > 0 && int.TryParse(key.AsSpan(14, dot - 14), out int idx) && idx > maxNoiseRefiner)
                    maxNoiseRefiner = idx;
            }
            else if (key.StartsWith("context_refiner.", StringComparison.Ordinal))
            {
                int dot = key.IndexOf('.', 16);
                if (dot > 0 && int.TryParse(key.AsSpan(16, dot - 16), out int idx) && idx > maxContextRefiner)
                    maxContextRefiner = idx;
            }
        }

        int hidden = 3840;
        int ffnDim = 10240;
        // Hidden is implied by the fused qkv shape: [3*hidden, hidden].
        if (transformerWeights.TryGetValue("layers.0.attention.qkv.weight", out Tensor? qkv))
            hidden = (int)qkv.Shape[1];
        if (transformerWeights.TryGetValue("layers.0.feed_forward.w1.weight", out Tensor? w1))
            ffnDim = (int)w1.Shape[0];

        int numRefiner = Math.Min(maxNoiseRefiner, maxContextRefiner) + 1;
        if (numRefiner <= 0) numRefiner = 2;

        return (maxLayer + 1, numRefiner, hidden, ffnDim, DetectFp8Mix(transformerWeights));
    }

    /// <summary>Strips the optional <c>model.diffusion_model.</c> / <c>transformer.</c> wrapper and the <c>_orig_mod.</c> prefix.</summary>
    private static string UnwrapTransformerKey(string key)
    {
        string transformerKey = key;
        if (key.StartsWith("model.diffusion_model.", StringComparison.Ordinal))
            transformerKey = key["model.diffusion_model.".Length..];
        else if (key.StartsWith("transformer.", StringComparison.Ordinal))
            transformerKey = key["transformer.".Length..];
        if (transformerKey.StartsWith("_orig_mod.", StringComparison.Ordinal))
            transformerKey = transformerKey["_orig_mod.".Length..];
        return transformerKey;
    }

    private static string RenameEmbedderAlias(string transformerKey)
    {
        foreach ((string alias, string canonical) in EmbedderAliases)
        {
            if (transformerKey.StartsWith(alias, StringComparison.Ordinal))
                return canonical + transformerKey[alias.Length..];
        }
        return transformerKey;
    }

    /// <summary>A checkpoint names each embedder once. Finding both the alias and the canonical name for the same
    /// embedder is a conflicting layout, refused by name rather than letting one silently overwrite the other.</summary>
    private static void ValidateEmbedderLayouts(IReadOnlyDictionary<string, Tensor> allWeights)
    {
        foreach ((string alias, string canonical) in EmbedderAliases)
        {
            string? aliasKey = null, canonicalKey = null;
            foreach (string key in allWeights.Keys)
            {
                string transformerKey = UnwrapTransformerKey(key);
                if (aliasKey is null && transformerKey.StartsWith(alias, StringComparison.Ordinal)) aliasKey = key;
                if (canonicalKey is null && transformerKey.StartsWith(canonical, StringComparison.Ordinal)) canonicalKey = key;
            }
            if (aliasKey is not null && canonicalKey is not null)
                throw new ArgumentException(
                    $"Conflicting Z-Image {canonical.TrimEnd('.')} layouts: '{aliasKey}' and '{canonicalKey}' are both present. "
                    + "A checkpoint names this embedder one way only.",
                    nameof(allWeights));
        }
    }

    /// <summary>Shape checks on the embedder and final-layer weights after renaming. The embedder maps the patch
    /// width (inChannels·p²·fPatch, 64 for Z-Image) to the hidden size, and the final layer maps back.</summary>
    private static void ValidateEmbedderShapes(IReadOnlyDictionary<string, Tensor> transformer)
    {
        if (transformer.TryGetValue("x_embedder.weight", out Tensor? x))
        {
            Expect(x.Shape.Rank == 2, "x_embedder.weight", "a rank-2 [hidden, patchDim] weight");
            long hidden = x.Shape[0];
            if (transformer.TryGetValue("x_embedder.bias", out Tensor? xBias))
                Expect(xBias.Shape.Rank == 1 && xBias.Shape[0] == hidden, "x_embedder.bias", $"a [{hidden}] bias");
            if (transformer.TryGetValue("cap_embedder.1.weight", out Tensor? capLinear))
                Expect(capLinear.Shape.Rank == 2 && capLinear.Shape[0] == hidden, "cap_embedder.1.weight", $"hidden size {hidden} on its output axis");
            if (transformer.TryGetValue("final_layer.linear.weight", out Tensor? finalLinear))
            {
                long patchDim = x.Shape[1];
                Expect(finalLinear.Shape.Rank == 2 && finalLinear.Shape[0] == patchDim && finalLinear.Shape[1] == hidden,
                    "final_layer.linear.weight", $"[{patchDim}, {hidden}] (patch dim out, hidden in)");
                if (transformer.TryGetValue("final_layer.linear.bias", out Tensor? finalBias))
                    Expect(finalBias.Shape.Rank == 1 && finalBias.Shape[0] == patchDim, "final_layer.linear.bias", $"a [{patchDim}] bias");
            }
            if (transformer.TryGetValue("final_layer.adaLN_modulation.1.weight", out Tensor? adaLN))
                Expect(adaLN.Shape.Rank == 2 && adaLN.Shape[0] == hidden, "final_layer.adaLN_modulation.1.weight", $"hidden size {hidden} on its output axis");
        }
    }

    private static void Expect(bool ok, string key, string expected)
    {
        if (!ok)
            throw new ArgumentException($"Z-Image embedder '{key}' has the wrong shape; expected {expected}.", key);
    }

    private static bool IsTransformerKey(string key)
    {
        return key.StartsWith("layers.", StringComparison.Ordinal)
            || key.StartsWith("noise_refiner.", StringComparison.Ordinal)
            || key.StartsWith("context_refiner.", StringComparison.Ordinal)
            || key.StartsWith("t_embedder.", StringComparison.Ordinal)
            || key.StartsWith("cap_embedder.", StringComparison.Ordinal)
            || key.StartsWith("x_embedder.", StringComparison.Ordinal)
            || key.StartsWith("final_layer.", StringComparison.Ordinal)
            // Zeta-Chroma pixel decoder head (absent on classic Z-Image; replaces final_layer.*).
            || key.StartsWith("dec_net.", StringComparison.Ordinal)
            || key == "cap_pad_token"
            || key == "x_pad_token";
    }

    private static bool DetectFp8Mix(IReadOnlyDictionary<string, Tensor> transformer)
    {
        if (transformer.TryGetValue("layers.0.attention.qkv.weight", out Tensor? probe))
            return probe.DType == DType.F8E4M3 || probe.DType == DType.F8E5M2;

        foreach (Tensor t in transformer.Values)
        {
            if (t.DType == DType.F8E4M3 || t.DType == DType.F8E5M2)
                return true;
        }
        return false;
    }
}
