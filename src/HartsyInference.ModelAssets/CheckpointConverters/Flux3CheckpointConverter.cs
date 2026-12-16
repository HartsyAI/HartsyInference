using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.CheckpointConverters.Utils;
using HartsyInference.ModelAssets.Quant;

namespace HartsyInference.ModelAssets.CheckpointConverters;

/// <summary>Converts a FLUX.3 Klein transformer checkpoint (BFL / ComfyUI single file, optionally under
/// <c>model.diffusion_model.</c>, or the diffusers <c>transformer/</c> shards) to the layout <c>Flux3Transformer</c> loads.
/// The target names are ComfyUI's. Diffusers names map through <see cref="Flux3KeyNames.FromDiffusers"/>, with the final
/// adaLN's halves swapped back to <c>[shift | scale]</c>. A fused <c>qkv</c> is split into
/// <c>q_proj</c>/<c>k_proj</c>/<c>v_proj</c> (quant-aware, so fp8, int8 and NVFP4 companions follow their rows), and
/// <c>.scale</c> is accepted for the Q/K norm weights. Bundled <c>vae.</c> and
/// <c>text_encoders.</c> trees are left to their own loaders; any other unrecognized key is refused rather than dropped.</summary>
public static class Flux3CheckpointConverter
{
    private const string WeightSuffix = ".weight";

    /// <summary>Component trees an all-in-one file may bundle, which belong to other loaders.</summary>
    private static readonly string[] BundledRoots = ["vae.", "text_encoders.", "first_stage_model.", "conditioner."];

    /// <summary>ComfyUI's FLUX.3 signature (<c>model_detection.py</c>), in BFL or diffusers names: a per-mode image block plus the
    /// joint text modulation.</summary>
    public static bool MatchesByKeys(IEnumerable<string> keys)
    {
        ArgumentNullException.ThrowIfNull(keys);
        bool hasContentBlock = false;
        bool hasJointModulation = false;
        foreach (string raw in keys)
        {
            string key = CheckpointConvertUtils.StripTransformerPrefix(raw);
            hasContentBlock |= key.StartsWith("content_mode_blocks.image.0.attn_out.", StringComparison.Ordinal)
                || key.StartsWith("mode_blocks.image.0.attn.to_out.0.", StringComparison.Ordinal);
            hasJointModulation |= key.StartsWith("single_stream_modulations.txt.lin.", StringComparison.Ordinal)
                || key.StartsWith("single_stream_modulations.txt.linear.", StringComparison.Ordinal);
            if (hasContentBlock && hasJointModulation)
                return true;
        }
        return false;
    }

    /// <summary>Converts the transformer weights. Quantization companions must already be folded (open the file through
    /// <c>CheckpointSource</c>).</summary>
    public static Dictionary<string, Tensor> ConvertTransformer(IReadOnlyDictionary<string, Tensor> allWeights)
    {
        ArgumentNullException.ThrowIfNull(allWeights);
        CheckpointConvertUtils.RequireFoldedCompanions(allWeights, nameof(Flux3CheckpointConverter));
        Dictionary<string, Tensor> output = new Dictionary<string, Tensor>(allWeights.Count + 64, StringComparer.Ordinal);
        foreach (KeyValuePair<string, Tensor> entry in allWeights)
        {
            string key = CheckpointConvertUtils.StripTransformerPrefix(entry.Key);
            // ComfyUI's attention hint is not a weight; the recipe reports it.
            if (StartsWithAny(key, BundledRoots) || ComfyAttentionHint.IsHint(key))
                continue;
            if (key.EndsWith(WeightSuffix, StringComparison.Ordinal) && Flux3KeyNames.FromDiffusers(key[..^WeightSuffix.Length]) is { } module)
            {
                output[module + WeightSuffix] = module == Flux3KeyNames.FinalAdaLn
                    ? CheckpointConvertUtils.SwapScaleShiftHalves(entry.Value) : entry.Value;
                continue;
            }
            if (!Flux3KeyNames.IsBfl(key))
                throw new NotSupportedException($"FLUX.3 checkpoint key '{entry.Key}' is not part of the FLUX.3 transformer.");
            ConvertKey(key, entry.Value, output);
        }
        if (output.Count == 0)
            throw new InvalidDataException("FLUX.3 checkpoint contains no transformer weights.");
        return output;
    }

    private static void ConvertKey(string key, Tensor tensor, Dictionary<string, Tensor> output)
    {
        const string fusedSuffix = "." + Flux3KeyNames.FusedQkvLeaf + ".weight";
        if (key.EndsWith(fusedSuffix, StringComparison.Ordinal))
        {
            if (tensor.Shape.Rank != 2 || tensor.Shape[0] % 3 != 0)
                throw new InvalidDataException($"FLUX.3 fused '{key}' has shape {tensor.Shape}; expected [3·D, D].");
            string blockPrefix = key[..^fusedSuffix.Length];
            CheckpointConvertUtils.SplitQkvWeight(tensor, (int)(tensor.Shape[0] / 3), blockPrefix,
                Flux3KeyNames.SplitQkvLeaves[0], Flux3KeyNames.SplitQkvLeaves[1], Flux3KeyNames.SplitQkvLeaves[2], output);
            return;
        }
        if (key.EndsWith("_norm.scale", StringComparison.Ordinal))
        {
            output[key[..^".scale".Length] + ".weight"] = tensor;
            return;
        }
        output[key] = tensor;
    }

    private static bool StartsWithAny(string key, string[] prefixes)
    {
        foreach (string prefix in prefixes)
        {
            if (key.StartsWith(prefix, StringComparison.Ordinal))
                return true;
        }
        return false;
    }
}
