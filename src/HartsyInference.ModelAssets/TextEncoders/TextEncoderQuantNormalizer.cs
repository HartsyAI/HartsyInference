using HartsyInference.Core.Logging;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.CheckpointConverters.Utils;
using HartsyInference.ModelAssets.Quant;

namespace HartsyInference.ModelAssets.TextEncoders;

/// <summary>Normalizes a HuggingFace-style text-encoder weight dictionary that may carry ComfyUI quantization companions into a form the runtime <c>Linear</c> can consume directly. Concretely it:
/// <list type="bullet">
/// <item>Folds per-tensor fp8 <c>.weight_scale</c> / <c>.scale_weight</c> scalars into <see cref="Tensor.Fp8ScaleFactor"/> (applied for free as the cuBLAS GEMM alpha), via <see cref="CheckpointConvertUtils.ApplyFp8ScaledDequant"/>.</item>
/// <item>Folds <c>int8_tensorwise</c>'s per-output-row <c>.weight_scale</c> and its <c>.comfy_quant</c> descriptor onto <see cref="Tensor.QuantInfo"/>, leaving the weight packed at 1 byte/param (the Gemma 4 12B LTX 2.5 encoder is 15.4 GB int8 against 26 GB BF16), via <see cref="CheckpointConvertUtils.AttachInt8QuantInfo"/>.</item>
/// <item>Drops the <c>.comfy_quant</c> / <c>*_scale</c> companion tensors so they never reach the model.</item>
/// <item>Drops the companions that only a quantized-activation runtime reads: ModelOpt's KV-cache scales <c>.k_scale</c> /
/// <c>.v_scale</c> (an <c>.input_scale</c> is read into <see cref="Tensor.Fp8InputScaleFactor"/> by the fold; its readers are the
/// native fp8 GEMMs and MiniMax-H3's modulate-to-fp8 step, and an encoder's weights reach neither: they are marked off the first
/// and the second is a DiT's).</item>
/// <item>Refuses an fp8 weight that still has a scale companion nothing folded (a 128x128-block <c>.weight_scale_inv</c>, say):
/// the weight would otherwise run unscaled, with no error. Whatever the fold allocated is released before the refusal is thrown.</item>
/// <item>Leaves plain BF16/F16/F32 checkpoints untouched (no copy when there are no companions).</item>
/// </list>
/// <para>If a weight is still in a U8-packed quant format we don't dequantize yet (MXFP4 / svdquant — NVFP4 IS handled, above), this throws a clear, format-named error <b>at load time</b> instead of letting a raw U8 weight reach the GPU and surface as the opaque <c>"GPU cast from U8 to F32 not supported"</c> kernel error mid-generation. The <c>.comfy_quant</c> blob's declared <c>format</c> is included so the message is actionable.</para> Why this exists: text encoders like Qwen3-4B are loaded straight from a raw safetensors file and handed to <see cref="HartsyInference.Diffusion.Models.TextEncoders.LlamaStyleEncoder"/> with no converter in the path, so the per-tensor scale handling every diffusion-backbone converter already does was being skipped for the encoder. Running every encoder load through here closes that gap for all callers at once.</summary>
public static unsafe class TextEncoderQuantNormalizer
{
    /// <summary>Scale companions that describe activations, not the weight: ModelOpt's KV-cache scales on <c>k_proj</c> and <c>v_proj</c>.</summary>
    private static readonly string[] _activationOnlyLeaves = ["k_scale", "v_scale"];

    /// <summary>Normalizes <paramref name="weights"/> as described on the type. Returns a dictionary safe to pass to a text-encoder's <c>LoadWeights</c>. The input is not mutated structurally (a new dict is returned), though <see cref="Tensor.Fp8ScaleFactor"/> may be set on shared fp8 weight tensors.</summary>
    public static Dictionary<string, Tensor> Normalize(IReadOnlyDictionary<string, Tensor> weights)
    {
        // Capture the comfy_quant format declarations before ApplyFp8ScaledDequant drops them, so an
        // unsupported-format error below can name the actual format (e.g. "mxfp4", "svdquant").
        Dictionary<string, string> formats = new();
        foreach (KeyValuePair<string, Tensor> kvp in weights)
        {
            if (!kvp.Key.EndsWith(ComfyQuantDescriptor.Suffix, StringComparison.Ordinal))
                continue;
            ComfyQuantDescriptor? descriptor = CheckpointConvertUtils.TryReadComfyQuant(kvp.Value);
            if (descriptor is not null)
                formats[kvp.Key[..^ComfyQuantDescriptor.Suffix.Length]] = descriptor.Format;
        }

        // int8_tensorwise: move the row scale + rotation onto the weight (it stays packed). fp8_scaled: fold
        // weight_scale into Fp8ScaleFactor. Both then drop their comfy_quant / *_scale companions. Plain
        // checkpoints (no companions) are returned as-is by the util.
        Dictionary<string, Tensor> normalized = CheckpointConvertUtils.ApplyFp8ScaledDequant(new Dictionary<string, Tensor>(weights));
        try
        {
            SettleLeftoverScales(normalized);

            // Anything still U8-packed is a quant format we don't dequantize yet. Fail clearly here rather than
            // deep in a Linear GEMM cast.
            foreach (KeyValuePair<string, Tensor> kvp in normalized)
            {
                if (kvp.Value.DType != DType.U8 || !kvp.Key.EndsWith(".weight", StringComparison.Ordinal))
                    continue;
                string baseKey = kvp.Key[..^".weight".Length];
                string format = formats.TryGetValue(baseKey, out string? f) ? f : "unknown (no comfy_quant tag)";
                throw new NotSupportedException(
                    $"Text-encoder weight '{kvp.Key}' is {format}-quantized (U8-packed), which HartsyInference " +
                    "does not dequantize yet (nvfp4 IS supported and handled upstream — this weight lacks nvfp4's " +
                    "block-scale companions). Use a BF16/F16, fp8_scaled (float8_e4m3fn), or nvfp4 text-encoder checkpoint instead.");
            }
        }
        catch
        {
            ReleaseAllocations(weights, normalized);
            throw;
        }

        return normalized;
    }

    /// <summary>Handles every scale companion the fold left beside a <c>.weight</c>: removes the ones in <see cref="_activationOnlyLeaves"/>,
    /// and refuses any other that sits beside an fp8 weight.</summary>
    /// <exception cref="NotSupportedException">An fp8 weight has a scale companion this engine does not fold.</exception>
    private static void SettleLeftoverScales(Dictionary<string, Tensor> normalized)
    {
        List<string>? dropped = null;
        foreach (KeyValuePair<string, Tensor> kvp in normalized)
        {
            int dot = kvp.Key.LastIndexOf('.');
            if (dot <= 0)
                continue;
            ReadOnlySpan<char> leaf = kvp.Key.AsSpan(dot + 1);
            if (!IsScaleLike(leaf)
                || !normalized.TryGetValue(string.Concat(kvp.Key.AsSpan(0, dot), ".weight"), out Tensor? weight))
                continue;
            if (IsActivationOnly(leaf))
            {
                (dropped ??= []).Add(kvp.Key);
                continue;
            }
            if (weight.DType.IsFp8)
            {
                throw new NotSupportedException(
                    $"Text-encoder weight '{kvp.Key[..dot]}.weight' is fp8 and has a scale companion '{kvp.Key}' ({kvp.Value.DType} "
                    + $"{kvp.Value.Shape}) that HartsyInference does not fold, so the weight would run unscaled and encode the wrong "
                    + "features without an error. Only a scalar .weight_scale or .scale_weight folds onto an fp8 weight. Use a "
                    + "per-tensor fp8, nvfp4 or BF16/F16 build of this text encoder.");
            }
        }
        if (dropped is null)
            return;
        foreach (string key in dropped) normalized.Remove(key);
        Logs.Debug($"[TextEncoderQuantNormalizer] Dropped {dropped.Count} KV-cache scale companion(s) (.k_scale / .v_scale, first "
            + $"'{dropped[0]}'): they quantize a runtime's key/value cache, and this forward keeps activations in float.");
    }

    /// <summary>Disposes the tensors the fold made (an nvfp4 group unpacked, say): those in <paramref name="normalized"/> that
    /// are not the caller's own, by reference. Called when the load is refused, since nothing will hold them.</summary>
    private static void ReleaseAllocations(IReadOnlyDictionary<string, Tensor> weights, Dictionary<string, Tensor> normalized)
    {
        HashSet<Tensor> borrowed = new(weights.Values, ReferenceEqualityComparer.Instance);
        foreach (Tensor tensor in normalized.Values)
        {
            if (!borrowed.Contains(tensor)) tensor.Dispose();
        }
    }

    private static bool IsActivationOnly(ReadOnlySpan<char> leaf)
    {
        foreach (string name in _activationOnlyLeaves)
        {
            if (leaf.SequenceEqual(name)) return true;
        }
        return false;
    }

    /// <summary>True for a companion name that scales or offsets a quantized weight or activation.</summary>
    private static bool IsScaleLike(ReadOnlySpan<char> leaf) =>
        leaf.Contains("scale", StringComparison.OrdinalIgnoreCase) || leaf.Contains("zero_point", StringComparison.OrdinalIgnoreCase);
}
