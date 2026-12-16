using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer;

namespace HartsyInference.LLM.Ssm;

/// <summary>Applies the output scales an NVFP4 GGUF ships beside its weights. llama.cpp's NVFP4 repack (pin
/// <c>66a3b01b0a243f119b144abfa7122b1677ea9114</c>) writes a <c>&lt;name&gt;.scale</c> tensor next to every weight it packs, one F32 per tensor or one per
/// expert of a stacked tensor, and multiplies that weight's matmul product by it. A product scale equals a scale on the weight, so it folds into the
/// weight's F32 expansion. The <c>.input_scale</c> tensors are not read: that pin loads them and never uses them.</summary>
internal static class GgufOutputScales
{
    private const string Suffix = ".scale";

    /// <summary>Folds every <c>&lt;name&gt;.scale</c> in <paramref name="weights"/> into <c>&lt;name&gt;.weight</c> and drops the scale tensor from the
    /// dictionary. A file whose scales are all 1 changes nothing. A scale other than 1 needs the weight to be an F32 copy this load owns
    /// (<paramref name="expanded"/>), because the quantized matmuls do not carry a scale; any other case is refused rather than loaded wrong.</summary>
    internal static void Fold(Dictionary<string, Tensor> weights, IReadOnlyList<Tensor> expanded)
    {
        ArgumentNullException.ThrowIfNull(weights);
        ArgumentNullException.ThrowIfNull(expanded);
        foreach (string scaleKey in weights.Keys.Where(static k => k.EndsWith(Suffix, StringComparison.Ordinal)).ToList())
        {
            Tensor scale = weights[scaleKey];
            weights.Remove(scaleKey);
            string weightKey = scaleKey[..^Suffix.Length] + ".weight";
            if (scale.DType != DType.F32)
            {
                throw new InvalidDataException($"'{scaleKey}' must be F32, it is {scale.DType.Name}.");
            }
            ReadOnlySpan<float> values = scale.AsReadOnlySpan<float>();
            if (values.IndexOfAnyExcept(1f) < 0)
            {
                continue;
            }
            if (!weights.TryGetValue(weightKey, out Tensor? weight))
            {
                throw new InvalidDataException($"'{scaleKey}' scales '{weightKey}', which the file does not have.");
            }
            bool owned = false;
            foreach (Tensor copy in expanded)
            {
                owned |= ReferenceEquals(copy, weight);
            }
            if (!owned || weight.DType != DType.F32)
            {
                throw new NotSupportedException(
                    $"'{weightKey}' has an output scale other than 1, which only the F32 expansion applies (load with dequantizeToF32).");
            }
            if (weight.ElementCount % values.Length != 0)
            {
                throw new InvalidDataException($"{values.Length} scales do not divide the {weight.ElementCount} values of '{weightKey}'.");
            }
            StackedExperts.ScaleExperts(weight, values, values.Length);
        }
    }
}
