using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer;

namespace HartsyInference.LLM.Ssm;

/// <summary>Applies the output scales an NVFP4 GGUF ships beside its weights. llama.cpp's NVFP4 repack (pin
/// <c>66a3b01b0a243f119b144abfa7122b1677ea9114</c>) writes a <c>&lt;name&gt;.scale</c> tensor next to every weight it packs, one F32 per tensor or one per
/// expert of a stacked tensor, and multiplies that weight's matmul product by it. The <c>.input_scale</c> tensors are not read: that pin loads
/// them and never uses them.</summary>
/// <remarks>A product scale equals a scale on the weight. A weight expanded to F32 by this load takes it in place. A weight that stays packed
/// carries it as <see cref="Tensor.Fp8ScaleFactor"/>, which a backend that multiplies by packed weights applies in the GEMM's alpha, after the
/// accumulate and outside the packed values, so no value is rounded by it. A packed weight the load widens to F16 afterwards (the value-head untile) takes it in its values. A stacked tensor's per-expert scales go to each expert's view as it is
/// split (<see cref="TakeStack"/>). A scale nothing applied is refused by <see cref="EnsureAllApplied"/> rather than loaded wrong.</remarks>
internal sealed class GgufOutputScales
{
    private const string Suffix = ".scale";

    private readonly Dictionary<string, float[]> _pending = new(StringComparer.Ordinal);

    /// <summary>Reads every <c>&lt;name&gt;.scale</c> in <paramref name="weights"/>, drops it from the dictionary and applies it where it can
    /// be applied at once: into an F32 copy this load owns (<paramref name="expanded"/>). A scale of 1 changes nothing. A scale on a packed
    /// weight is kept for <see cref="ApplyToTensors"/> or <see cref="TakeStack"/>; on any other weight it is refused.</summary>
    internal static GgufOutputScales Fold(Dictionary<string, Tensor> weights, IReadOnlyList<Tensor> expanded)
    {
        ArgumentNullException.ThrowIfNull(weights);
        ArgumentNullException.ThrowIfNull(expanded);
        GgufOutputScales scales = new();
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
            if (IsOwned(expanded, weight) && weight.DType == DType.F32)
            {
                if (weight.ElementCount % values.Length != 0)
                {
                    throw new InvalidDataException($"{values.Length} scales do not divide the {weight.ElementCount} values of '{weightKey}'.");
                }
                StackedExperts.ScaleExperts(weight, values, values.Length);
            }
            else if (weight.DType.IsQuantized)
            {
                scales._pending[weightKey] = values.ToArray();
            }
            else
            {
                throw new NotSupportedException(
                    $"'{weightKey}' ({weight.DType.Name}) has an output scale other than 1, which only an F32 expansion or a packed weight applies.");
            }
        }
        return scales;
    }

    /// <summary>Applies each remaining single scale to its weight. A weight still packed carries it as <see cref="Tensor.Fp8ScaleFactor"/>. A
    /// weight this load widened to F16 or F32 (one of <paramref name="owned"/>, as the value-head untile makes of a packed one) takes it in its
    /// values instead: the CPU GEMM reads the factor only for FP8 weights, so a factor left on a widened tensor would be dropped there. Call after
    /// the weights are in their final tensors: a tensor a later step replaces would take its scale with it. A stacked tensor's scales stay for
    /// <see cref="TakeStack"/>.</summary>
    /// <exception cref="InvalidDataException">The scaled values do not fit the F16 a widened weight holds.</exception>
    internal void ApplyToTensors(IReadOnlyDictionary<string, Tensor> weights, IReadOnlyList<Tensor>? owned = null)
    {
        ArgumentNullException.ThrowIfNull(weights);
        foreach ((string key, float[] values) in _pending.ToList())
        {
            if (values.Length != 1 || !weights.TryGetValue(key, out Tensor? weight) || weight.Shape.Rank > 2)
            {
                continue;
            }
            if (owned is not null && IsOwned(owned, weight) && (weight.DType == DType.F16 || weight.DType == DType.F32))
            {
                ScaleValues(weight, values[0], key);
            }
            else
            {
                weight.Fp8ScaleFactor *= values[0];
            }
            _pending.Remove(key);
        }
    }

    private static void ScaleValues(Tensor weight, float scale, string key)
    {
        if (weight.DType == DType.F32)
        {
            foreach (ref float value in weight.AsSpan<float>()) value *= scale;
            return;
        }
        Span<Half> halves = weight.AsSpan<Half>();
        foreach (ref Half value in halves)
        {
            float scaled = (float)value * scale;
            if (!float.IsFinite(scaled) || MathF.Abs(scaled) > (float)Half.MaxValue)
            {
                throw new InvalidDataException($"'{key}' times its output scale {scale} does not fit F16.");
            }
            value = (Half)scaled;
        }
    }

    /// <summary>The per-expert scales of the stacked tensor <paramref name="weightKey"/>, removed from the pending set; null when it has none.</summary>
    internal float[]? TakeStack(string weightKey, int experts)
    {
        if (!_pending.Remove(weightKey, out float[]? values))
        {
            return null;
        }
        if (values.Length != experts)
        {
            throw new InvalidDataException($"'{weightKey}' has {values.Length} output scales for {experts} experts.");
        }
        return values;
    }

    /// <summary>Refuses a file whose scale no step applied.</summary>
    internal void EnsureAllApplied()
    {
        if (_pending.Count > 0)
        {
            throw new NotSupportedException($"No output scale could be applied to: {string.Join(", ", _pending.Keys)}.");
        }
    }

    private static bool IsOwned(IReadOnlyList<Tensor> owned, Tensor tensor)
    {
        foreach (Tensor copy in owned)
        {
            if (ReferenceEquals(copy, tensor))
            {
                return true;
            }
        }
        return false;
    }
}
