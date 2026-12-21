using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Weights;

/// <summary>Host-side conversions for audio checkpoint tensors.</summary>
internal static class AudioWeightConversion
{
    /// <summary>Widens floating weights to F32 and records new tensors for disposal; other tensors remain borrowed.</summary>
    public static Dictionary<string, Tensor> ToF32(IReadOnlyDictionary<string, Tensor> raw, List<Tensor> converted)
    {
        Dictionary<string, Tensor> result = new(raw.Count);
        foreach ((string key, Tensor tensor) in raw)
        {
            if (!tensor.DType.IsFloatingPoint)
            {
                result[key] = tensor;
                continue;
            }
            Tensor f32 = TensorCasts.EnsureF32(tensor);
            if (!ReferenceEquals(f32, tensor)) converted.Add(f32);
            result[key] = f32;
        }
        return result;
    }
}
