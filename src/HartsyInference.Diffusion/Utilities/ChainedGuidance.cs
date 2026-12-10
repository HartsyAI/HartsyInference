using HartsyInference.Core.Tensors;

namespace HartsyInference.Diffusion.Utilities;

/// <summary>Guidance over a chain of flow-matching predictions, each one adding a condition to the one before it:
/// <c>v = v0 + sum of scale[i] * (v[i] - v[i-1])</c>. Two predictions make ordinary classifier-free guidance.</summary>
public static class ChainedGuidance
{
    /// <summary>Folds the chain into <c>predictions[0]</c> in place. <paramref name="scales"/> has one entry per later prediction.</summary>
    public static void CombineInPlace(IReadOnlyList<Tensor> predictions, ReadOnlySpan<float> scales)
    {
        Validate(predictions, scales);
        Span<float> result = predictions[0].AsSpan<float>();
        for (int i = 1; i < predictions.Count; i++)
        {
            // Until the first link is added, the result still is the first prediction.
            ReadOnlySpan<float> previous = predictions[i - 1].AsReadOnlySpan<float>(), current = predictions[i].AsReadOnlySpan<float>();
            float scale = scales[i - 1];
            for (int e = 0; e < result.Length; e++) result[e] += scale * (current[e] - previous[e]);
        }
    }

    /// <summary>Folds the chain into <c>predictions[0]</c> in place with adaptive projected guidance on every link, as Bernini-R's
    /// <c>normalized_guidance_chain</c> does without momentum. Each link works on <c>x0 = sample - sigma * v</c>: the difference is
    /// scaled down to <paramref name="normThreshold"/>, and its part parallel to the later prediction is weighted by
    /// <paramref name="eta"/>. The norm and the projection are per latent frame, over channel, height and width.</summary>
    /// <param name="sample">The noisy latent <c>[1, C, T, H, W]</c> the predictions were made from.</param>
    /// <param name="sigma">The sample's noise level; it must be positive.</param>
    /// <param name="normThreshold">The largest norm a difference keeps; zero or less turns the limit off.</param>
    public static void CombineProjectedInPlace(Tensor sample, float sigma, IReadOnlyList<Tensor> predictions, ReadOnlySpan<float> scales,
        float eta, float normThreshold)
    {
        Validate(predictions, scales);
        ArgumentNullException.ThrowIfNull(sample);
        if (!sample.Shape.Equals(predictions[0].Shape) || sample.Shape.Rank != 5 || sample.Shape[0] != 1)
            throw new ArgumentException($"The sample and the predictions must share one [1, C, T, H, W] shape; got {sample.Shape} and {predictions[0].Shape}.", nameof(sample));
        if (!(sigma > 0f)) throw new ArgumentOutOfRangeException(nameof(sigma), sigma, "The projection needs a positive noise level.");

        int channels = (int)sample.Shape[1], frames = (int)sample.Shape[2];
        int plane = checked((int)(sample.Shape[3] * sample.Shape[4]));
        ReadOnlySpan<float> x = sample.AsReadOnlySpan<float>();
        Span<float> result = predictions[0].AsSpan<float>();
        // The first link still needs the base prediction after the sum has started to overwrite it.
        float[] baseline = result.ToArray();
        for (int i = 1; i < predictions.Count; i++)
        {
            ReadOnlySpan<float> previous = i == 1 ? baseline : predictions[i - 1].AsReadOnlySpan<float>();
            ReadOnlySpan<float> current = predictions[i].AsReadOnlySpan<float>();
            for (int frame = 0; frame < frames; frame++)
            {
                double deltaSquared = 0, currentSquared = 0, dot = 0;
                for (int channel = 0; channel < channels; channel++)
                {
                    int start = (channel * frames + frame) * plane;
                    for (int e = start; e < start + plane; e++)
                    {
                        double denoised = x[e] - (double)sigma * current[e];
                        double delta = -(double)sigma * ((double)current[e] - previous[e]);
                        deltaSquared += delta * delta;
                        currentSquared += denoised * denoised;
                        dot += delta * denoised;
                    }
                }
                double norm = Math.Sqrt(deltaSquared);
                double shrink = normThreshold > 0f && norm > normThreshold ? normThreshold / norm : 1.0;
                double parallel = currentSquared > 0 ? dot / currentSquared : 0.0;
                for (int channel = 0; channel < channels; channel++)
                {
                    int start = (channel * frames + frame) * plane;
                    for (int e = start; e < start + plane; e++)
                    {
                        double denoised = x[e] - (double)sigma * current[e];
                        double delta = -(double)sigma * ((double)current[e] - previous[e]);
                        double guided = shrink * (delta - (1.0 - eta) * parallel * denoised);
                        result[e] -= (float)(scales[i - 1] * guided / sigma);
                    }
                }
            }
        }
    }

    private static void Validate(IReadOnlyList<Tensor> predictions, ReadOnlySpan<float> scales)
    {
        ArgumentNullException.ThrowIfNull(predictions);
        if (predictions.Count == 0 || scales.Length != predictions.Count - 1)
            throw new ArgumentException($"A chain of {predictions.Count} predictions needs {Math.Max(0, predictions.Count - 1)} scales; got {scales.Length}.", nameof(scales));
        foreach (Tensor prediction in predictions)
            if (!prediction.Shape.Equals(predictions[0].Shape))
                throw new ArgumentException($"The predictions must share one shape; got {predictions[0].Shape} and {prediction.Shape}.", nameof(predictions));
    }
}
