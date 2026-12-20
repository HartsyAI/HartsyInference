using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Layers;

/// <summary>In-place channel normalization of a channels-first F32 tensor.</summary>
internal static unsafe class ChannelNorm
{
    /// <summary>Normalizes each frame and optionally applies exact GELU after the affine transform.</summary>
    public static void ApplyInPlace(Tensor x, Tensor gamma, Tensor beta, int channels, int frames, bool geluAfter, double epsilon = 1e-5)
    {
        System.Diagnostics.Debug.Assert(channels > 0 && frames > 0 && x.ElementCount == (long)channels * frames
            && gamma.ElementCount >= channels && beta.ElementCount >= channels);
        System.Diagnostics.Debug.Assert(x.DType == DType.F32 && gamma.DType == DType.F32 && beta.DType == DType.F32);
        float* xp = (float*)x.DataPointer, g = (float*)gamma.DataPointer, be = (float*)beta.DataPointer;
        for (int j = 0; j < frames; j++)
        {
            double mean = 0;
            for (int c = 0; c < channels; c++) mean += xp[(long)c * frames + j];
            mean /= channels;
            double variance = 0;
            for (int c = 0; c < channels; c++) { double d = xp[(long)c * frames + j] - mean; variance += d * d; }
            variance /= channels;
            float inv = (float)(1.0 / Math.Sqrt(variance + epsilon));
            for (int c = 0; c < channels; c++)
            {
                float value = ((xp[(long)c * frames + j] - (float)mean) * inv) * g[c] + be[c];
                xp[(long)c * frames + j] = geluAfter ? Activations.ErfGelu(value) : value;
            }
        }
    }
}
