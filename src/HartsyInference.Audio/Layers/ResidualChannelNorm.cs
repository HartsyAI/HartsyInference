using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Layers;

/// <summary>Residual addition and channel-wise normalization for <c>[1, channels, frames]</c> tensors.</summary>
internal static unsafe class ResidualChannelNorm
{
    /// <summary>Returns a new normalized tensor; the input tensors remain borrowed.</summary>
    public static Tensor Apply(Tensor x, Tensor delta, Tensor gamma, Tensor beta, int channels, int frames,
        double epsilon = 1e-5)
    {
        System.Diagnostics.Debug.Assert(channels > 0 && frames > 0 && x.ElementCount == (long)channels * frames
            && delta.ElementCount == x.ElementCount && gamma.ElementCount >= channels && beta.ElementCount >= channels);
        System.Diagnostics.Debug.Assert(x.DType == DType.F32 && delta.DType == DType.F32
            && gamma.DType == DType.F32 && beta.DType == DType.F32);
        Tensor output = new(new TensorShape(1, channels, frames), DType.F32);
        float* xp = (float*)x.DataPointer, dp = (float*)delta.DataPointer, op = (float*)output.DataPointer;
        float* g = (float*)gamma.DataPointer, be = (float*)beta.DataPointer;
        for (int j = 0; j < frames; j++)
        {
            double mean = 0;
            for (int c = 0; c < channels; c++) mean += xp[(long)c * frames + j] + dp[(long)c * frames + j];
            mean /= channels;
            double variance = 0;
            for (int c = 0; c < channels; c++)
            {
                double d = xp[(long)c * frames + j] + dp[(long)c * frames + j] - mean;
                variance += d * d;
            }
            variance /= channels;
            float inv = (float)(1.0 / Math.Sqrt(variance + epsilon));
            for (int c = 0; c < channels; c++)
            {
                float value = xp[(long)c * frames + j] + dp[(long)c * frames + j];
                op[(long)c * frames + j] = ((value - (float)mean) * inv) * g[c] + be[c];
            }
        }
        return output;
    }
}
