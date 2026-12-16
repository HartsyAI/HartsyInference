using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Layers.Conformer;

/// <summary>Load-time algebra on Conformer weights, kept out of the forward pass.</summary>
public static unsafe class ConformerWeightFolding
{
    /// <summary>Folds an inference-mode batch norm that follows a depthwise convolution into the convolution: each channel's taps are
    /// scaled by <c>gamma / sqrt(var + eps)</c> and its bias becomes <c>(bias - mean) x that + beta</c>. Both results are new F32 tensors the
    /// caller owns; every input is read as F32 or widened on the way.</summary>
    /// <param name="weight">Depthwise taps <c>[channels, 1, kernel]</c>.</param>
    /// <param name="bias">Depthwise bias <c>[channels]</c>, or null for none.</param>
    public static (Tensor Weight, Tensor Bias) FoldBatchNorm(Tensor weight, Tensor? bias, Tensor gamma, Tensor beta, Tensor runningMean,
        Tensor runningVar, float eps)
    {
        ArgumentNullException.ThrowIfNull(weight);
        ArgumentNullException.ThrowIfNull(gamma);
        ArgumentNullException.ThrowIfNull(beta);
        ArgumentNullException.ThrowIfNull(runningMean);
        ArgumentNullException.ThrowIfNull(runningVar);
        if (weight.Shape.Rank != 3 || weight.Shape[1] != 1)
        {
            throw new ArgumentException($"A depthwise convolution is [channels, 1, kernel]; got {weight.Shape}.", nameof(weight));
        }
        int channels = (int)weight.Shape[0];
        int taps = (int)weight.Shape[2];
        using Tensor taps32 = weight.CastTo(DType.F32);
        using Tensor gamma32 = Widened(gamma, channels, nameof(gamma));
        using Tensor beta32 = Widened(beta, channels, nameof(beta));
        using Tensor mean32 = Widened(runningMean, channels, nameof(runningMean));
        using Tensor var32 = Widened(runningVar, channels, nameof(runningVar));
        using Tensor? bias32 = bias is null ? null : Widened(bias, channels, nameof(bias));

        Tensor foldedWeight = new(weight.Shape, DType.F32);
        Tensor foldedBias = new(new TensorShape(channels), DType.F32);
        float* source = (float*)taps32.DataPointer;
        float* target = (float*)foldedWeight.DataPointer;
        float* outBias = (float*)foldedBias.DataPointer;
        for (int c = 0; c < channels; c++)
        {
            float scale = ((float*)gamma32.DataPointer)[c] / MathF.Sqrt(((float*)var32.DataPointer)[c] + eps);
            for (int t = 0; t < taps; t++)
            {
                target[c * taps + t] = source[c * taps + t] * scale;
            }
            float own = bias32 is null ? 0f : ((float*)bias32.DataPointer)[c];
            outBias[c] = (own - ((float*)mean32.DataPointer)[c]) * scale + ((float*)beta32.DataPointer)[c];
        }
        return (foldedWeight, foldedBias);
    }

    private static Tensor Widened(Tensor tensor, int length, string name)
    {
        if (tensor.Shape.Rank != 1 || tensor.Shape[0] != length)
        {
            throw new ArgumentException($"Expected [{length}], got {tensor.Shape}.", name);
        }
        return tensor.CastTo(DType.F32);
    }
}
