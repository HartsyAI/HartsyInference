using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Models.Mert2;

/// <summary>Pieces of MERT-v2 that no <see cref="IBackend"/> op covers directly: the checkpoint's BF16-to-F32
/// load with explicit ownership and ConvNeXt-V2's GlobalResponseNorm.</summary>
internal static unsafe class Mert2Ops
{
    /// <summary>Fetches a weight as F32 and checks its shape. A converted tensor is appended to
    /// <paramref name="owned"/> because the model must free it; an already-F32 tensor still belongs to the
    /// checkpoint loader and is not added.
    ///
    /// <para>The geometry here is hardcoded from the released constructor defaults rather than inferred from the
    /// file, which is correct for this checkpoint but only safe if a differently shaped one fails loudly.
    /// <see cref="IBackend.Linear"/> derives its row count from the element count, so an unchecked weight of the
    /// wrong width would be silently mis-read instead of rejected.</para></summary>
    public static Tensor Load(IReadOnlyDictionary<string, Tensor> weights, string key, List<Tensor> owned, params long[] shape) =>
        CheckpointTensors.RequireF32(weights, "MERT2", key, owned, shape);

    /// <summary>ConvNeXt-V2 GlobalResponseNorm over <c>x [frames, channels]</c>:
    /// <c>out = weight·(x·n) + bias + x</c>, where <c>n</c> is each channel's L2 norm across the WHOLE time axis
    /// divided by the mean of those norms. Folding the residual into the broadcast makes it one pass:
    /// <c>out = x·(weight·n + 1) + bias</c>.
    ///
    /// <para>The reduction is expressed as a <c>[1, frames] × [frames, channels]</c> GEMM so it runs wherever the
    /// activations already live instead of dragging them back to the host.</para></summary>
    /// <param name="weight">Host copy of the learned gain; it is folded into a scalar per channel here rather than
    /// handed to a backend op, so the model never reads a possibly device-resident weight's host pointer.</param>
    /// <param name="ones">A <c>[1, frames]</c> tensor of ones, reused across calls.</param>
    /// <param name="squared">Scratch shaped like <paramref name="x"/>.</param>
    public static void GlobalResponseNorm(IBackend backend, Tensor output, Tensor x, ReadOnlySpan<float> weight,
        Tensor bias, Tensor ones, Tensor squared)
    {
        int channels = (int)x.Shape[x.Shape.Rank - 1];
        backend.Mul(squared, x, x);
        // Freshly allocated rather than pooled: the scale below is written on the host, and a backend that caches a
        // device copy per tensor object would serve the previous layer's values for a reused buffer.
        using Tensor sums = new(new TensorShape(1, channels), DType.F32);
        backend.MatMul(sums, ones, squared);

        float* sumValues = (float*)sums.DataPointer;
        using Tensor scale = new(new TensorShape(1, channels), DType.F32);
        float* scaleValues = (float*)scale.DataPointer;
        float mean = 0f;
        for (int c = 0; c < channels; c++)
        {
            scaleValues[c] = MathF.Sqrt(sumValues[c]);
            mean += scaleValues[c];
        }
        float divisor = mean / channels + 1e-6f;
        for (int c = 0; c < channels; c++)
        {
            scaleValues[c] = weight[c] * (scaleValues[c] / divisor) + 1f;
        }
        backend.AffineBroadcastLastDim(output, x, scale, bias);
    }
}
