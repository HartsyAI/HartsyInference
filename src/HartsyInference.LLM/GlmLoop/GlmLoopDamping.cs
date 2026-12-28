using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Gating;
using HartsyInference.Core.Tensors;

namespace HartsyInference.LLM.GlmLoop;

/// <summary>GLM loop's learned interpolation between a cycle's input and its raw output. One gate per token, shared over channels.</summary>
internal static class GlmLoopDamping
{
    // PyTorch functional RMS normalization without an explicit epsilon uses the accumulator dtype's machine epsilon.
    private const float Epsilon = 1f / 8388608;

    /// <summary>Apply one cycle's gate to F32 [tokens, hidden] states. Unit gain is the shared all-ones vector for the unweighted norm.</summary>
    public static void Apply(IBackend backend, Tensor output, Tensor input, Tensor candidate, Tensor unitGain, Tensor weight, Tensor bias)
    {
        if (input.Shape.Rank != 2 || candidate.Shape != input.Shape || output.Shape != input.Shape
            || input.DType != DType.F32 || candidate.DType != DType.F32 || output.DType != DType.F32)
            throw new ArgumentException("Damping requires three matching [tokens, hidden] F32 tensors.");
        long hidden = input.Shape[1];
        if (weight.Shape != new TensorShape(1, hidden) || bias.Shape != new TensorShape(1) || unitGain.Shape != new TensorShape(hidden))
            throw new ArgumentException("Damping requires a [1, hidden] weight, [1] bias and [hidden] unit gain.");

        using Tensor norm = new(input.Shape, DType.F32);
        using Tensor logits = new(new TensorShape(input.Shape[0], 1), DType.F32);
        using Tensor gates = new(logits.Shape, DType.F32);
        using Tensor delta = new(input.Shape, DType.F32);
        backend.RmsNorm(norm, input, unitGain, Epsilon);
        backend.Linear(logits, norm, weight, bias);
        backend.Sigmoid(gates, logits);
        backend.AffineMix(delta, candidate, input, 1f, -1f);
        backend.GroupScale(delta, delta, gates, GroupScaleSpec.PerRow());
        backend.Add(output, input, delta);
    }
}
