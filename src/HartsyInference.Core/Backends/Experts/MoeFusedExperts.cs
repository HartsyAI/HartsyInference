using HartsyInference.Core.Tensors;

namespace HartsyInference.Core.Backends.Experts;

/// <summary>The weights of one MoE layer's expert stage for <see cref="IBackend.MoeExpertsFused"/>: the routed experts (per-expert
/// <c>[inter, hidden]</c> gate and up, <c>[hidden, inter]</c> down, each projection resident as one stack) and an optional gated SwiGLU shared
/// expert with an optional F32 <c>[1, hidden]</c> sigmoid gate.</summary>
/// <param name="Gelu">tanh-GELU instead of SiLU on the gates.</param>
public readonly record struct MoeFusedExperts(IReadOnlyList<Tensor> Gate, IReadOnlyList<Tensor> Up, IReadOnlyList<Tensor> Down,
    Tensor? SharedGate, Tensor? SharedUp, Tensor? SharedDown, Tensor? SharedGateScore, bool Gelu)
{
    /// <summary>Whether the layer has a shared expert.</summary>
    public bool HasShared => SharedUp is not null;
}
