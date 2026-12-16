using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Layers.Conformer;

/// <summary>The tensors of one Conformer feed-forward: its pre-norm and its projections. Matrices may be held in any dtype the backend's
/// Linear accepts; norm weights and biases are F32. Nothing here is owned by the record.</summary>
public sealed record ConformerFeedForwardWeights
{
    /// <summary>Pre-norm weight.</summary>
    public required Tensor NormWeight { get; init; }

    /// <summary>Pre-norm bias; null for an RMS norm.</summary>
    public Tensor? NormBias { get; init; }

    /// <summary>Gate projection <c>[intermediate, dim]</c>; null for the GELU shape.</summary>
    public Tensor? Gate { get; init; }

    /// <summary>Gate bias.</summary>
    public Tensor? GateBias { get; init; }

    /// <summary>Up projection <c>[intermediate, dim]</c>.</summary>
    public required Tensor Up { get; init; }

    /// <summary>Up bias.</summary>
    public Tensor? UpBias { get; init; }

    /// <summary>Down projection <c>[dim, intermediate]</c>.</summary>
    public required Tensor Down { get; init; }

    /// <summary>Down bias.</summary>
    public Tensor? DownBias { get; init; }

    /// <summary>Every tensor the record holds.</summary>
    public IEnumerable<Tensor> Enumerate()
    {
        yield return NormWeight;
        foreach (Tensor? tensor in new[] { NormBias, Gate, GateBias, Up, UpBias, Down, DownBias })
        {
            if (tensor is not null)
            {
                yield return tensor;
            }
        }
    }
}
