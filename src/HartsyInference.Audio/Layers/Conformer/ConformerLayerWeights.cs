using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Layers.Conformer;

/// <summary>The tensors of one Conformer layer, keyed by role rather than by checkpoint name: a model maps its own keys onto this. The layer
/// reads them and owns none. Convolution weights are <c>[out, in, taps]</c> as in the checkpoints.</summary>
public sealed record ConformerLayerWeights
{
    /// <summary>First feed-forward.</summary>
    public required ConformerFeedForwardWeights FeedForward1 { get; init; }

    /// <summary>Attention pre-norm weight.</summary>
    public required Tensor AttentionNormWeight { get; init; }

    /// <summary>Attention pre-norm bias; null for an RMS norm.</summary>
    public Tensor? AttentionNormBias { get; init; }

    /// <summary>Query projection <c>[dim, dim]</c>.</summary>
    public required Tensor Query { get; init; }

    /// <summary>Query bias.</summary>
    public Tensor? QueryBias { get; init; }

    /// <summary>Key projection.</summary>
    public required Tensor Key { get; init; }

    /// <summary>Key bias.</summary>
    public Tensor? KeyBias { get; init; }

    /// <summary>Value projection.</summary>
    public required Tensor Value { get; init; }

    /// <summary>Value bias.</summary>
    public Tensor? ValueBias { get; init; }

    /// <summary>Output projection.</summary>
    public required Tensor Output { get; init; }

    /// <summary>Output bias.</summary>
    public Tensor? OutputBias { get; init; }

    /// <summary>Per-head query norm weight <c>[headDim]</c>; required when the config asks for query and key norms.</summary>
    public Tensor? QueryNormWeight { get; init; }

    /// <summary>Per-head key norm weight <c>[headDim]</c>.</summary>
    public Tensor? KeyNormWeight { get; init; }

    /// <summary>Convolution module pre-norm weight.</summary>
    public required Tensor ConvNormWeight { get; init; }

    /// <summary>Convolution module pre-norm bias; null for an RMS norm.</summary>
    public Tensor? ConvNormBias { get; init; }

    /// <summary>Pointwise expansion <c>[2 x dim, dim, 1]</c>, gated over the channel axis.</summary>
    public required Tensor ConvPointwise1 { get; init; }

    /// <summary>Pointwise expansion bias.</summary>
    public Tensor? ConvPointwise1Bias { get; init; }

    /// <summary>Depthwise convolution <c>[dim, 1, kernel]</c> (with a folded batch norm already applied where the config asks for one).</summary>
    public required Tensor ConvDepthwise { get; init; }

    /// <summary>Depthwise bias.</summary>
    public Tensor? ConvDepthwiseBias { get; init; }

    /// <summary>Inner LayerNorm weight over the channels; required for <see cref="ConformerConvNormKind.LayerNormGelu"/>.</summary>
    public Tensor? ConvInnerNormWeight { get; init; }

    /// <summary>Inner LayerNorm bias.</summary>
    public Tensor? ConvInnerNormBias { get; init; }

    /// <summary>Pointwise contraction <c>[dim, dim, 1]</c>.</summary>
    public required Tensor ConvPointwise2 { get; init; }

    /// <summary>Pointwise contraction bias.</summary>
    public Tensor? ConvPointwise2Bias { get; init; }

    /// <summary>Second feed-forward.</summary>
    public required ConformerFeedForwardWeights FeedForward2 { get; init; }

    /// <summary>Closing LayerNorm weight; required when the config closes the layer with a norm.</summary>
    public Tensor? FinalNormWeight { get; init; }

    /// <summary>Closing LayerNorm bias.</summary>
    public Tensor? FinalNormBias { get; init; }

    /// <summary>Every tensor the record holds, for a caller that places the weights ahead of a forward.</summary>
    public IEnumerable<Tensor> Enumerate()
    {
        foreach (Tensor tensor in FeedForward1.Enumerate())
        {
            yield return tensor;
        }
        foreach (Tensor? tensor in new[]
        {
            AttentionNormWeight, AttentionNormBias, Query, QueryBias, Key, KeyBias, Value, ValueBias, Output, OutputBias,
            QueryNormWeight, KeyNormWeight, ConvNormWeight, ConvNormBias, ConvPointwise1, ConvPointwise1Bias, ConvDepthwise,
            ConvDepthwiseBias, ConvInnerNormWeight, ConvInnerNormBias, ConvPointwise2, ConvPointwise2Bias,
        })
        {
            if (tensor is not null)
            {
                yield return tensor;
            }
        }
        foreach (Tensor tensor in FeedForward2.Enumerate())
        {
            yield return tensor;
        }
        if (FinalNormWeight is not null)
        {
            yield return FinalNormWeight;
        }
        if (FinalNormBias is not null)
        {
            yield return FinalNormBias;
        }
    }
}
