namespace HartsyInference.Audio.Layers.Conformer;

/// <summary>What sits between the depthwise convolution and the closing pointwise convolution of the convolution module.</summary>
public enum ConformerConvNormKind
{
    /// <summary>A LayerNorm over the channels, then GELU; the weights carry its scale and bias.</summary>
    LayerNormGelu,

    /// <summary>A batch norm folded into the depthwise convolution at load time (see <see cref="ConformerWeightFolding"/>), then SiLU.</summary>
    FoldedBatchNormSilu,
}
