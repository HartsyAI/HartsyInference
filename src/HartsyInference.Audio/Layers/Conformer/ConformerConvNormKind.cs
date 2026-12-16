namespace HartsyInference.Audio.Layers.Conformer;

/// <summary>The normalization that follows the depthwise convolution of the convolution module; its activation is
/// <see cref="ConformerLayerConfig.ConvActivation"/>.</summary>
public enum ConformerConvNormKind
{
    /// <summary>A LayerNorm over the channels; the weights carry its scale and bias.</summary>
    LayerNorm,

    /// <summary>A batch norm folded into the depthwise convolution at load time (see <see cref="ConformerWeightFolding"/>); nothing runs here.</summary>
    FoldedBatchNorm,
}
