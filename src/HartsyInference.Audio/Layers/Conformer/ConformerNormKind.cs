namespace HartsyInference.Audio.Layers.Conformer;

/// <summary>How a Conformer sublayer normalizes its input.</summary>
public enum ConformerNormKind
{
    /// <summary>Mean-centred with a weight and a bias.</summary>
    LayerNorm,

    /// <summary>Root-mean-square with a weight only.</summary>
    RmsNorm,
}
