namespace HartsyInference.Audio.Layers.Conformer;

/// <summary>The shape of a Conformer feed-forward; its activation is <see cref="ConformerLayerConfig.FeedForwardActivation"/>.</summary>
public enum ConformerFeedForwardKind
{
    /// <summary>Up projection, activation, down projection.</summary>
    Plain,

    /// <summary>Gate and up projections, the activation on the gate, product, down projection.</summary>
    Gated,
}
