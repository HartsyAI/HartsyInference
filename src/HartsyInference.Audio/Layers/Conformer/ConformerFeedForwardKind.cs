namespace HartsyInference.Audio.Layers.Conformer;

/// <summary>The feed-forward shape of a Conformer layer.</summary>
public enum ConformerFeedForwardKind
{
    /// <summary>Up projection, exact GELU, down projection.</summary>
    GeluErf,

    /// <summary>Gate and up projections, SiLU on the gate, product, down projection.</summary>
    SwiGlu,
}
