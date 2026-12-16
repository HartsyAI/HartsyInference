namespace HartsyInference.Audio.Layers.Conformer;

/// <summary>An activation of a Conformer layer.</summary>
public enum ConformerActivation
{
    /// <summary>Exact (erf) GELU.</summary>
    GeluErf,

    /// <summary>SiLU (swish).</summary>
    Silu,
}
