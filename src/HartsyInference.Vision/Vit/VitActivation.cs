namespace HartsyInference.Vision.Vit;

/// <summary>The MLP activation of a <see cref="VitBlock"/>.</summary>
public enum VitActivation
{
    /// <summary>Exact erf GELU (<c>nn.GELU()</c>, SAM and SigLIP).</summary>
    GeluErf,

    /// <summary>OpenAI CLIP's <c>x·sigmoid(1.702·x)</c>.</summary>
    QuickGelu,
}
