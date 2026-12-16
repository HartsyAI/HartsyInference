namespace HartsyInference.Vision.Vit;

/// <summary>Shape of a CLIP-style vision transformer that is fed patch embeddings instead of pixels.</summary>
/// <param name="Dim">Width.</param>
/// <param name="Layers">Number of blocks.</param>
/// <param name="Heads">Attention heads.</param>
/// <param name="MlpHidden">MLP inner width.</param>
/// <param name="NormEps">LayerNorm epsilon of the blocks and the pre-norm.</param>
/// <param name="Activation">MLP activation (CLIP uses <see cref="VitActivation.QuickGelu"/>).</param>
public sealed record VitPatchInputConfig(int Dim, int Layers, int Heads, int MlpHidden, float NormEps, VitActivation Activation);
