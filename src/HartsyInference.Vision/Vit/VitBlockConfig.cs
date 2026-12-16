namespace HartsyInference.Vision.Vit;

/// <summary>Shape and behaviour of one pre-norm ViT block: <c>x + attn(norm1(x))</c> then <c>x + mlp(norm2(x))</c>.</summary>
/// <param name="Dim">Model width.</param>
/// <param name="Heads">Attention heads.</param>
/// <param name="MlpHidden">MLP inner width.</param>
/// <param name="NormEps">LayerNorm epsilon.</param>
/// <param name="Activation">MLP activation.</param>
/// <param name="Window">Window edge in tokens; 0 attends over the whole grid. A grid that is not a multiple of the window is
/// zero-padded after <c>norm1</c>, and the padded tokens take part in attention as keys (the ViTDet / SAM behaviour).</param>
/// <param name="RelPosGrid">Grid edge the relative-position tables were trained for (the window edge for a windowed block); 0 for a
/// block without relative positions. A table of another length is linearly resampled, as SAM does at a larger input.</param>
public sealed record VitBlockConfig(int Dim, int Heads, int MlpHidden, float NormEps, VitActivation Activation, int Window = 0,
    int RelPosGrid = 0)
{
    /// <summary>Width of one head.</summary>
    public int HeadDim => Dim / Heads;

    /// <summary>True when the block adds decomposed relative positions to its attention scores.</summary>
    public bool UsesRelPos => RelPosGrid > 0;
}
