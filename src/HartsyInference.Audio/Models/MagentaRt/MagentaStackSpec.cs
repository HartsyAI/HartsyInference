namespace HartsyInference.Audio.Models.MagentaRt;

/// <summary>The sizes of one transformer stack of the Magenta RT depthformer (upstream's <c>ModelSpec</c>).</summary>
/// <param name="Layers">Transformer layers.</param>
/// <param name="Width">Model width.</param>
/// <param name="Hidden">Feed-forward hidden width.</param>
/// <param name="Heads">Attention heads.</param>
/// <param name="HeadDim">Elements per head; heads times head size need not equal the width.</param>
public readonly record struct MagentaStackSpec(int Layers, int Width, int Hidden, int Heads, int HeadDim)
{
    /// <summary>Heads times head size: the width of the attention projections.</summary>
    public int AttentionWidth => Heads * HeadDim;
}
