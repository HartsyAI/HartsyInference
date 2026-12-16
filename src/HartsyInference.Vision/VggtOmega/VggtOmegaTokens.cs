using HartsyInference.Core.Tensors;

namespace HartsyInference.Vision.VggtOmega;

/// <summary>What the aggregator hands the heads: the tapped blocks' tokens of every view, <c>[views, tokens, 2 * dim]</c> (the frame block's tokens and the inter-frame block's side by side),
/// in the order of <see cref="VggtOmegaConfig.Taps"/>. The caller owns the tensors.</summary>
public sealed class VggtOmegaTokens : IDisposable
{
    internal VggtOmegaTokens(Tensor[] taps, int views, int gridHeight, int gridWidth, int patchStart)
    {
        Taps = taps;
        Views = views;
        GridHeight = gridHeight;
        GridWidth = gridWidth;
        PatchStart = patchStart;
    }

    /// <summary>One tensor per tapped block, <c>[views, patchStart + patches, 2 * dim]</c>.</summary>
    public Tensor[] Taps { get; }

    /// <summary>Views in the scene.</summary>
    public int Views { get; }

    /// <summary>Patch rows of a view.</summary>
    public int GridHeight { get; }

    /// <summary>Patch columns of a view.</summary>
    public int GridWidth { get; }

    /// <summary>Camera and register tokens before the patches of a view; the camera token is the first.</summary>
    public int PatchStart { get; }

    /// <inheritdoc />
    public void Dispose()
    {
        foreach (Tensor tap in Taps)
        {
            tap.Dispose();
        }
    }
}
