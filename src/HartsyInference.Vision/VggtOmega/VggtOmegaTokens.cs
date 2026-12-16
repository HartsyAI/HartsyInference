using HartsyInference.Core.Tensors;

namespace HartsyInference.Vision.VggtOmega;

/// <summary>What the aggregator hands the heads: the tapped blocks' tokens of every view, <c>[views, tokens, 2 * dim]</c> (the frame block's tokens and the inter-frame block's side by side),
/// in the order of <see cref="VggtOmegaConfig.Taps"/>. The caller owns the tensors.
/// <para>Non-commercial: VGGT-Omega is released under a research-only licence (see docs/Research/GROG3D_ARCHITECTURE.md); this code is for research use, not for a hosted service.</para></summary>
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

    /// <summary>The last tap's camera token of every view, <c>[views * 2 * dim]</c> view-major: what Grog3D's flows embed as each view's camera
    /// (upstream <c>camera_and_register_tokens[0, :, 0]</c>).</summary>
    public float[] CameraTokens()
    {
        Tensor last = Taps[^1];
        int width = (int)last.Shape[2], tokens = (int)last.Shape[1];
        ReadOnlySpan<float> data = last.AsReadOnlySpan<float>();
        float[] result = new float[Views * width];
        for (int v = 0; v < Views; v++)
        {
            data.Slice(v * tokens * width, width).CopyTo(result.AsSpan(v * width, width));
        }

        return result;
    }

    /// <inheritdoc />
    public void Dispose()
    {
        foreach (Tensor tap in Taps)
        {
            tap.Dispose();
        }
    }
}
