using HartsyInference.Core.Tensors;

namespace HartsyInference.Vision.DepthAnything3;

/// <summary>Depth Anything 3's 2D rotary positions (upstream <c>RotaryPositionEmbedding2D</c>, base 100) as rotate-half tables for the engine's attention.
/// Upstream splits a head's channels into a vertical half and a horizontal half and rotates each half on its own (pairs <c>(i, i + headDim/4)</c> inside the half).
/// Reordering a head's channels as <c>[y₁ | x₁ | y₂ | x₂]</c> (quarters) makes the same rotation a plain rotate-half over the whole head, pairs <c>(i, i + headDim/2)</c>,
/// with one angle per pair; the loader applies that order to the Q and K projections and their norms (<see cref="ChannelOrder"/>), and attention scores, which sum over
/// channels, do not change. The tables are <c>[batch, tokens, headDim]</c> with the two halves equal; a prefix token (CLS or camera) has position (0, 0), the identity.</summary>
internal static class Da3RopeTables
{
    private const float Base = 100f;

    /// <summary>The index of the old channel at each new position: <c>[y₁ | x₁ | y₂ | x₂]</c> from <c>[y₁ | y₂ | x₁ | x₂]</c>.</summary>
    public static int[] ChannelOrder(int headDim)
    {
        int quarter = headDim / 4;
        int[] order = new int[headDim];
        for (int j = 0; j < headDim; j++)
        {
            int block = j / quarter, offset = j % quarter;
            order[j] = block switch { 0 => offset, 1 => 2 * quarter + offset, 2 => quarter + offset, _ => 3 * quarter + offset };
        }
        return order;
    }

    /// <summary>Tables for every view run on its own: <c>[views, 1 + gridH·gridW, headDim]</c>, patch (row, column) at (row + 1, column + 1).</summary>
    public static (Tensor Cos, Tensor Sin) PerView(int views, int gridH, int gridW, int headDim) =>
        Build(views, 1, gridH, gridW, headDim, global: false);

    /// <summary>Tables for all views run as one sequence: <c>[1, views·(1 + gridH·gridW), headDim]</c>, every patch at (1, 1) so the rotation carries no
    /// position between views.</summary>
    public static (Tensor Cos, Tensor Sin) AllViews(int views, int gridH, int gridW, int headDim) =>
        Build(1, views, gridH, gridW, headDim, global: true);

    // `rows` table rows of `viewsPerRow` views each.
    private static unsafe (Tensor Cos, Tensor Sin) Build(int rows, int viewsPerRow, int gridH, int gridW, int headDim, bool global)
    {
        int tokensPerView = 1 + gridH * gridW, quarter = headDim / 4, half = headDim / 2;
        float[] inverse = new float[quarter];
        for (int k = 0; k < quarter; k++) inverse[k] = 1f / MathF.Pow(Base, k / (float)quarter);

        Tensor cos = new(new TensorShape(rows, viewsPerRow * tokensPerView, headDim), DType.F32);
        Tensor sin = new(cos.Shape, DType.F32);
        float* cp = (float*)cos.DataPointer, sp = (float*)sin.DataPointer;
        for (int row = 0; row < rows; row++)
        {
            for (int view = 0; view < viewsPerRow; view++)
            {
                for (int t = 0; t < tokensPerView; t++)
                {
                    long at = ((long)row * viewsPerRow * tokensPerView + (long)view * tokensPerView + t) * headDim;
                    float y = 0f, x = 0f;
                    if (t > 0)
                    {
                        int patch = t - 1;
                        (y, x) = global ? (1f, 1f) : (patch / gridW + 1f, patch % gridW + 1f);
                    }
                    for (int c = 0; c < half; c++)
                    {
                        float angle = (c < quarter ? y : x) * inverse[c % quarter];
                        float cosine = MathF.Cos(angle), sine = MathF.Sin(angle);
                        cp[at + c] = cp[at + c + half] = cosine;
                        sp[at + c] = sp[at + c + half] = sine;
                    }
                }
            }
        }
        return (cos, sin);
    }
}
