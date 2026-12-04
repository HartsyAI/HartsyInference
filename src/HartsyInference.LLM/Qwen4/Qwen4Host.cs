namespace HartsyInference.LLM.Qwen4;

/// <summary>Host F32 primitives shared by the Qwen4 CPU reference and the engine model (the parts with no IBackend op).</summary>
internal static class Qwen4Host
{
    /// <summary>y = W x for W row-major <c>[rows, cols]</c>.</summary>
    internal static void MatVecRows(ReadOnlySpan<float> w, int rows, int cols, ReadOnlySpan<float> x, Span<float> y)
    {
        for (int r = 0; r < rows; r++) y[r] = Dot(w.Slice(r * cols, cols), x);
    }

    internal static void MatVecRows(float[] w, int rows, int cols, ReadOnlySpan<float> x, Span<float> y) =>
        MatVecRows(w.AsSpan(), rows, cols, x, y);

    internal static float Dot(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        float s = 0;
        for (int i = 0; i < a.Length; i++) s += a[i] * b[i];
        return s;
    }

    internal static void L2Normalize(ReadOnlySpan<float> x, Span<float> y, float eps)
    {
        float ss = 0;
        for (int i = 0; i < x.Length; i++) ss += x[i] * x[i];
        float inv = 1f / MathF.Sqrt(ss + eps);
        for (int i = 0; i < x.Length; i++) y[i] = x[i] * inv;
    }

    /// <summary>Per-head RMSNorm with the (1 + w) convention, in place over <paramref name="rows"/> rows of width <paramref name="hd"/>.</summary>
    internal static void RmsNormHeads(float[] x, int rows, int hd, float[] weight, float eps)
    {
        for (int r = 0; r < rows; r++)
        {
            double ss = 0;
            for (int c = 0; c < hd; c++) ss += (double)x[r * hd + c] * x[r * hd + c];
            float inv = (float)(1.0 / Math.Sqrt(ss / hd + eps));
            for (int c = 0; c < hd; c++) x[r * hd + c] = x[r * hd + c] * inv * (1f + weight[c]);
        }
    }

    /// <summary>Rotates the pair (<c>j</c>, <c>j + half</c>) of the first <c>2 * half</c> dims of one head, rotate-half layout.</summary>
    internal static void RotatePair(float[] x, int headOffset, int j, int half, float cs, float sn)
    {
        float x1 = x[headOffset + j];
        float x2 = x[headOffset + j + half];
        x[headOffset + j] = x1 * cs - x2 * sn;
        x[headOffset + j + half] = x2 * cs + x1 * sn;
    }
}
