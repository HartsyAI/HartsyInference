namespace HartsyInference.LLM.Transformer.Mhc;

/// <summary>
/// The Qwen4 gated residual on host F32 (<c>Qwen4MoeTextGatedResidual</c>, transformers c7dbc44). A residual stream of
/// <c>n</c> groups of <c>d</c> values is read by one sublayer: the stream is group-normalized with <c>(1 + w)</c>, a low-rank
/// per-element gate is formed, and the sublayer sees the mean over groups of gate times the normalized stream. Writing back
/// adds the sublayer output to every group with a per-group weight <c>2 * sigmoid(inject(xn) / n)</c>.
/// The shared op for every Qwen4 sublayer and the final mixer; a device port replaces the host loops, not the formulas.
/// </summary>
public static class GatedResidualHost
{
    /// <summary>Reads one stream row: returns the sublayer input <c>mixed [d]</c>, and, when <paramref name="inject"/> is given,
    /// the write weights <c>[n]</c>.</summary>
    /// <param name="x">The stream row, <c>n * d</c> values.</param>
    /// <param name="hcNorm">RMSNorm weight, <c>n * d</c> values (applied as <c>1 + w</c>).</param>
    /// <param name="down">Low-rank down projection, <c>[r, n * d]</c>.</param>
    /// <param name="up">Low-rank up projection, <c>[n * d, r]</c>.</param>
    /// <param name="injectWeight">Block-inject projection, <c>[n, n * d]</c>; empty for the final mixer (then pass an empty <paramref name="inject"/> too).</param>
    /// <param name="scratch">Caller-owned scratch of <c>2 * n * d + r</c> values, so a per-token call allocates nothing.</param>
    public static void Read(ReadOnlySpan<float> x, int n, int d, int r, float eps, ReadOnlySpan<float> hcNorm,
        ReadOnlySpan<float> down, ReadOnlySpan<float> up, ReadOnlySpan<float> injectWeight, Span<float> mixed, Span<float> inject,
        Span<float> scratch)
    {
        int D = n * d;
        Check(x.Length == D, nameof(x), D);
        Check(hcNorm.Length == D, nameof(hcNorm), D);
        Check(down.Length == r * D, nameof(down), r * D);
        Check(up.Length == D * r, nameof(up), D * r);
        Check(mixed.Length == d, nameof(mixed), d);
        if (!inject.IsEmpty)
        {
            Check(inject.Length == n, nameof(inject), n);
            Check(injectWeight.Length == n * D, nameof(injectWeight), n * D);
        }
        Check(scratch.Length == 2 * D + r, nameof(scratch), 2 * D + r);
        Span<float> xn = scratch.Slice(0, D), gate = scratch.Slice(D, D), lowRank = scratch.Slice(2 * D, r);
        for (int g = 0; g < n; g++)
        {
            double ss = 0;
            for (int c = 0; c < d; c++) ss += (double)x[g * d + c] * x[g * d + c];
            float inv = (float)(1.0 / Math.Sqrt(ss / d + eps));
            for (int c = 0; c < d; c++) xn[g * d + c] = x[g * d + c] * inv * (1f + hcNorm[g * d + c]);
        }
        // The two low-rank products are the cost of a read (2 * r * D multiply-adds); each element is one HostMath.Dot.
        for (int j = 0; j < r; j++)
        {
            float z = HostMath.Dot(xn, down.Slice(j * D, D)) / n;
            lowRank[j] = z / (1f + MathF.Exp(-z));
        }
        for (int j = 0; j < D; j++)
            gate[j] = 1f / (1f + MathF.Exp(-HostMath.Dot(lowRank, up.Slice(j * r, r))));
        for (int c = 0; c < d; c++)
        {
            float s = 0;
            for (int g = 0; g < n; g++) s += gate[g * d + c] * xn[g * d + c];
            mixed[c] = s / n;
        }
        if (inject.Length > 0)
        {
            for (int g = 0; g < n; g++)
                inject[g] = 2f / (1f + MathF.Exp(-(HostMath.Dot(xn, injectWeight.Slice(g * D, D)) / n)));
        }
    }

    /// <summary><see cref="Read"/> for <paramref name="rows"/> stream rows at once, with the low-rank products spread across cores
    /// (<see cref="HostMath.LinearInto"/>). Every element is the same <see cref="HostMath.Dot"/> as in <see cref="Read"/>, so a row's
    /// result is the same bit for bit whichever of the two computes it.</summary>
    /// <param name="x">The stream rows, <c>rows * n * d</c> values.</param>
    /// <param name="mixed">Receives the sublayer inputs, <c>rows * d</c> values.</param>
    /// <param name="inject">Receives the write weights, <c>rows * n</c> values; empty for the final mixer (then <paramref name="injectWeight"/> is empty too).</param>
    public static void ReadRows(ReadOnlySpan<float> x, int rows, int n, int d, int r, float eps, ReadOnlySpan<float> hcNorm,
        ReadOnlySpan<float> down, ReadOnlySpan<float> up, ReadOnlySpan<float> injectWeight, Span<float> mixed, Span<float> inject)
    {
        int D = n * d;
        Check(x.Length == rows * D, nameof(x), rows * D);
        Check(hcNorm.Length == D, nameof(hcNorm), D);
        Check(down.Length == r * D, nameof(down), r * D);
        Check(up.Length == D * r, nameof(up), D * r);
        Check(mixed.Length == rows * d, nameof(mixed), rows * d);
        if (!inject.IsEmpty)
        {
            Check(inject.Length == rows * n, nameof(inject), rows * n);
            Check(injectWeight.Length == n * D, nameof(injectWeight), n * D);
        }
        // Blocks of rows share one set of buffers, so a long pass does not allocate rows * D floats per read.
        const int Block = 64;
        float[] xn = [], lowRank = [], gate = [], raw = [];
        for (int first = 0; first < rows; first += Block)
        {
            int count = Math.Min(Block, rows - first);
            if (xn.Length != count * D)
            {
                xn = new float[count * D];
                lowRank = new float[count * r];
                gate = new float[count * D];
                raw = inject.IsEmpty ? [] : new float[count * n];
            }
            for (int t = 0; t < count; t++)
            {
                for (int g = 0; g < n; g++)
                {
                    int src = (first + t) * D + g * d, at = t * D + g * d;
                    double ss = 0;
                    for (int c = 0; c < d; c++) ss += (double)x[src + c] * x[src + c];
                    float inv = (float)(1.0 / Math.Sqrt(ss / d + eps));
                    for (int c = 0; c < d; c++) xn[at + c] = x[src + c] * inv * (1f + hcNorm[g * d + c]);
                }
            }
            HostMath.LinearInto(xn, down, count, D, r, lowRank, r, 0);
            for (int i = 0; i < lowRank.Length; i++)
            {
                float z = lowRank[i] / n;
                lowRank[i] = z / (1f + MathF.Exp(-z));
            }
            HostMath.LinearInto(lowRank, up, count, r, D, gate, D, 0);
            for (int t = 0; t < count; t++)
            {
                for (int c = 0; c < d; c++)
                {
                    float sum = 0;
                    for (int g = 0; g < n; g++)
                    {
                        int at = t * D + g * d + c;
                        sum += 1f / (1f + MathF.Exp(-gate[at])) * xn[at];
                    }
                    mixed[(first + t) * d + c] = sum / n;
                }
            }
            if (!inject.IsEmpty)
            {
                HostMath.LinearInto(xn, injectWeight, count, D, n, raw, n, 0);
                for (int i = 0; i < raw.Length; i++) inject[first * n + i] = 2f / (1f + MathF.Exp(-(raw[i] / n)));
            }
        }
    }

    /// <summary>Scratch length <see cref="Read"/> needs for a stream of <paramref name="n"/> groups of <paramref name="d"/> values.</summary>
    public static int ScratchLength(int n, int d, int r) => 2 * n * d + r;

    /// <summary>The write side: <c>y[g, c] = x[g, c] + inject[g] * sub[c]</c> for every group g.</summary>
    public static void Write(ReadOnlySpan<float> x, ReadOnlySpan<float> inject, ReadOnlySpan<float> sub, int n, int d, Span<float> y)
    {
        Check(x.Length == n * d, nameof(x), n * d);
        Check(inject.Length == n, nameof(inject), n);
        Check(sub.Length == d, nameof(sub), d);
        Check(y.Length == n * d, nameof(y), n * d);
        for (int g = 0; g < n; g++)
            for (int c = 0; c < d; c++)
                y[g * d + c] = x[g * d + c] + inject[g] * sub[c];
    }

    private static void Check(bool ok, string name, int expected)
    {
        if (!ok) throw new ArgumentException($"{name} must have {expected} values.", name);
    }
}
