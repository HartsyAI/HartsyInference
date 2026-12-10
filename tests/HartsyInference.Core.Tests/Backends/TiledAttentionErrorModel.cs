namespace HartsyInference.Core.Tests.Backends;

/// <summary>Exact (double) head-major attention on chosen query rows, with the expected rounding error of the query-tiled F32 core on each
/// output element, so a GPU result can be held to a bound derived for its shape rather than to a constant.</summary>
/// <remarks>The error model is the standard probabilistic one (each rounding an independent mean-zero relative error of mean square u²/3,
/// u the unit of the format; Higham, "Accuracy and Stability of Numerical Algorithms", §3.4). Per output element o = Σⱼ pⱼvⱼ it sums:
/// <list type="bullet">
/// <item>PV accumulation in F32, summed in key order: u₃₂² · Σₖ Sₖ², Sₖ the prefix sums of pⱼvⱼ. Sequential order is the worst a blocked
/// cuBLAS kernel does, so this overstates its accumulation error.</item>
/// <item>TF32 rounding of P and V (TF32 mode only): u₁₀² · ⅔ · Σⱼ (pⱼvⱼ)², two rounded factors per product.</item>
/// <item>Score errors through the softmax: Σⱼ pⱼ² (vⱼ − o)² σⱼ², σⱼ² the score's QKᵀ accumulation (and in TF32 mode its rounding of Q and
/// K) plus the bias add, as above for the length-d dot product.</item>
/// <item>The F32 softmax (4u₃₂² relative on each p) and the rounding of o itself, plus a BF16 output's rounding where the call is BF16.</item>
/// </list>
/// u₁₀ = 2⁻¹⁰ is TF32's 10-bit mantissa with truncation, the worst rounding cuBLAS can apply to an operand (round-to-nearest is a quarter
/// of that mean square). <see cref="Sample.AccumulationVariance"/> keeps only the GEMM accumulation terms: the part two cuBLAS kernels
/// that differ only in summation order can disagree on.</remarks>
internal static class TiledAttentionErrorModel
{
    public const double F32Unit = 1.0 / (1 << 24);
    public const double Tf32Unit = 1.0 / (1 << 10);
    public const double Bf16Unit = 1.0 / (1 << 8);

    /// <summary>Reference rows and per-element error variances, row-major over <see cref="Rows"/> × head dim.</summary>
    public sealed record Sample(long[] Rows, int HeadDim, double[] Reference, double[] F32Variance, double[] Tf32Variance,
        double[] AccumulationVariance)
    {
        /// <summary>‖actual − reference‖ / ‖reference‖ over the sampled rows of a full <c>[B, H, Sq, D]</c> output.</summary>
        public double RelativeError(float[] actual) => RelativeDifference(actual, null);

        /// <summary>‖a − b‖ / ‖reference‖ over the sampled rows.</summary>
        public double RelativeDifference(float[] a, float[]? b)
        {
            double err = 0, norm = 0;
            for (int s = 0; s < Rows.Length; s++)
            {
                for (int c = 0; c < HeadDim; c++)
                {
                    double r = Reference[s * HeadDim + c];
                    double x = a[Rows[s] * HeadDim + c], y = b is null ? r : b[Rows[s] * HeadDim + c];
                    err += (x - y) * (x - y);
                    norm += r * r;
                }
            }
            return Math.Sqrt(err / norm);
        }

        /// <summary>The model's expected relative error: √(Σ variance) / ‖reference‖.</summary>
        public double Expected(double[] variance)
        {
            double sum = 0, norm = 0;
            for (int i = 0; i < variance.Length; i++)
            {
                sum += variance[i];
                norm += Reference[i] * Reference[i];
            }
            return Math.Sqrt(sum / norm);
        }
    }

    /// <summary>Exact attention and the error model on the flat query rows <paramref name="rows"/> (index (b·H + h)·Sq + r).</summary>
    /// <param name="bias">A key-only bias of shape <c>[biasBatch, biasHeads, 1, Skv]</c> (1 broadcasts), or null.</param>
    /// <param name="outputUnit">The output format's unit when it is narrower than F32 (BF16), else 0.</param>
    public static Sample Run(float[] q, float[] k, float[] v, float[]? bias, int biasBatch, int biasHeads, int heads, int sq, int skv,
        int d, double scale, long[] rows, double outputUnit)
    {
        double[] reference = new double[rows.Length * d], f32 = new double[rows.Length * d];
        double[] tf32 = new double[rows.Length * d], accumulation = new double[rows.Length * d];
        const double u = F32Unit, ut = Tf32Unit;
        Parallel.For(0, rows.Length, s =>
        {
            long row = rows[s];
            long bh = row / sq;
            int b = (int)(bh / heads), h = (int)(bh % heads);
            long qOff = row * d, kvBase = bh * skv * d;
            long biasOff = bias is null ? -1 : ((long)(biasBatch == 1 ? 0 : b) * biasHeads + (biasHeads == 1 ? 0 : h)) * skv;
            double[] p = new double[skv], scoreF32 = new double[skv], scoreTf32 = new double[skv], scoreAcc = new double[skv];
            double max = double.NegativeInfinity;
            for (int j = 0; j < skv; j++)
            {
                double acc = 0, prefix2 = 0, product2 = 0;
                long kOff = kvBase + (long)j * d;
                for (int i = 0; i < d; i++)
                {
                    double x = (double)q[qOff + i] * k[kOff + i];
                    acc += x;
                    prefix2 += acc * acc;
                    product2 += x * x;
                }
                double score = scale * acc, biasValue = biasOff < 0 ? 0 : bias![biasOff + j];
                double accumulate = scale * scale * u * u * prefix2;
                scoreAcc[j] = accumulate;
                scoreF32[j] = accumulate + u * u * Math.Pow(Math.Abs(score) + Math.Abs(biasValue), 2);
                scoreTf32[j] = scoreF32[j] + scale * scale * ut * ut * (2.0 / 3.0) * product2;
                p[j] = score + biasValue;
                max = Math.Max(max, p[j]);
            }
            double denominator = 0;
            for (int j = 0; j < skv; j++) denominator += p[j] = Math.Exp(p[j] - max);
            for (int j = 0; j < skv; j++) p[j] /= denominator;

            for (int c = 0; c < d; c++)
            {
                double o = 0;
                for (int j = 0; j < skv; j++) o += p[j] * v[kvBase + (long)j * d + c];
                double prefix = 0, prefix2 = 0, product2 = 0, viaF32 = 0, viaTf32 = 0, viaAcc = 0, softmax = 0;
                for (int j = 0; j < skv; j++)
                {
                    double vj = v[kvBase + (long)j * d + c], y = p[j] * vj, w = p[j] * p[j] * (vj - o) * (vj - o);
                    prefix += y;
                    prefix2 += prefix * prefix;
                    product2 += y * y;
                    viaF32 += w * scoreF32[j];
                    viaTf32 += w * scoreTf32[j];
                    viaAcc += w * scoreAcc[j];
                    softmax += w;
                }
                double pv = u * u * prefix2, own = u * u * o * o, output = outputUnit * outputUnit * o * o / 3.0;
                int at = s * d + c;
                reference[at] = o;
                accumulation[at] = pv + viaAcc + own;
                f32[at] = pv + viaF32 + 4 * u * u * softmax + own + output;
                tf32[at] = f32[at] - viaF32 + viaTf32 + ut * ut * (2.0 / 3.0) * product2;
            }
        });
        return new Sample(rows, d, reference, f32, tf32, accumulation);
    }

    /// <summary>Every row when there are at most <paramref name="maxAll"/>; else per head its first and last rows, both sides of the first
    /// tile boundary, the middle row and seeded random rows, <paramref name="perHead"/> in all.</summary>
    public static long[] PickRows(int batchHeads, int sq, int tile, int maxAll = 6144, int perHead = 16)
    {
        if ((long)batchHeads * sq <= maxAll)
        {
            long[] all = new long[(long)batchHeads * sq];
            for (long i = 0; i < all.Length; i++) all[i] = i;
            return all;
        }
        Random rng = new(sq * 31 + tile);
        List<long> picked = [];
        for (int bh = 0; bh < batchHeads; bh++)
        {
            SortedSet<int> local = [0, sq - 1, sq / 2, Math.Min(tile, sq - 1), Math.Max(0, Math.Min(tile, sq) - 1)];
            while (local.Count < Math.Min(perHead, sq)) local.Add(rng.Next(sq));
            foreach (int r in local) picked.Add((long)bh * sq + r);
        }
        return [.. picked];
    }
}
