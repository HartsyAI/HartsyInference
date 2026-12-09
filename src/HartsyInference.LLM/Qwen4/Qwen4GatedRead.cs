using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer;

namespace HartsyInference.LLM.Qwen4;

/// <summary>The Qwen4 gated-residual read with its three matrix products on a backend, the formulas of
/// <see cref="HartsyInference.LLM.Transformer.Mhc.GatedResidualHost.ReadRows"/>. One upload and at most two readbacks per block of rows.</summary>
internal static class Qwen4GatedRead
{
    private const int Block = 64;

    /// <summary>Reads <paramref name="rows"/> stream rows; <paramref name="down"/> is <c>[r, n * d]</c>, <paramref name="up"/> <c>[n * d, r]</c>
    /// and <paramref name="injectWeight"/> <c>[n, n * d]</c> (null for the final mixer, then <paramref name="inject"/> is empty).</summary>
    internal static void Read(IBackend backend, ReadOnlySpan<float> x, int rows, int n, int d, int r, float eps, ReadOnlySpan<float> hcNorm,
        Tensor down, Tensor up, Tensor? injectWeight, Span<float> mixed, Span<float> inject)
    {
        int D = n * d;
        if (x.Length != rows * D) throw new ArgumentException($"x must have {rows * D} values.", nameof(x));
        if (hcNorm.Length != D) throw new ArgumentException($"hcNorm must have {D} values.", nameof(hcNorm));
        if (mixed.Length != rows * d) throw new ArgumentException($"mixed must have {rows * d} values.", nameof(mixed));
        if (injectWeight is null != inject.IsEmpty) throw new ArgumentException("inject and injectWeight must be given together.");
        if (injectWeight is not null && inject.Length != rows * n) throw new ArgumentException($"inject must have {rows * n} values.", nameof(inject));
        float[] xn = new float[Math.Min(Block, rows) * D];
        float[] mean = new float[Math.Min(Block, rows) * n];
        Array.Fill(mean, 1f / n);
        for (int first = 0; first < rows; first += Block)
        {
            int count = Math.Min(Block, rows - first);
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
            using Tensor xnT = HostMath.Tensor(xn.AsSpan(0, count * D), count, D);
            using Tensor lowT = new(new TensorShape(count, r), DType.F32);
            backend.Linear(lowT, xnT, down, null);
            backend.Scale(lowT, lowT, 1f / n);
            backend.Silu(lowT, lowT);
            using Tensor gateT = new(new TensorShape(count, D), DType.F32);
            backend.Linear(gateT, lowT, up, null);
            backend.Sigmoid(gateT, gateT);
            backend.Mul(gateT, gateT, xnT);
            using Tensor gatedT = gateT.IntoShape(new TensorShape(count, n, d));
            using Tensor preT = HostMath.Tensor(mean.AsSpan(0, count * n), count, n);
            using Tensor mixedT = new(new TensorShape(count, d), DType.F32);
            backend.HcPreMix(mixedT, gatedT, preT);
            mixedT.AsReadOnlySpan<float>().CopyTo(mixed.Slice(first * d, count * d));
            if (injectWeight is null) continue;
            using Tensor rawT = new(new TensorShape(count, n), DType.F32);
            backend.Linear(rawT, xnT, injectWeight, null);
            backend.Scale(rawT, rawT, 1f / n);
            backend.Sigmoid(rawT, rawT);
            backend.Scale(rawT, rawT, 2f);
            rawT.AsReadOnlySpan<float>().CopyTo(inject.Slice(first * n, count * n));
        }
    }
}
