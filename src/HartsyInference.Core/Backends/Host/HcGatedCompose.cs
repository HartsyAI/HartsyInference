using HartsyInference.Core.Tensors;

namespace HartsyInference.Core.Backends.Host;

/// <summary>The gated residual of a stream of <c>n</c> groups of <c>d</c> values (Qwen4's <c>GatedResidual</c>) as a composition of
/// existing backend ops: the operand checks every backend shares and the unfused forms of <see cref="IBackend.HcGatedRead"/> and
/// <see cref="IBackend.HcGatedWrite"/>.</summary>
public static class HcGatedCompose
{
    // Rows per composed pass, so a long prefill does not hold rows * n * d floats of scratch at once.
    private const int Block = 64;

    /// <summary>Checks the operands of <see cref="IBackend.HcGatedRead"/>; returns the rows, groups, group width and rank.</summary>
    public static (int Rows, int Groups, int Dim, int Rank) ValidateRead(Tensor mixed, Tensor? inject, Tensor x, Tensor hcNorm, Tensor down,
        Tensor up, Tensor? injectWeight)
    {
        if (inject is null != injectWeight is null) throw new ArgumentException("inject and injectWeight must be given together.");
        if (mixed.DType != DType.F32 || x.DType != DType.F32 || hcNorm.DType != DType.F32 || down.DType != DType.F32 || up.DType != DType.F32
            || inject is not null && inject.DType != DType.F32 || injectWeight is not null && injectWeight.DType != DType.F32)
            throw new NotSupportedException("HcGatedRead supports F32 only.");
        if (x.Shape.Rank != 3) throw new ArgumentException("x must be [rows, groups, dim].", nameof(x));
        long rows = x.Shape[0], n = x.Shape[1], d = x.Shape[2], D = n * d;
        if (rows < 1 || n < 1 || d < 1) throw new ArgumentException("x must be non-empty.", nameof(x));
        if (down.Shape.Rank != 2 || down.Shape[1] != D) throw new ArgumentException($"down must be [rank, {D}].", nameof(down));
        long r = down.Shape[0];
        if (up.Shape.Rank != 2 || up.Shape[0] != D || up.Shape[1] != r) throw new ArgumentException($"up must be [{D}, {r}].", nameof(up));
        if (hcNorm.ElementCount != D) throw new ArgumentException($"hcNorm must hold {D} values.", nameof(hcNorm));
        if (mixed.ElementCount != rows * d) throw new ArgumentException($"mixed must hold {rows}x{d} values.", nameof(mixed));
        if (inject is not null && inject.ElementCount != rows * n) throw new ArgumentException($"inject must hold {rows}x{n} values.", nameof(inject));
        if (injectWeight is not null && (injectWeight.Shape.Rank != 2 || injectWeight.Shape[0] != n || injectWeight.Shape[1] != D))
            throw new ArgumentException($"injectWeight must be [{n}, {D}].", nameof(injectWeight));
        return (checked((int)rows), checked((int)n), checked((int)d), checked((int)r));
    }

    /// <summary>Checks the operands of <see cref="IBackend.HcGatedWrite"/>; returns the rows, groups and group width.</summary>
    public static (int Rows, int Groups, int Dim) ValidateWrite(Tensor output, Tensor residual, Tensor sub, Tensor inject)
    {
        if (output.DType != DType.F32 || residual.DType != DType.F32 || sub.DType != DType.F32 || inject.DType != DType.F32)
            throw new NotSupportedException("HcGatedWrite supports F32 only.");
        if (residual.Shape.Rank != 3) throw new ArgumentException("residual must be [rows, groups, dim].", nameof(residual));
        long rows = residual.Shape[0], n = residual.Shape[1], d = residual.Shape[2];
        if (output.ElementCount != rows * n * d) throw new ArgumentException($"output must hold {rows}x{n}x{d} values.", nameof(output));
        if (sub.ElementCount != rows * d) throw new ArgumentException($"sub must hold {rows}x{d} values.", nameof(sub));
        if (inject.ElementCount != rows * n) throw new ArgumentException($"inject must hold {rows}x{n} values.", nameof(inject));
        return (checked((int)rows), checked((int)n), checked((int)d));
    }

    /// <summary>The read as separate ops: the group norm on the host, then Linear, Scale, Silu, Linear, Sigmoid, Mul and HcPreMix (and
    /// Linear, Scale, Sigmoid, Scale for the write weights) on <paramref name="b"/>. Reads <paramref name="x"/> and
    /// <paramref name="hcNorm"/> on the host.</summary>
    public static void Read(IBackend b, Tensor mixed, Tensor? inject, Tensor x, Tensor hcNorm, Tensor down, Tensor up, Tensor? injectWeight,
        float eps)
    {
        (int rows, int n, int d, int r) = ValidateRead(mixed, inject, x, hcNorm, down, up, injectWeight);
        int D = n * d;
        ReadOnlySpan<float> xs = x.AsReadOnlySpan<float>(), norm = hcNorm.AsReadOnlySpan<float>();
        Span<float> mixedOut = mixed.AsSpan<float>();
        Span<float> injectOut = inject is null ? Span<float>.Empty : inject.AsSpan<float>();
        for (int first = 0; first < rows; first += Block)
        {
            int count = Math.Min(Block, rows - first);
            using Tensor xnT = new(new TensorShape(count, D), DType.F32);
            Span<float> xn = xnT.AsSpan<float>();
            for (int t = 0; t < count; t++)
            {
                for (int g = 0; g < n; g++)
                {
                    int src = (first + t) * D + g * d, at = t * D + g * d;
                    double ss = 0;
                    for (int c = 0; c < d; c++) ss += (double)xs[src + c] * xs[src + c];
                    float inv = (float)(1.0 / Math.Sqrt(ss / d + eps));
                    for (int c = 0; c < d; c++) xn[at + c] = xs[src + c] * inv * (1f + norm[g * d + c]);
                }
            }
            using Tensor lowT = new(new TensorShape(count, r), DType.F32);
            b.Linear(lowT, xnT, down, null);
            b.Scale(lowT, lowT, 1f / n);
            b.Silu(lowT, lowT);
            using Tensor gateT = new(new TensorShape(count, D), DType.F32);
            b.Linear(gateT, lowT, up, null);
            b.Sigmoid(gateT, gateT);
            b.Mul(gateT, gateT, xnT);
            using Tensor gatedT = gateT.IntoShape(new TensorShape(count, n, d));
            using Tensor preT = new(new TensorShape(count, n), DType.F32);
            preT.AsSpan<float>().Fill(1f / n);
            using Tensor mixedT = new(new TensorShape(count, d), DType.F32);
            b.HcPreMix(mixedT, gatedT, preT);
            mixedT.AsReadOnlySpan<float>().CopyTo(mixedOut.Slice(first * d, count * d));
            if (injectWeight is null) continue;
            using Tensor rawT = new(new TensorShape(count, n), DType.F32);
            b.Linear(rawT, xnT, injectWeight, null);
            b.Scale(rawT, rawT, 1f / n);
            b.Sigmoid(rawT, rawT);
            b.Scale(rawT, rawT, 2f);
            rawT.AsReadOnlySpan<float>().CopyTo(injectOut.Slice(first * n, count * n));
        }
    }

    /// <summary>The write as <see cref="IBackend.HcPostMix"/> with an identity comb.</summary>
    public static void Write(IBackend b, Tensor output, Tensor residual, Tensor sub, Tensor inject)
    {
        (int rows, int n, int d) = ValidateWrite(output, residual, sub, inject);
        using Tensor comb = new(new TensorShape(rows, n, n), DType.F32);
        Span<float> identity = comb.AsSpan<float>();
        identity.Clear();
        for (int t = 0; t < rows; t++)
            for (int g = 0; g < n; g++) identity[(t * n + g) * n + g] = 1f;
        b.HcPostMix(output, sub, residual, inject, comb);
    }
}
