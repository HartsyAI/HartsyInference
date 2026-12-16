using HartsyInference.Core.Tensors;

namespace HartsyInference.Core.Backends.Host;

/// <summary>The gated residual of a stream of <c>n</c> groups of <c>d</c> values (Qwen4's <c>GatedResidual</c>) as a composition of
/// existing backend ops: the operand checks every backend shares and the unfused forms of <see cref="IBackend.HcGatedRead"/> and
/// <see cref="IBackend.HcGatedWrite"/>.</summary>
public static class HcGatedCompose
{
    /// <summary>Checks the operands of <see cref="IBackend.HcGatedRead"/>; returns the rows, groups, group width and rank.</summary>
    public static (int Rows, int Groups, int Dim, int Rank) ValidateRead(Tensor mixed, Tensor? inject, Tensor x, Tensor normScale, Tensor down,
        Tensor up, Tensor? injectWeight)
    {
        if (inject is null != injectWeight is null) throw new ArgumentException("inject and injectWeight must be given together.");
        if (mixed.DType != DType.F32 || x.DType != DType.F32 || normScale.DType != DType.F32 || down.DType != DType.F32 || up.DType != DType.F32
            || inject is not null && inject.DType != DType.F32 || injectWeight is not null && injectWeight.DType != DType.F32)
            throw new NotSupportedException("HcGatedRead supports F32 only.");
        if (x.Shape.Rank != 3) throw new ArgumentException("x must be [rows, groups, dim].", nameof(x));
        long rows = x.Shape[0], n = x.Shape[1], d = x.Shape[2], D = n * d;
        if (rows < 1 || n < 1 || d < 1) throw new ArgumentException("x must be non-empty.", nameof(x));
        if (down.Shape.Rank != 2 || down.Shape[1] != D) throw new ArgumentException($"down must be [rank, {D}].", nameof(down));
        long r = down.Shape[0];
        if (up.Shape.Rank != 2 || up.Shape[0] != D || up.Shape[1] != r) throw new ArgumentException($"up must be [{D}, {r}].", nameof(up));
        if (normScale.ElementCount != D) throw new ArgumentException($"normScale must hold {D} values.", nameof(normScale));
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

    /// <summary>The read as separate ops on <paramref name="b"/>, nothing on the host: RmsNorm per group (a ones weight), the
    /// <paramref name="normScale"/> broadcast, then Linear, Scale, Silu, Linear, Sigmoid, Mul and HcPreMix (and Linear, Scale, Sigmoid, Scale
    /// for the write weights). The ones weight and the mean weights are small per-call tensors.</summary>
    public static void Read(IBackend b, Tensor mixed, Tensor? inject, Tensor x, Tensor normScale, Tensor down, Tensor up, Tensor? injectWeight,
        float eps)
    {
        (int rows, int n, int d, int r) = ValidateRead(mixed, inject, x, normScale, down, up, injectWeight);
        int D = n * d;
        using Tensor ones = new(new TensorShape(d), DType.F32);
        ones.AsSpan<float>().Fill(1f);
        using Tensor mean = new(new TensorShape(rows, n), DType.F32);
        mean.AsSpan<float>().Fill(1f / n);
        // The temporaries are handed between shapes (IntoShape), never the caller's x.
        Tensor groups = new(new TensorShape(rows, n, d), DType.F32);
        b.RmsNorm(groups, x, ones, eps);
        using Tensor wide = groups.IntoShape(new TensorShape(1, rows, D));
        Tensor scaled = new(new TensorShape(1, rows, D), DType.F32);
        b.AffineBroadcastLastDim(scaled, wide, normScale, null);
        using Tensor xn = scaled.IntoShape(new TensorShape(rows, D));
        using Tensor low = new(new TensorShape(rows, r), DType.F32);
        b.Linear(low, xn, down, null);
        b.Scale(low, low, 1f / n);
        b.Silu(low, low);
        Tensor gate = new(new TensorShape(rows, D), DType.F32);
        b.Linear(gate, low, up, null);
        b.Sigmoid(gate, gate);
        b.Mul(gate, gate, xn);
        using Tensor gated = gate.IntoShape(new TensorShape(rows, n, d));
        b.HcPreMix(mixed, gated, mean);
        if (injectWeight is null) return;
        b.Linear(inject!, xn, injectWeight, null);
        b.Scale(inject!, inject!, 1f / n);
        b.Sigmoid(inject!, inject!);
        b.Scale(inject!, inject!, 2f);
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
