using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;

namespace HartsyInference.LLM.Qwen4;

/// <summary>The Qwen4 gated-residual read and write of host stream rows on a backend: <see cref="IBackend.HcGatedRead"/> and
/// <see cref="IBackend.HcGatedWrite"/>, the formulas of <see cref="HartsyInference.LLM.Transformer.Mhc.GatedResidualHost"/>.</summary>
internal static class Qwen4GatedRead
{
    /// <summary>Reads <paramref name="rows"/> stream rows; <paramref name="hcNorm"/> is <c>[n * d]</c>, <paramref name="down"/> <c>[r, n * d]</c>,
    /// <paramref name="up"/> <c>[n * d, r]</c> and <paramref name="injectWeight"/> <c>[n, n * d]</c> (null for the final mixer, then
    /// <paramref name="inject"/> is empty).</summary>
    internal static void Read(IBackend backend, ReadOnlySpan<float> x, int rows, int n, int d, float eps, Tensor hcNorm, Tensor down, Tensor up,
        Tensor? injectWeight, Span<float> mixed, Span<float> inject)
    {
        if (x.Length != rows * n * d) throw new ArgumentException($"x must have {rows * n * d} values.", nameof(x));
        if (mixed.Length != rows * d) throw new ArgumentException($"mixed must have {rows * d} values.", nameof(mixed));
        if (injectWeight is null != inject.IsEmpty) throw new ArgumentException("inject and injectWeight must be given together.");
        if (injectWeight is not null && inject.Length != rows * n) throw new ArgumentException($"inject must have {rows * n} values.", nameof(inject));
        using Tensor xT = new(new TensorShape(rows, n, d), DType.F32);
        x.CopyTo(xT.AsSpan<float>());
        using Tensor mixedT = new(new TensorShape(rows, d), DType.F32);
        using Tensor? injectT = injectWeight is null ? null : new Tensor(new TensorShape(rows, n), DType.F32);
        backend.HcGatedRead(mixedT, injectT, xT, hcNorm, down, up, injectWeight, eps);
        mixedT.AsReadOnlySpan<float>().CopyTo(mixed);
        injectT?.AsReadOnlySpan<float>().CopyTo(inject);
    }

    /// <summary>The write side, <c>out[t, g] = residual[t, g] + inject[t, g] * sub[t]</c>, for host rows; returns the new stream.</summary>
    internal static float[] Write(IBackend backend, ReadOnlySpan<float> residual, ReadOnlySpan<float> inject, ReadOnlySpan<float> sub, int rows,
        int n, int d)
    {
        using Tensor resT = new(new TensorShape(rows, n, d), DType.F32);
        residual.CopyTo(resT.AsSpan<float>());
        using Tensor subT = new(new TensorShape(rows, d), DType.F32);
        sub.CopyTo(subT.AsSpan<float>());
        using Tensor injectT = new(new TensorShape(rows, n), DType.F32);
        inject.CopyTo(injectT.AsSpan<float>());
        using Tensor outT = new(new TensorShape(rows, n, d), DType.F32);
        backend.HcGatedWrite(outT, resT, subT, injectT);
        return outT.AsReadOnlySpan<float>().ToArray();
    }
}
