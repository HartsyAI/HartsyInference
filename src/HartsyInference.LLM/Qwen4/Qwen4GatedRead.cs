using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;

namespace HartsyInference.LLM.Qwen4;

/// <summary>The Qwen4 gated-residual read and write on a backend: <see cref="IBackend.HcGatedRead"/> and <see cref="IBackend.HcGatedWrite"/>,
/// the formulas of <see cref="HartsyInference.LLM.Transformer.Mhc.GatedResidualHost"/>. The stream, the sublayer input and the write weights
/// are tensors, so nothing is read back to the host between the pieces of a pass.</summary>
internal static class Qwen4GatedRead
{
    /// <summary>Reads the <paramref name="rows"/> rows of <paramref name="stream"/> (<c>[rows, n, d]</c>, not consumed) and returns the sublayer
    /// input <c>[rows, d]</c> and, with <paramref name="injectWeight"/> (<c>[n, n * d]</c>), the write weights <c>[rows, n]</c>; the final mixer
    /// has no inject weight and returns null there. <paramref name="normScale"/> is the folded <c>(1 + w)</c> of length <c>n * d</c>,
    /// <paramref name="down"/> <c>[r, n * d]</c> and <paramref name="up"/> <c>[n * d, r]</c>.</summary>
    internal static (Tensor Mixed, Tensor? Inject) Read(IBackend backend, Tensor stream, int rows, int n, int d, float eps, Tensor normScale,
        Tensor down, Tensor up, Tensor? injectWeight)
    {
        if (stream.Shape.ElementCount != (long)rows * n * d) throw new ArgumentException($"The stream must have {rows * n * d} values.", nameof(stream));
        Tensor mixed = new(new TensorShape(rows, d), DType.F32);
        Tensor? inject = injectWeight is null ? null : new Tensor(new TensorShape(rows, n), DType.F32);
        try
        {
            backend.HcGatedRead(mixed, inject, stream, normScale, down, up, injectWeight, eps);
            return (mixed, inject);
        }
        catch
        {
            mixed.Dispose();
            inject?.Dispose();
            throw;
        }
    }

    /// <summary>The write side, <c>out[t, g] = residual[t, g] + inject[t, g] * sub[t]</c>. Consumes <paramref name="residual"/>,
    /// <paramref name="inject"/> and <paramref name="sub"/>; returns a new <c>[rows, n, d]</c> stream.</summary>
    internal static Tensor Write(IBackend backend, Tensor residual, Tensor inject, Tensor sub, int rows, int n, int d)
    {
        using Tensor resT = residual;
        using Tensor injectT = inject;
        using Tensor subT = sub;
        Tensor outT = new(new TensorShape(rows, n, d), DType.F32);
        try
        {
            backend.HcGatedWrite(outT, resT, subT, injectT);
            return outT;
        }
        catch
        {
            outT.Dispose();
            throw;
        }
    }
}
