using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;

namespace HartsyInference.LLM.Qwen4;

/// <summary>The Qwen4 gated-residual read on a backend, the formulas of
/// <see cref="HartsyInference.LLM.Transformer.Mhc.GatedResidualHost.ReadRows"/>: the stream, the sublayer input and the write weights are
/// tensors, so nothing is read back to the host between the pieces of a pass.</summary>
internal static class Qwen4GatedRead
{
    /// <summary>Reads the <paramref name="rows"/> rows of <paramref name="stream"/> (<c>[rows, n, d]</c>) and returns the sublayer input
    /// <c>[rows, d]</c> and, with <paramref name="injectWeight"/> (<c>[n, n * d]</c>), the write weights <c>[rows, n]</c>; the final mixer has
    /// no inject weight and returns null there. <paramref name="down"/> is <c>[r, n * d]</c> and <paramref name="up"/> <c>[n * d, r]</c>.
    /// The stream is handed through a flat view and given back: <paramref name="stream"/> is replaced by the same storage under its
    /// original shape, so the caller keeps using it. Temporaries are three <c>[rows, n * d]</c> F32 tensors at most (the normalized stream,
    /// the gate and the stream itself). <paramref name="onesRow"/> is a <c>[d]</c> ones weight and <paramref name="foldedNorm"/> the
    /// <c>(1 + w)</c> vector of length <c>n * d</c>. <paramref name="mean"/> is <c>[rows, n]</c> of <c>1 / n</c>.</summary>
    internal static (Tensor Mixed, Tensor? Inject) Read(IBackend backend, ref Tensor stream, int rows, int n, int d, int r, float eps,
        Tensor onesRow, Tensor foldedNorm, Tensor down, Tensor up, Tensor? injectWeight, Tensor mean)
    {
        int D = n * d;
        if (stream.Shape.ElementCount != (long)rows * D) throw new ArgumentException($"The stream must have {rows * D} values.", nameof(stream));
        if (foldedNorm.Shape.ElementCount != D) throw new ArgumentException($"foldedNorm must have {D} values.", nameof(foldedNorm));

        // RMS norm per group (rows of width d, ones weight), then the folded (1 + w) over the whole n * d row.
        using Tensor xnT = NormalizedStream(backend, ref stream, rows, n, d, D, eps, onesRow, foldedNorm);
        using Tensor lowT = new(new TensorShape(rows, r), DType.F32);
        backend.Linear(lowT, xnT, down, null);
        backend.Scale(lowT, lowT, 1f / n);
        backend.Silu(lowT, lowT);
        using Tensor gateT = new(new TensorShape(rows, D), DType.F32);
        backend.Linear(gateT, lowT, up, null);
        backend.Sigmoid(gateT, gateT);
        backend.Mul(gateT, gateT, xnT);
        using Tensor gatedT = gateT.IntoShape(new TensorShape(rows, n, d));
        Tensor mixedT = new(new TensorShape(rows, d), DType.F32);
        backend.HcPreMix(mixedT, gatedT, mean);
        if (injectWeight is null) return (mixedT, null);
        Tensor rawT = new(new TensorShape(rows, n), DType.F32);
        backend.Linear(rawT, xnT, injectWeight, null);
        backend.Scale(rawT, rawT, 1f / n);
        backend.Sigmoid(rawT, rawT);
        backend.Scale(rawT, rawT, 2f);
        return (mixedT, rawT);
    }

    private static Tensor NormalizedStream(IBackend backend, ref Tensor stream, int rows, int n, int d, int D, float eps, Tensor onesRow,
        Tensor foldedNorm)
    {
        Tensor groups = new(new TensorShape(rows * n, d), DType.F32);
        Tensor flat = stream.IntoShape(new TensorShape(rows * n, d));
        backend.RmsNorm(groups, flat, onesRow, eps);
        stream = flat.IntoShape(new TensorShape(rows, n, d));
        using Tensor wide = groups.IntoShape(new TensorShape(1, rows, D));
        Tensor scaled = new(new TensorShape(1, rows, D), DType.F32);
        backend.AffineBroadcastLastDim(scaled, wide, foldedNorm, null);
        return scaled.IntoShape(new TensorShape(rows, D));
    }
}
