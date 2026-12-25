using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Host;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda.Profiling;

namespace HartsyInference.Cuda;

public sealed partial class CudaBackend
{
    /// <summary>True when a gated residual read of <paramref name="rows"/> rows at this shape runs the fused kernels.</summary>
    internal bool HcGatedReadIsFused(int rows, int n, int d, int r)
    {
        EnsureKernels();
        return _kernels!.HasHcGatedKernels && CudaKernels.HcGatedReadFits(rows, n, d, r);
    }

    /// <inheritdoc />
    /// <remarks>True when hc_gated_q8_0.ptx loaded (it loads only beside hc_gated.ptx).</remarks>
    public bool HcGatedReadsQ8_0
    {
        get
        {
            EnsureKernels();
            return _kernels!.HasHcGatedQ8Kernels;
        }
    }

    /// <inheritdoc />
    /// <remarks>Up to <see cref="CudaKernels.HcGatedMaxRows"/> rows run as two fused launches (hc_gated.ptx); any read they do not fit (more
    /// rows, a group or rank width that is not a multiple of 4, a low-rank row block past the shared-memory budget) takes the many-row read
    /// (hc_gated_rows.ptx), and the composed ops when that module is missing too.</remarks>
    /// <remarks>Q8_0 down, up and inject projections (as a GGUF stores them) are read packed: the fused kernels decode each weight as they
    /// read it (hc_gated_q8_0.ptx), and a read too wide for them decodes the projections to F32 first. Either way the result is the read of the
    /// decoded F32 weights.</remarks>
    public void HcGatedRead(Tensor mixed, Tensor? inject, Tensor x, Tensor normScale, Tensor down, Tensor up, Tensor? injectWeight, float eps)
    {
        using NvtxRange _nvtx = NvtxRange.Push("HcGatedRead");
        if (down.DType == DType.Q8_0)
        {
            HcGatedReadQ8(mixed, inject, x, normScale, down, up, injectWeight, eps);
            return;
        }
        (int rows, int n, int d, int r) = HcGatedCompose.ValidateRead(mixed, inject, x, normScale, down, up, injectWeight);
        if (!HcGatedReadIsFused(rows, n, d, r))
        {
            if (_kernels!.HasHcGatedRowsKernels && EngineKnobs.HcGatedRows.Value)
                HcGatedReadRows(mixed, inject, x, normScale, down, up, injectWeight, eps, rows, n, d, r);
            else HcGatedCompose.Read(this, mixed, inject, x, normScale, down, up, injectWeight, eps);
            return;
        }
        HcGatedReadFused(mixed, inject, x, normScale, down, up, injectWeight, eps, rows, n, d, r, q8: false);
    }

    /// <summary><see cref="HcGatedRead"/> with Q8_0 projections: the fused kernels when they serve the rows, otherwise the many-row read (or,
    /// without hc_gated_rows.ptx, the composed one) on the projections decoded to F32 for the call.</summary>
    private void HcGatedReadQ8(Tensor mixed, Tensor? inject, Tensor x, Tensor normScale, Tensor down, Tensor up, Tensor? injectWeight, float eps)
    {
        if (up.DType != DType.Q8_0 || injectWeight is not null && injectWeight.DType != DType.Q8_0)
            throw new NotSupportedException("A Q8_0 gated residual read takes Q8_0 down, up and inject projections together.");
        // The checks of the F32 read, on F32-shaped stand-ins (no storage is touched).
        using Tensor downShape = new(down.Shape, DType.F32);
        using Tensor upShape = new(up.Shape, DType.F32);
        using Tensor? injectShape = injectWeight is null ? null : new Tensor(injectWeight.Shape, DType.F32);
        (int rows, int n, int d, int r) = HcGatedCompose.ValidateRead(mixed, inject, x, normScale, downShape, upShape, injectShape);
        EnsureKernels();
        if (!_kernels!.HasHcGatedQ8Kernels)
            throw new NotSupportedException("A Q8_0 gated residual read needs hc_gated_q8_0.ptx, which is not in the Ptx folder.");
        if ((n * d) % 32 != 0 || r % 32 != 0)
            throw new NotSupportedException($"A Q8_0 gated residual read needs whole 32-value blocks per row; the rows are {n * d} and {r} wide.");
        if (HcGatedReadIsFused(rows, n, d, r))
        {
            HcGatedReadFused(mixed, inject, x, normScale, down, up, injectWeight, eps, rows, n, d, r, q8: true);
            return;
        }
        Tensor downF = DecodeQ8(down), upF = DecodeQ8(up);
        Tensor? injectF = injectWeight is null ? null : DecodeQ8(injectWeight);
        try
        {
            if (_kernels.HasHcGatedRowsKernels && EngineKnobs.HcGatedRows.Value)
                HcGatedReadRows(mixed, inject, x, normScale, downF, upF, injectF, eps, rows, n, d, r);
            else HcGatedCompose.Read(this, mixed, inject, x, normScale, downF, upF, injectF, eps);
        }
        finally
        {
            downF.Dispose();
            upF.Dispose();
            injectF?.Dispose();
        }
    }

    /// <summary>A Q8_0 tensor decoded to a new F32 activation on the device (scale times each value, as the host decode gives).</summary>
    private Tensor DecodeQ8(Tensor packed)
    {
        Tensor wide = new(packed.Shape, DType.F32);
        using OpScope _op = EnterOp();
        ulong pIn = 0, pOut = 0;
        bool cached = false;
        try
        {
            pIn = GpuTransferHelper.CopyToDevice(packed);
            nuint bytes = GpuTransferHelper.ByteSize(wide);
            pOut = GpuTransferHelper.AllocateDevice(bytes);
            _kernels!.LaunchHcDequantQ8_0(pOut, pIn, packed.ElementCount, _stream.Handle);
            GpuTransferHelper.CacheActivation(wide, pOut, bytes);
            cached = true;
            return wide;
        }
        catch
        {
            wide.Dispose();
            throw;
        }
        finally
        {
            if (!cached && pOut != 0) GpuTransferHelper.FreeDevice(pOut);
            if (pIn != 0) GpuTransferHelper.FreeDevice(pIn);
        }
    }

    /// <summary>The two fused launches of the read, on F32 or (<paramref name="q8"/>) Q8_0 projections.</summary>
    private void HcGatedReadFused(Tensor mixed, Tensor? inject, Tensor x, Tensor normScale, Tensor down, Tensor up, Tensor? injectWeight, float eps,
        int rows, int n, int d, int r, bool q8)
    {
        using OpScope _op = EnterOp();
        int projRows = r + (injectWeight is null ? 0 : n);
        nuint scratchBytes = CudaKernels.HcGatedReadScratchBytes(rows, n, projRows);
        ulong pX = 0, pNorm = 0, pDown = 0, pUp = 0, pInjW = 0, pMixed = 0, pInject = 0, pScratch = 0;
        bool cachedMixed = false, cachedInject = false;
        ulong persistent = EnsureDp4aScratch(scratchBytes);
        try
        {
            pX = GpuTransferHelper.CopyToDevice(x);
            pNorm = GpuTransferHelper.CopyToDevice(normScale);
            pDown = GpuTransferHelper.CopyToDevice(down);
            pUp = GpuTransferHelper.CopyToDevice(up);
            if (injectWeight is not null) pInjW = GpuTransferHelper.CopyToDevice(injectWeight);
            if (persistent == 0) pScratch = GpuTransferHelper.AllocateDevice(scratchBytes);
            nuint mixedBytes = GpuTransferHelper.ByteSize(mixed);
            pMixed = GpuTransferHelper.AllocateDevice(mixedBytes);
            nuint injectBytes = inject is null ? 0 : GpuTransferHelper.ByteSize(inject);
            if (inject is not null) pInject = GpuTransferHelper.AllocateDevice(injectBytes);
            _kernels!.LaunchHcGatedRead(pMixed, pInject, pX, pNorm, pDown, pUp, pInjW, persistent != 0 ? persistent : pScratch, rows, n, d, r,
                eps, _stream.Handle, q8);
            GpuTransferHelper.CacheActivation(mixed, pMixed, mixedBytes);
            cachedMixed = true;
            if (inject is not null)
            {
                GpuTransferHelper.CacheActivation(inject, pInject, injectBytes);
                cachedInject = true;
            }
        }
        finally
        {
            if (!cachedMixed && pMixed != 0) GpuTransferHelper.FreeDevice(pMixed);
            if (!cachedInject && pInject != 0) GpuTransferHelper.FreeDevice(pInject);
            if (pScratch != 0) GpuTransferHelper.FreeDevice(pScratch);
            if (pX != 0) GpuTransferHelper.FreeDevice(pX);
            if (pNorm != 0) GpuTransferHelper.FreeDevice(pNorm);
            if (pDown != 0) GpuTransferHelper.FreeDevice(pDown);
            if (pUp != 0) GpuTransferHelper.FreeDevice(pUp);
            if (pInjW != 0) GpuTransferHelper.FreeDevice(pInjW);
        }
    }

    /// <summary>The read of more rows than the decode kernels hold: the group norm and its scale in one pass (hc_gated_rows.ptx), the
    /// two low-rank products and the write weights' projection as GEMMs, and the sigmoid gate, product and group mean in one pass. The
    /// composed form makes four more passes over the <c>[rows, n · d]</c> stream.</summary>
    private void HcGatedReadRows(Tensor mixed, Tensor? inject, Tensor x, Tensor normScale, Tensor down, Tensor up, Tensor? injectWeight, float eps,
        int rows, int n, int d, int r)
    {
        int D = n * d;
        using Tensor xn = new(new TensorShape(rows, D), DType.F32);
        using Tensor low = new(new TensorShape(rows, r), DType.F32);
        using Tensor gate = new(new TensorShape(rows, D), DType.F32);
        using (OpScope _op = EnterOp())
        {
            ulong pX = GpuTransferHelper.CopyToDevice(x), pNorm = GpuTransferHelper.CopyToDevice(normScale);
            nuint bytes = GpuTransferHelper.ByteSize(xn);
            ulong pXn = GpuTransferHelper.AllocateDevice(bytes);
            try
            {
                _kernels!.LaunchHcRowsNorm(pXn, pX, pNorm, rows, n, d, eps, _stream.Handle);
            }
            catch
            {
                GpuTransferHelper.FreeDevice(pXn);
                throw;
            }
            finally
            {
                GpuTransferHelper.FreeDevice(pX);
                GpuTransferHelper.FreeDevice(pNorm);
            }
            GpuTransferHelper.CacheActivation(xn, pXn, bytes);
        }
        LinearF32Input(low, xn, down);
        Scale(low, low, 1f / n);
        Silu(low, low);
        LinearF32Input(gate, low, up);
        using (OpScope _op = EnterOp())
        {
            ulong pGate = GpuTransferHelper.CopyToDevice(gate), pXn = GpuTransferHelper.CopyToDevice(xn);
            nuint bytes = GpuTransferHelper.ByteSize(mixed);
            ulong pMixed = GpuTransferHelper.AllocateDevice(bytes);
            try
            {
                _kernels!.LaunchHcRowsMix(pMixed, pGate, pXn, rows, n, d, _stream.Handle);
            }
            catch
            {
                GpuTransferHelper.FreeDevice(pMixed);
                throw;
            }
            finally
            {
                GpuTransferHelper.FreeDevice(pGate);
                GpuTransferHelper.FreeDevice(pXn);
            }
            GpuTransferHelper.CacheActivation(mixed, pMixed, bytes);
        }
        if (injectWeight is null) return;
        LinearF32Input(inject!, xn, injectWeight);
        Scale(inject!, inject!, 1f / n);
        Sigmoid(inject!, inject!);
        Scale(inject!, inject!, 2f);
    }

    /// <inheritdoc />
    /// <remarks>One launch of hc_gated.ptx; the composed HcPostMix runs when the module is missing.</remarks>
    public void HcGatedWrite(Tensor output, Tensor residual, Tensor sub, Tensor inject)
    {
        using NvtxRange _nvtx = NvtxRange.Push("HcGatedWrite");
        (int rows, int n, int d) = HcGatedCompose.ValidateWrite(output, residual, sub, inject);
        EnsureKernels();
        if (!_kernels!.HasHcGatedKernels)
        {
            HcGatedCompose.Write(this, output, residual, sub, inject);
            return;
        }
        using OpScope _op = EnterOp();
        ulong pRes = 0, pSub = 0, pInject = 0, pOut = 0;
        bool cached = false;
        try
        {
            pRes = GpuTransferHelper.CopyToDevice(residual);
            pSub = GpuTransferHelper.CopyToDevice(sub);
            pInject = GpuTransferHelper.CopyToDevice(inject);
            nuint bytes = GpuTransferHelper.ByteSize(output);
            pOut = GpuTransferHelper.AllocateDevice(bytes);
            _kernels.LaunchHcGatedWrite(pOut, pRes, pSub, pInject, rows, n, d, _stream.Handle);
            GpuTransferHelper.CacheActivation(output, pOut, bytes);
            cached = true;
        }
        finally
        {
            if (!cached && pOut != 0) GpuTransferHelper.FreeDevice(pOut);
            if (pRes != 0) GpuTransferHelper.FreeDevice(pRes);
            if (pSub != 0) GpuTransferHelper.FreeDevice(pSub);
            if (pInject != 0) GpuTransferHelper.FreeDevice(pInject);
        }
    }
}
