using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Host;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda.Profiling;

namespace HartsyInference.Cuda;

public sealed partial class CudaBackend
{
    /// <inheritdoc />
    /// <remarks>Up to <see cref="CudaKernels.HcGatedMaxRows"/> rows run as two fused launches (hc_gated.ptx); more rows, a group or rank
    /// width that is not a multiple of 4, or a missing module take the composed ops.</remarks>
    public void HcGatedRead(Tensor mixed, Tensor? inject, Tensor x, Tensor hcNorm, Tensor down, Tensor up, Tensor? injectWeight, float eps)
    {
        using NvtxRange _nvtx = NvtxRange.Push("HcGatedRead");
        (int rows, int n, int d, int r) = HcGatedCompose.ValidateRead(mixed, inject, x, hcNorm, down, up, injectWeight);
        EnsureKernels();
        if (rows > CudaKernels.HcGatedMaxRows || d % 4 != 0 || r % 4 != 0 || !_kernels!.HasHcGatedKernels)
        {
            HcGatedCompose.Read(this, mixed, inject, x, hcNorm, down, up, injectWeight, eps);
            return;
        }
        using OpScope _op = EnterOp();
        int projRows = r + (injectWeight is null ? 0 : n);
        nuint scratchBytes = CudaKernels.HcGatedReadScratchBytes(rows, n, projRows);
        ulong pX = 0, pNorm = 0, pDown = 0, pUp = 0, pInjW = 0, pMixed = 0, pInject = 0, pScratch = 0;
        bool cachedMixed = false, cachedInject = false;
        ulong persistent = EnsureDp4aScratch(scratchBytes);
        try
        {
            pX = GpuTransferHelper.CopyToDevice(x);
            pNorm = GpuTransferHelper.CopyToDevice(hcNorm);
            pDown = GpuTransferHelper.CopyToDevice(down);
            pUp = GpuTransferHelper.CopyToDevice(up);
            if (injectWeight is not null) pInjW = GpuTransferHelper.CopyToDevice(injectWeight);
            if (persistent == 0) pScratch = GpuTransferHelper.AllocateDevice(scratchBytes);
            nuint mixedBytes = GpuTransferHelper.ByteSize(mixed);
            pMixed = GpuTransferHelper.AllocateDevice(mixedBytes);
            nuint injectBytes = inject is null ? 0 : GpuTransferHelper.ByteSize(inject);
            if (inject is not null) pInject = GpuTransferHelper.AllocateDevice(injectBytes);
            _kernels.LaunchHcGatedRead(pMixed, pInject, pX, pNorm, pDown, pUp, pInjW, persistent != 0 ? persistent : pScratch, rows, n, d, r,
                eps, _stream.Handle);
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
