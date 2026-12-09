using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda.Profiling;

namespace HartsyInference.Cuda;

public sealed partial class CudaBackend
{
    /// <summary>True when a Gated DeltaNet step of these head widths runs the fused kernels.</summary>
    internal bool SsmGatedDeltaDecodeIsFused(int sk, int sv)
    {
        EnsureKernels();
        return _kernels!.HasSsmDecodeFusedKernels && sk <= CudaKernels.SsmDecodeMaxHeadDim && sv <= CudaKernels.SsmDecodeMaxHeadDim;
    }

    /// <inheritdoc />
    /// <remarks>Two launches of ssm_decode_fused_f32.ptx; head widths past 256 or a missing module take the composed ops.</remarks>
    public void SsmGatedDeltaDecode(Tensor output, Tensor state, Tensor history, Tensor projection, Tensor convW, Tensor dtBias, Tensor ssmA,
        Tensor normW, int kernel, int kHeads, int sk, int hv, int sv, float l2Eps, float qScale, float normEps, bool sigmoidGate)
    {
        using NvtxRange _nvtx = NvtxRange.Push("SsmGatedDeltaDecode");
        int keyDim = kHeads * sk, valueDim = hv * sv, convDim = 2 * keyDim + valueDim;
        if (output.DType != DType.F32 || state.DType != DType.F32 || history.DType != DType.F32 || projection.DType != DType.F32
            || convW.DType != DType.F32 || dtBias.DType != DType.F32 || ssmA.DType != DType.F32 || normW.DType != DType.F32)
            throw new NotSupportedException("SsmGatedDeltaDecode supports F32 only.");
        if (hv % kHeads != 0) throw new ArgumentException($"{hv} value heads do not group over {kHeads} key heads.");
        if (projection.ElementCount != convDim + valueDim + 2L * hv || output.ElementCount != valueDim || state.ElementCount != (long)hv * sv * sk
            || history.ElementCount != (long)(kernel - 1) * convDim || convW.ElementCount != (long)convDim * kernel || dtBias.ElementCount != hv
            || ssmA.ElementCount != hv || normW.ElementCount != sv)
            throw new ArgumentException("SsmGatedDeltaDecode operands do not match the stated heads, widths and kernel.");
        if (!SsmGatedDeltaDecodeIsFused(sk, sv))
        {
            IBackend.ComposeSsmGatedDeltaDecode(this, output, state, history, projection, convW, dtBias, ssmA, normW, kernel, kHeads, sk, hv, sv,
                l2Eps, qScale, normEps, sigmoidGate);
            return;
        }
        using OpScope _op = EnterOp();
        ulong pO = 0, pSt = 0, pP = 0, pH = 0, pW = 0, pDt = 0, pA = 0, pN = 0;
        bool cached = false;
        try
        {
            pSt = GpuTransferHelper.CopyToDevice(state);
            pH = GpuTransferHelper.CopyToDevice(history);
            pP = GpuTransferHelper.CopyToDevice(projection);
            pW = GpuTransferHelper.CopyToDevice(convW);
            pDt = GpuTransferHelper.CopyToDevice(dtBias);
            pA = GpuTransferHelper.CopyToDevice(ssmA);
            pN = GpuTransferHelper.CopyToDevice(normW);
            nuint outBytes = GpuTransferHelper.ByteSize(output);
            pO = GpuTransferHelper.AllocateDevice(outBytes);
            _kernels!.LaunchSsmGatedDeltaDecode(pO, pSt, pP, pH, pW, pDt, pA, pN, kernel, kHeads, sk, hv, sv, l2Eps, qScale, normEps, sigmoidGate,
                _stream.Handle);
            GpuTransferHelper.CacheActivation(output, pO, outBytes);
            // The state and the conv carry were advanced in place: keep them resident.
            GpuTransferHelper.CacheActivation(state, pSt, GpuTransferHelper.ByteSize(state));
            GpuTransferHelper.CacheActivation(history, pH, GpuTransferHelper.ByteSize(history));
            cached = true;
        }
        finally
        {
            GpuTransferHelper.FreeDevice(pP);
            GpuTransferHelper.FreeDevice(pW);
            GpuTransferHelper.FreeDevice(pDt);
            GpuTransferHelper.FreeDevice(pA);
            GpuTransferHelper.FreeDevice(pN);
            if (!cached && pO != 0) GpuTransferHelper.FreeDevice(pO);
        }
    }
}
