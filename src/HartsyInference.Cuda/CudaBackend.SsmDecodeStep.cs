using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda.Profiling;

namespace HartsyInference.Cuda;

public sealed partial class CudaBackend
{
    /// <summary>True when the Gated DeltaNet step runs its own kernels (ssm_decode_step_f32.ptx loaded); tests use it to confirm the fused
    /// path ran rather than the composed ops.</summary>
    internal bool HasSsmDecodeStep
    {
        get
        {
            EnsureKernels();
            return _kernels!.HasSsmDecodeStepKernels;
        }
    }

    /// <inheritdoc />
    /// <remarks>Two launches of ssm_decode_step_f32.ptx, the bits of the six prefill launches with the staged scan; a head wider than the
    /// kernel holds, a missing module, or the row-per-warp scan (<see cref="EngineKnobs.SsmScanStaged"/> off, whose arithmetic the fused
    /// step does not repeat) runs the composed ops.</remarks>
    public void SsmGatedDeltaStep(Tensor output, Tensor state, Tensor history, Tensor qk, Tensor v, Tensor z, Tensor alphaRaw, Tensor betaRaw,
        Tensor convW, Tensor dtBias, Tensor ssmA, Tensor normW, int kernel, int kHeads, int sk, int hv, int sv, float l2Eps, float qScale,
        float normEps, bool sigmoidGate)
    {
        using NvtxRange _nvtx = NvtxRange.Push("SsmGatedDeltaStep");
        int keyDim = kHeads * sk, valueDim = hv * sv, convDim = 2 * keyDim + valueDim;
        foreach (Tensor t in (ReadOnlySpan<Tensor>)[output, state, history, qk, v, z, alphaRaw, betaRaw, convW, dtBias, ssmA, normW])
        {
            if (t.DType != DType.F32) throw new NotSupportedException("SsmGatedDeltaStep supports F32 operands only.");
        }
        if (kHeads <= 0 || hv % kHeads != 0) throw new ArgumentException($"{hv} value heads do not group over {kHeads} key heads.");
        if (qk.ElementCount != 2L * keyDim || v.ElementCount != valueDim || z.ElementCount != valueDim || alphaRaw.ElementCount != hv
            || betaRaw.ElementCount != hv || output.ElementCount != valueDim || state.ElementCount != (long)hv * sv * sk
            || history.ElementCount != (long)(kernel - 1) * convDim || convW.ElementCount != (long)convDim * kernel || dtBias.ElementCount != hv
            || ssmA.ElementCount != hv || normW.ElementCount != sv)
            throw new ArgumentException("SsmGatedDeltaStep operands do not match the stated heads, widths and kernel.");
        EnsureKernels();
        if (!_kernels!.HasSsmDecodeStepKernels || sk > CudaKernels.SsmDecodeStepMaxHeadDim || sv > CudaKernels.SsmDecodeStepMaxHeadDim
            || kernel < 2 || !EngineKnobs.SsmScanStaged.Value)
        {
            IBackend.ComposeSsmGatedDeltaStep(this, output, state, history, qk, v, z, alphaRaw, betaRaw, convW, dtBias, ssmA, normW, kernel,
                kHeads, sk, hv, sv, l2Eps, qScale, normEps, sigmoidGate);
            return;
        }
        using OpScope _op = EnterOp();
        ulong pO = 0, pSt = 0, pH = 0, pQk = 0, pV = 0, pZ = 0, pAl = 0, pBe = 0, pW = 0, pDt = 0, pA = 0, pN = 0;
        bool cached = false;
        try
        {
            pSt = GpuTransferHelper.CopyToDevice(state);
            pH = GpuTransferHelper.CopyToDevice(history);
            pQk = GpuTransferHelper.CopyToDevice(qk);
            pV = GpuTransferHelper.CopyToDevice(v);
            pZ = GpuTransferHelper.CopyToDevice(z);
            pAl = GpuTransferHelper.CopyToDevice(alphaRaw);
            pBe = GpuTransferHelper.CopyToDevice(betaRaw);
            pW = GpuTransferHelper.CopyToDevice(convW);
            pDt = GpuTransferHelper.CopyToDevice(dtBias);
            pA = GpuTransferHelper.CopyToDevice(ssmA);
            pN = GpuTransferHelper.CopyToDevice(normW);
            nuint outBytes = GpuTransferHelper.ByteSize(output);
            pO = GpuTransferHelper.AllocateDevice(outBytes);
            _kernels.LaunchSsmGatedDeltaStep(pO, pSt, pQk, pV, pZ, pAl, pBe, pH, pW, pDt, pA, pN, kHeads, sk, hv, sv, kernel, l2Eps, qScale,
                normEps, sigmoidGate, _stream.Handle);
            GpuTransferHelper.CacheActivation(output, pO, outBytes);
            // The recurrent state and the conv carry were advanced in place: keep them resident.
            GpuTransferHelper.CacheActivation(state, pSt, GpuTransferHelper.ByteSize(state));
            GpuTransferHelper.CacheActivation(history, pH, GpuTransferHelper.ByteSize(history));
            cached = true;
        }
        finally
        {
            GpuTransferHelper.FreeDevice(pQk); GpuTransferHelper.FreeDevice(pV); GpuTransferHelper.FreeDevice(pZ);
            GpuTransferHelper.FreeDevice(pAl); GpuTransferHelper.FreeDevice(pBe); GpuTransferHelper.FreeDevice(pW);
            GpuTransferHelper.FreeDevice(pDt); GpuTransferHelper.FreeDevice(pA); GpuTransferHelper.FreeDevice(pN);
            if (!cached)
            {
                GpuTransferHelper.FreeDevice(pO);
                GpuTransferHelper.FreeDevice(pSt);
                GpuTransferHelper.FreeDevice(pH);
            }
        }
    }
}
