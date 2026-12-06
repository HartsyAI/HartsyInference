using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda.Profiling;
using HartsyInference.Core.Backends.Gpu;
using HartsyInference.Core.Backends.Host;

namespace HartsyInference.Cuda;

// Fused DiT norm/activation ops and the Gated-DeltaNet prefill on the device. Each validates through its Core
// reference so the errors match the host default, and falls back to it when the module is absent.
public sealed partial class CudaBackend
{
    /// <inheritdoc />
    public void SsmConvSplitPrefill(Tensor q, Tensor k, Tensor v, Tensor qkvMixed, Tensor history, Tensor convW,
        int kernel, int kHeads, int skDim, int vHeads, int svDim, float eps, float qScale)
    {
        using NvtxRange _nvtx = NvtxRange.Push("SsmConvSplitPrefill");
        int seq = GatedDeltaNetReference.ValidateConvSplit(q, k, v, qkvMixed, history, convW, kernel, kHeads, skDim, vHeads, svDim);
        using OpScope _op = EnterOp();
        EnsureKernels();
        if (!_kernels!.HasSsmPrefillKernels)
        {
            GatedDeltaNetReference.ConvSplit(q, k, v, qkvMixed, history, convW, kernel, kHeads, skDim, vHeads, svDim, eps, qScale);
            return;
        }
        int keyDim = kHeads * skDim, valueDim = vHeads * svDim;
        ulong pQ = 0, pK = 0, pV = 0, pM = 0, pH = 0, pW = 0;
        bool cached = false;
        try
        {
            pM = GpuTransferHelper.CopyToDevice(qkvMixed);
            pH = GpuTransferHelper.CopyToDevice(history);
            pW = GpuTransferHelper.CopyToDevice(convW);
            pQ = GpuTransferHelper.AllocateDevice(GpuTransferHelper.ByteSize(q));
            pK = GpuTransferHelper.AllocateDevice(GpuTransferHelper.ByteSize(k));
            pV = GpuTransferHelper.AllocateDevice(GpuTransferHelper.ByteSize(v));
            _kernels.LaunchSsmConvSplitPrefill(pQ, pK, pV, pM, pH, pW, 2 * keyDim + valueDim, keyDim, valueDim, kernel, seq,
                kHeads, skDim, eps, qScale, _stream.Handle);
            GpuTransferHelper.CacheActivation(q, pQ, GpuTransferHelper.ByteSize(q));
            GpuTransferHelper.CacheActivation(k, pK, GpuTransferHelper.ByteSize(k));
            GpuTransferHelper.CacheActivation(v, pV, GpuTransferHelper.ByteSize(v));
            // The carry was advanced in place: keep it resident for the next chunk or decode step.
            GpuTransferHelper.CacheActivation(history, pH, GpuTransferHelper.ByteSize(history));
            cached = true;
        }
        finally
        {
            GpuTransferHelper.FreeDevice(pM);
            GpuTransferHelper.FreeDevice(pW);
            if (!cached)
            {
                GpuTransferHelper.FreeDevice(pQ);
                GpuTransferHelper.FreeDevice(pK);
                GpuTransferHelper.FreeDevice(pV);
            }
        }
    }

    /// <inheritdoc />
    public void SsmDeltaPrefill(Tensor output, Tensor state, Tensor q, Tensor k, Tensor v, Tensor z, Tensor alphaRaw,
        Tensor betaRaw, Tensor dtBias, Tensor ssmA, Tensor normW, int hv, int sv, int sk, int repeat, float eps)
        => SsmDeltaPrefillCore(output, state, q, k, v, z, alphaRaw, betaRaw, dtBias, ssmA, normW, hv, sv, sk, repeat, eps,
            sigmoidGate: false);

    /// <summary>True when the delta-rule prefill runs on the device (ssm_prefill_f32.ptx loaded). Tests use it to confirm
    /// the device path ran rather than the host fallback.</summary>
    internal bool HasSsmDevicePrefill => _kernels?.HasSsmPrefillKernels == true;

    /// <summary>The delta-rule prefill with either output gate: silu(z) for <see cref="SsmDeltaPrefill"/>, sigmoid(z) for the
    /// Qwen4 op. Runs on the device when ssm_prefill_f32.ptx loaded; otherwise the host reference.</summary>
    private void SsmDeltaPrefillCore(Tensor output, Tensor state, Tensor q, Tensor k, Tensor v, Tensor z, Tensor alphaRaw,
        Tensor betaRaw, Tensor dtBias, Tensor ssmA, Tensor normW, int hv, int sv, int sk, int repeat, float eps, bool sigmoidGate)
    {
        using NvtxRange _nvtx = NvtxRange.Push(sigmoidGate ? "SsmDeltaPrefillSigmoidGate" : "SsmDeltaPrefill");
        int seq = GatedDeltaNetReference.ValidateDeltaScan(output, state, q, k, v, z, alphaRaw, betaRaw, dtBias, ssmA, normW, hv, sv, sk, repeat);
        using OpScope _op = EnterOp();
        EnsureKernels();
        bool onDevice = _kernels!.HasSsmPrefillKernels && sk <= CudaKernels.SsmPrefillMaxKeyDim;
        if (!onDevice)
        {
            GatedDeltaNetReference.DeltaScan(output, state, q, k, v, z, alphaRaw, betaRaw, dtBias, ssmA, normW, hv, sv, sk, repeat, eps,
                sigmoidGate: sigmoidGate);
            return;
        }
        ulong pO = 0, pSt = 0, pQ = 0, pK = 0, pV = 0, pZ = 0, pAl = 0, pBe = 0, pDt = 0, pSa = 0, pNw = 0;
        bool cached = false;
        try
        {
            pSt = GpuTransferHelper.CopyToDevice(state);
            pQ = GpuTransferHelper.CopyToDevice(q);
            pK = GpuTransferHelper.CopyToDevice(k);
            pV = GpuTransferHelper.CopyToDevice(v);
            pZ = GpuTransferHelper.CopyToDevice(z);
            pAl = GpuTransferHelper.CopyToDevice(alphaRaw);
            pBe = GpuTransferHelper.CopyToDevice(betaRaw);
            pDt = GpuTransferHelper.CopyToDevice(dtBias);
            pSa = GpuTransferHelper.CopyToDevice(ssmA);
            pNw = GpuTransferHelper.CopyToDevice(normW);
            nuint outBytes = GpuTransferHelper.ByteSize(output);
            pO = GpuTransferHelper.AllocateDevice(outBytes);
            _kernels.LaunchSsmDeltaPrefill(pO, pSt, pQ, pK, pV, pZ, pAl, pBe, pDt, pSa, pNw, seq, hv, sv, sk, repeat, eps,
                sigmoidGate, _stream.Handle);
            GpuTransferHelper.CacheActivation(output, pO, outBytes);
            // The recurrent state was advanced in place: keep it resident.
            GpuTransferHelper.CacheActivation(state, pSt, GpuTransferHelper.ByteSize(state));
            cached = true;
        }
        finally
        {
            GpuTransferHelper.FreeDevice(pQ); GpuTransferHelper.FreeDevice(pK); GpuTransferHelper.FreeDevice(pV);
            GpuTransferHelper.FreeDevice(pZ); GpuTransferHelper.FreeDevice(pAl); GpuTransferHelper.FreeDevice(pBe);
            GpuTransferHelper.FreeDevice(pDt); GpuTransferHelper.FreeDevice(pSa); GpuTransferHelper.FreeDevice(pNw);
            if (!cached) GpuTransferHelper.FreeDevice(pO);
        }
    }
}
