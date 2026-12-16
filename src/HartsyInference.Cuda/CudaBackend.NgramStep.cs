using HartsyInference.Core.Tensors;
using HartsyInference.Cuda.Profiling;

namespace HartsyInference.Cuda;

public sealed partial class CudaBackend
{
    /// <inheritdoc />
    public bool SupportsNgramGateConvStep
    {
        get
        {
            EnsureKernels();
            return _kernels!.HasNgramStepKernel;
        }
    }

    /// <inheritdoc />
    /// <remarks>One launch of ngram_step_f32.ptx; the stream and the ring are updated in place and stay resident.</remarks>
    public void NgramGateConvStep(Tensor stream, Tensor key, Tensor value, Tensor normKey, Tensor normQuery, Tensor normConv, Tensor taps,
        Tensor ring, ulong devicePos, int groups, int kernel, int dilation, float eps)
    {
        using NvtxRange _nvtx = NvtxRange.Push("NgramGateConvStep");
        foreach (Tensor t in (ReadOnlySpan<Tensor>)[stream, key, value, normKey, normQuery, normConv, taps, ring])
        {
            if (t.DType != DType.F32) throw new NotSupportedException("NgramGateConvStep supports F32 operands only.");
        }
        if (devicePos == 0) throw new ArgumentException("NgramGateConvStep reads its position from a device position buffer.", nameof(devicePos));
        long width = stream.ElementCount;
        if (groups <= 0 || width % groups != 0) throw new ArgumentException($"{width} channels do not split into {groups} groups.", nameof(groups));
        int d = (int)(width / groups);
        long ringRows = ring.ElementCount / Math.Max(1, width);
        if (key.ElementCount != width || value.ElementCount != d || normKey.ElementCount != width || normQuery.ElementCount != width
            || normConv.ElementCount != width || taps.ElementCount != (long)kernel * width || ring.ElementCount != ringRows * width
            || kernel < 1 || dilation < 1 || ringRows < (long)(kernel - 1) * dilation + 1)
            throw new ArgumentException("NgramGateConvStep operands do not match the stated groups, kernel and dilation.");
        EnsureKernels();
        if (!_kernels!.HasNgramStepKernel) throw new NotSupportedException("NgramGateConvStep needs ngram_step_f32.ptx, which is not in " +
            "the Ptx folder.");
        using OpScope _op = EnterOp();
        ulong pS = 0, pK = 0, pV = 0, pNk = 0, pNq = 0, pNc = 0, pT = 0, pR = 0;
        bool cached = false;
        try
        {
            pS = GpuTransferHelper.CopyToDevice(stream);
            pK = GpuTransferHelper.CopyToDevice(key);
            pV = GpuTransferHelper.CopyToDevice(value);
            pNk = GpuTransferHelper.CopyToDevice(normKey);
            pNq = GpuTransferHelper.CopyToDevice(normQuery);
            pNc = GpuTransferHelper.CopyToDevice(normConv);
            pT = GpuTransferHelper.CopyToDevice(taps);
            pR = GpuTransferHelper.CopyToDevice(ring);
            _kernels.LaunchNgramGateConvStep(pS, pK, pV, pNk, pNq, pNc, pT, pR, devicePos, groups, d, kernel, dilation, (int)ringRows, eps,
                _stream.Handle);
            // The stream and the ring were written in place: keep them resident.
            GpuTransferHelper.CacheActivation(stream, pS, GpuTransferHelper.ByteSize(stream));
            GpuTransferHelper.CacheActivation(ring, pR, GpuTransferHelper.ByteSize(ring));
            cached = true;
        }
        finally
        {
            GpuTransferHelper.FreeDevice(pK); GpuTransferHelper.FreeDevice(pV); GpuTransferHelper.FreeDevice(pNk);
            GpuTransferHelper.FreeDevice(pNq); GpuTransferHelper.FreeDevice(pNc); GpuTransferHelper.FreeDevice(pT);
            if (!cached)
            {
                GpuTransferHelper.FreeDevice(pS);
                GpuTransferHelper.FreeDevice(pR);
            }
        }
    }
}
