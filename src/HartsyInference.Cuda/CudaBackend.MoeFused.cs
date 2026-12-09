using HartsyInference.Core.Backends.Experts;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda.Profiling;

namespace HartsyInference.Cuda;

// The fused MoE decode stage: the routed experts and the shared expert of a small batch in two launches after the router, each block
// quantizing its activation rows in shared memory, so the stage needs no quantize, combine or shared-expert launches of its own.
public sealed unsafe partial class CudaBackend
{
    /// <summary>Largest dynamic shared memory a fused kernel takes without an opt-in attribute.</summary>
    private const int MoeFusedMaxSharedBytes = 48 * 1024;

    /// <inheritdoc />
    public bool SupportsMoeExpertsFused(in MoeFusedExperts experts, int tokens, int topk)
    {
        if (_kernels is null || tokens < 1 || topk < 1 || experts.Gate.Count == 0 || experts.Gate.Count != experts.Up.Count
            || experts.Gate.Count != experts.Down.Count) return false;
        Tensor g0 = experts.Gate[0], d0 = experts.Down[0];
        DType gateType = g0.DType, downType = d0.DType;
        if (experts.Up[0].DType != gateType || !_kernels.HasMoeFusedKernel(gateType) || !_kernels.HasMoeFusedKernel(downType)) return false;
        if (g0.Shape.Rank != 2 || d0.Shape.Rank != 2) return false;
        long inter = g0.Shape[0], hidden = g0.Shape[1];
        if (d0.Shape[0] != hidden || d0.Shape[1] != inter || hidden % gateType.BlockElementCount != 0 || inter % downType.BlockElementCount != 0
            || hidden % 32 != 0 || inter % 32 != 0) return false;
        long sharedInter = 0;
        if (experts.HasShared)
        {
            if (experts.SharedGate is not { } sg || experts.SharedDown is not { } sd) return false;
            Tensor su = experts.SharedUp!;
            DType sharedType = su.DType;
            if (sg.DType != sharedType || (sharedType != gateType && sharedType != DType.Q8_0)) return false;
            if (sd.DType != downType && sd.DType != DType.Q8_0) return false;
            sharedInter = su.Shape[0];
            if (su.Shape.Rank != 2 || sg.Shape != su.Shape || su.Shape[1] != hidden || sd.Shape.Rank != 2 || sd.Shape[0] != hidden
                || sd.Shape[1] != sharedInter || sharedInter % 32 != 0 || sharedInter % sd.DType.BlockElementCount != 0) return false;
            if (experts.SharedGateScore is { } score && (score.DType != DType.F32 || score.ElementCount != hidden)) return false;
        }
        return CudaKernels.MoeFusedSharedBytes((int)hidden) <= MoeFusedMaxSharedBytes
            && CudaKernels.MoeFusedSharedBytes((int)(topk * inter + sharedInter)) <= MoeFusedMaxSharedBytes;
    }

    /// <inheritdoc />
    public void MoeExpertsFused(Tensor output, Tensor x, Tensor topkIdx, Tensor topkWeight, in MoeFusedExperts experts, int topk)
    {
        using NvtxRange _nvtx = NvtxRange.Push("MoeExpertsFused");
        using OpScope _op = EnterOp();
        EnsureKernels();
        int tokens = (int)(topkIdx.ElementCount / topk);
        if (!SupportsMoeExpertsFused(experts, tokens, topk))
            throw new NotSupportedException($"MoeExpertsFused has no kernel for gate {experts.Gate[0].DType} / down {experts.Down[0].DType} at this shape.");
        int inter = (int)experts.Gate[0].Shape[0], hidden = (int)experts.Gate[0].Shape[1];
        int sharedInter = experts.HasShared ? (int)experts.SharedUp!.Shape[0] : 0;
        if (x.ElementCount != (long)tokens * hidden || output.ElementCount != (long)tokens * hidden)
            throw new ArgumentException("x and output must hold one row of hidden per token.");
        if (topkWeight.ElementCount != (long)tokens * topk) throw new ArgumentException("topkWeight must hold topk weights per token.", nameof(topkWeight));
        if (!TryResolveExpertGroup(experts.Gate, out ulong gateBase, out long stride)
            || !TryResolveExpertGroup(experts.Up, out ulong upBase, out long upStride) || upStride != stride
            || !TryResolveExpertGroup(experts.Down, out ulong downBase, out long downStride))
            throw new InvalidOperationException("MoeExpertsFused needs the routed experts resident and contiguous.");

        ulong pX = 0, pIdx = 0, pW = 0, pSg = 0, pSu = 0, pSd = 0, pScore = 0, pAct = 0, pLogit = 0, pOut = 0;
        bool cached = false;
        try
        {
            pX = GpuTransferHelper.CopyToDevice(x);
            pIdx = GpuTransferHelper.CopyToDevice(topkIdx);
            pW = GpuTransferHelper.CopyToDevice(topkWeight);
            if (experts.HasShared)
            {
                pSg = GpuTransferHelper.CopyToDevice(experts.SharedGate!);
                pSu = GpuTransferHelper.CopyToDevice(experts.SharedUp!);
                pSd = GpuTransferHelper.CopyToDevice(experts.SharedDown!);
                if (experts.SharedGateScore is not null)
                {
                    pScore = GpuTransferHelper.CopyToDevice(experts.SharedGateScore);
                    pLogit = GpuTransferHelper.AllocateDevice((nuint)(tokens * sizeof(float)));
                }
            }
            pAct = GpuTransferHelper.AllocateDevice((nuint)((long)tokens * (topk * inter + sharedInter) * sizeof(float)));
            nuint bytes = GpuTransferHelper.ByteSize(output);
            pOut = GpuTransferHelper.AllocateDevice(bytes);
            DType gateType = experts.Gate[0].DType, downType = experts.Down[0].DType;
            bool sharedUpQ8 = experts.HasShared && experts.SharedUp!.DType != gateType;
            bool sharedDownQ8 = experts.HasShared && experts.SharedDown!.DType != downType;
            _kernels!.LaunchMoeFusedGateUp(gateType, pAct, pLogit, pX, gateBase, upBase, pIdx, stride, pSg, pSu, pScore, sharedUpQ8, inter,
                sharedInter, hidden, topk, tokens, experts.Gate.Count, experts.Gelu, _stream.Handle);
            _kernels.LaunchMoeFusedDown(downType, pOut, pAct, pLogit, pW, downBase, pIdx, downStride, pSd, sharedDownQ8, hidden, inter, sharedInter,
                topk, tokens, experts.Down.Count, _stream.Handle);
            GpuTransferHelper.CacheActivation(output, pOut, bytes);
            cached = true;
        }
        finally
        {
            if (!cached) GpuTransferHelper.FreeDevice(pOut);
            GpuTransferHelper.FreeDevice(pAct);
            GpuTransferHelper.FreeDevice(pLogit);
            GpuTransferHelper.FreeDevice(pScore);
            GpuTransferHelper.FreeDevice(pSd);
            GpuTransferHelper.FreeDevice(pSu);
            GpuTransferHelper.FreeDevice(pSg);
            GpuTransferHelper.FreeDevice(pW);
            GpuTransferHelper.FreeDevice(pIdx);
            GpuTransferHelper.FreeDevice(pX);
        }
    }
}
