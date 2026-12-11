using HartsyInference.Core.Backends.Experts;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda.Profiling;

namespace HartsyInference.Cuda;

// The fused MoE decode stage: the routed experts and the shared expert of a small batch in two launches after the router, each reading
// its activation quantized once for the call (the producer's sidecar or one quantize launch), so the stage needs no combine or
// shared-expert launches of its own.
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
        // RunFused always hands both kernels the activation already quantized, so they take no shared memory. The bound is that of the
        // kernels' own per-block quantize, kept as the A/B seam a caller of the launch wrappers without the quantized rows takes; at the
        // shapes the fused stage serves it is far from binding.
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
        RequireFused(output, x, topkWeight, experts, tokens, topk);
        if (!TryResolveExpertGroup(experts.Gate, out ulong gateBase, out long stride)
            || !TryResolveExpertGroup(experts.Up, out ulong upBase, out long upStride) || upStride != stride
            || !TryResolveExpertGroup(experts.Down, out ulong downBase, out long downStride))
            throw new InvalidOperationException("MoeExpertsFused needs the routed experts resident and contiguous.");
        ulong pIdx = 0;
        try
        {
            pIdx = GpuTransferHelper.CopyToDevice(topkIdx);
            RunFused(output, x, topkWeight, experts, tokens, topk, pIdx, gateBase, upBase, stride, downBase, downStride, rowPtrs: 0);
        }
        finally
        {
            GpuTransferHelper.FreeDevice(pIdx);
        }
    }

    /// <inheritdoc/>
    public bool SupportsMoeExpertsFusedRows(in MoeFusedExperts experts, int tokens, int topk) => SupportsMoeExpertsFused(experts, tokens, topk);

    /// <inheritdoc />
    public void MoeExpertsFusedRows(Tensor output, Tensor x, ReadOnlySpan<int> rowExperts, Tensor topkWeight, in MoeFusedExperts experts, int topk)
    {
        using NvtxRange _nvtx = NvtxRange.Push("MoeExpertsFusedRows");
        using OpScope _op = EnterOp();
        EnsureKernels();
        int rows = rowExperts.Length, tokens = rows / topk;
        if (rows == 0 || rows % topk != 0) throw new ArgumentException("rowExperts must hold topk entries per token.", nameof(rowExperts));
        RequireFused(output, x, topkWeight, experts, tokens, topk);
        // Gate rows, then up, then down: one device address per (token, slot) pair, 0 for a pair whose expert runs elsewhere.
        Span<ulong> table = rows <= 256 ? stackalloc ulong[3 * rows] : new ulong[3 * rows];
        for (int r = 0; r < rows; r++)
        {
            int e = rowExperts[r];
            if (e < 0) { table[r] = table[rows + r] = table[2 * rows + r] = 0; continue; }
            if ((uint)e >= (uint)experts.Gate.Count) throw new ArgumentOutOfRangeException(nameof(rowExperts), e, "Expert id is outside the layer.");
            table[r] = ResidentAddress(experts.Gate[e]);
            table[rows + r] = ResidentAddress(experts.Up[e]);
            table[2 * rows + r] = ResidentAddress(experts.Down[e]);
        }
        ulong pTable = 0;
        try
        {
            nuint tableBytes = (nuint)(table.Length * sizeof(ulong));
            pTable = GpuTransferHelper.AllocateDevice(tableBytes);
            fixed (ulong* host = table) CudaMemory.CopyHostToDeviceAsync(pTable, host, tableBytes, _stream.Handle);
            RunFused(output, x, topkWeight, experts, tokens, topk, ids: 0, gateBase: 0, upBase: 0, stride: 0, downBase: 0, downStride: 0, pTable);
        }
        finally
        {
            GpuTransferHelper.FreeDevice(pTable);
        }
    }

    /// <summary>The device copy of a weight the caller has pinned resident; never uploads one.</summary>
    private static ulong ResidentAddress(Tensor weight)
    {
        if (!GpuTransferHelper.IsWeightCached(weight))
            throw new InvalidOperationException("MoeExpertsFusedRows runs only experts resident on the device; this expert's weights are not.");
        return GpuTransferHelper.CopyToDevice(weight);
    }

    private void RequireFused(Tensor output, Tensor x, Tensor topkWeight, in MoeFusedExperts experts, int tokens, int topk)
    {
        if (!SupportsMoeExpertsFused(experts, tokens, topk))
            throw new NotSupportedException($"MoeExpertsFused has no kernel for gate {experts.Gate[0].DType} / down {experts.Down[0].DType} at this shape.");
        long hidden = experts.Gate[0].Shape[1];
        if (x.ElementCount != tokens * hidden || output.ElementCount != tokens * hidden)
            throw new ArgumentException("x and output must hold one row of hidden per token.");
        if (topkWeight.ElementCount != (long)tokens * topk) throw new ArgumentException("topkWeight must hold topk weights per token.", nameof(topkWeight));
    }

    /// <summary>Launches the two fused kernels: the routed weights from a resident stack (<paramref name="rowPtrs"/> 0) or from a device
    /// table of per-pair row addresses.</summary>
    private void RunFused(Tensor output, Tensor x, Tensor topkWeight, in MoeFusedExperts experts, int tokens, int topk, ulong ids, ulong gateBase,
        ulong upBase, long stride, ulong downBase, long downStride, ulong rowPtrs)
    {
        int inter = (int)experts.Gate[0].Shape[0], hidden = (int)experts.Gate[0].Shape[1];
        int sharedInter = experts.HasShared ? (int)experts.SharedUp!.Shape[0] : 0;
        ulong pX = 0, pW = 0, pSg = 0, pSu = 0, pSd = 0, pScore = 0, pAct = 0, pLogit = 0, pOut = 0, pQuant = 0, pActQuant = 0;
        bool cached = false;
        try
        {
            pX = GpuTransferHelper.CopyToDevice(x);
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
            // The activation quantized once (or its producer's Q8_1 sidecar), not by every block of the gate/up launch: the same bytes.
            ulong pXq, pXd, pXs;
            if (tokens != 1 || !GpuTransferHelper.TryGetSidecar(x, hidden, out pXq, out pXd, out pXs))
            {
                int kblocks = tokens * (hidden / 32);
                nuint xqBytes = (nuint)(((long)tokens * hidden + 255) & ~255L);
                nuint xdBytes = (nuint)(((long)kblocks * sizeof(float) + 255) & ~255L);
                pQuant = GpuTransferHelper.AllocateDevice(xqBytes + 2 * xdBytes);
                pXq = pQuant;
                pXd = pQuant + xqBytes;
                pXs = pQuant + xqBytes + xdBytes;
                _kernels!.LaunchQuantizeActivationQ8_1(pXq, pXd, pXs, pX, tokens, hidden, _stream.Handle);
            }
            _kernels!.LaunchMoeFusedGateUp(gateType, pAct, pLogit, pX, gateBase, upBase, ids, stride, rowPtrs, pSg, pSu, pScore, sharedUpQ8, inter,
                sharedInter, hidden, topk, tokens, experts.Gate.Count, experts.Gelu, _stream.Handle, pXq, pXd, pXs);
            // The whole act quantized once (one Q8_1 run over the routed rows, then the shared rows), not by every block of the down launch.
            int actLength = tokens * (topk * inter + sharedInter);
            nuint aqBytes = (nuint)((actLength + 255L) & ~255L), adBytes = (nuint)(((long)actLength / 32 * sizeof(float) + 255) & ~255L);
            pActQuant = GpuTransferHelper.AllocateDevice(aqBytes + 2 * adBytes);
            _kernels.LaunchQuantizeActivationQ8_1(pActQuant, pActQuant + aqBytes, pActQuant + aqBytes + adBytes, pAct, 1, actLength, _stream.Handle);
            _kernels.LaunchMoeFusedDown(downType, pOut, pAct, pLogit, pW, downBase, ids, downStride, rowPtrs, pSd, sharedDownQ8, hidden, inter,
                sharedInter, topk, tokens, experts.Down.Count, _stream.Handle, pActQuant, pActQuant + aqBytes, pActQuant + aqBytes + adBytes);
            GpuTransferHelper.CacheActivation(output, pOut, bytes);
            cached = true;
        }
        finally
        {
            if (!cached) GpuTransferHelper.FreeDevice(pOut);
            GpuTransferHelper.FreeDevice(pAct);
            GpuTransferHelper.FreeDevice(pQuant);
            GpuTransferHelper.FreeDevice(pActQuant);
            GpuTransferHelper.FreeDevice(pLogit);
            GpuTransferHelper.FreeDevice(pScore);
            GpuTransferHelper.FreeDevice(pSd);
            GpuTransferHelper.FreeDevice(pSu);
            GpuTransferHelper.FreeDevice(pSg);
            GpuTransferHelper.FreeDevice(pW);
            GpuTransferHelper.FreeDevice(pX);
        }
    }
}
