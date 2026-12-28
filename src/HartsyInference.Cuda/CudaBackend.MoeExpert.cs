using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda.Profiling;

namespace HartsyInference.Cuda;

// Expert-indexed MoE decode ops: gate/up with the activation fused, down, and the slot combine. The expert id of every routed
// pair is read from device memory, so a layer's routed stage runs from the router output to the combine without a host read
// and inside a captured graph.
public sealed unsafe partial class CudaBackend
{
    /// <inheritdoc />
    public bool SupportsMoeExpertIndexed(DType expertType)
    {
        if (_kernels is null) return false;
        return _kernels.HasMoeExpertKernel(expertType) && _kernels.HasMoeCombineSlots;
    }

    /// <inheritdoc />
    public bool MoeExpertsResident(IReadOnlyList<Tensor> gateExperts, IReadOnlyList<Tensor> upExperts, IReadOnlyList<Tensor> downExperts)
    {
        using OpScope _op = EnterOp();
        return TryResolveExpertGroup(gateExperts, out _, out _) && TryResolveExpertGroup(upExperts, out _, out _)
            && TryResolveExpertGroup(downExperts, out _, out _);
    }

    /// <inheritdoc />
    public void MoeExpertGateUp(Tensor act, Tensor x, IReadOnlyList<Tensor> gateExperts, IReadOnlyList<Tensor> upExperts,
        Tensor topkIdx, int topk, bool gelu)
    {
        using NvtxRange _nvtx = NvtxRange.Push("MoeExpertGateUp");
        using OpScope _op = EnterOp();
        EnsureKernels();
        Tensor g0 = gateExperts[0];
        DType format = g0.DType;
        if (!_kernels!.HasMoeExpertKernel(format) || upExperts[0].DType != format)
            throw new NotSupportedException($"MoeExpertGateUp has no kernel for gate {format} / up {upExperts[0].DType}.");
        int n = (int)g0.Shape[0], k = (int)g0.Shape[1];
        int tokens = (int)(x.ElementCount / k);
        int rows = tokens * topk;
        if (act.ElementCount != (long)rows * n) throw new ArgumentException("act must hold tokens * topk rows of N.", nameof(act));
        if (topkIdx.ElementCount != rows) throw new ArgumentException("topkIdx must hold tokens * topk ids.", nameof(topkIdx));
        if (!TryResolveExpertGroup(gateExperts, out ulong gateBase, out long stride)
            || !TryResolveExpertGroup(upExperts, out ulong upBase, out long upStride) || upStride != stride)
            throw new InvalidOperationException("MoeExpertGateUp needs the gate and up experts resident and contiguous.");

        ulong pX = 0, pIdx = 0, pAct = 0;
        bool cachedAct = false;
        (ulong xq, ulong xd, ulong xs, bool transient) q = default;
        try
        {
            pX = GpuTransferHelper.CopyToDevice(x);
            pIdx = GpuTransferHelper.CopyToDevice(topkIdx);
            nuint actBytes = GpuTransferHelper.ByteSize(act);
            pAct = GpuTransferHelper.AllocateDevice(actBytes);
            q = PrepareActivationQ8(x, pX, tokens, k);
            _kernels.LaunchMoeGateUpId(format, pAct, q.xq, q.xd, q.xs, gateBase, upBase, pIdx, stride, n, k, topk, rows,
                gateExperts.Count, gelu, _stream.Handle);
            GpuTransferHelper.CacheActivation(act, pAct, actBytes);
            cachedAct = true;
        }
        finally
        {
            ReleaseActivationQ8(q);
            if (!cachedAct) GpuTransferHelper.FreeDevice(pAct);
            GpuTransferHelper.FreeDevice(pIdx);
            GpuTransferHelper.FreeDevice(pX);
        }
    }

    /// <inheritdoc />
    public void MoeExpertDown(Tensor slotOut, Tensor act, IReadOnlyList<Tensor> downExperts, Tensor topkIdx, int topk)
    {
        using NvtxRange _nvtx = NvtxRange.Push("MoeExpertDown");
        using OpScope _op = EnterOp();
        EnsureKernels();
        Tensor d0 = downExperts[0];
        DType format = d0.DType;
        if (!_kernels!.HasMoeExpertKernel(format))
            throw new NotSupportedException($"MoeExpertDown has no kernel for {format}.");
        int n = (int)d0.Shape[0], k = (int)d0.Shape[1];
        int rows = (int)(act.ElementCount / k);
        if (slotOut.ElementCount != (long)rows * n) throw new ArgumentException("slotOut must hold one row of N per act row.", nameof(slotOut));
        if (topkIdx.ElementCount != rows) throw new ArgumentException("topkIdx must hold one id per act row.", nameof(topkIdx));
        if (!TryResolveExpertGroup(downExperts, out ulong downBase, out long stride))
            throw new InvalidOperationException("MoeExpertDown needs the down experts resident and contiguous.");

        ulong pAct = 0, pIdx = 0, pOut = 0;
        bool cachedOut = false;
        (ulong xq, ulong xd, ulong xs, bool transient) q = default;
        try
        {
            pAct = GpuTransferHelper.CopyToDevice(act);
            pIdx = GpuTransferHelper.CopyToDevice(topkIdx);
            nuint outBytes = GpuTransferHelper.ByteSize(slotOut);
            pOut = GpuTransferHelper.AllocateDevice(outBytes);
            q = PrepareActivationQ8(act, pAct, rows, k);
            _kernels.LaunchMoeDownId(format, pOut, q.xq, q.xd, q.xs, downBase, pIdx, stride, n, k, rows, downExperts.Count,
                _stream.Handle);
            GpuTransferHelper.CacheActivation(slotOut, pOut, outBytes);
            cachedOut = true;
        }
        finally
        {
            ReleaseActivationQ8(q);
            if (!cachedOut) GpuTransferHelper.FreeDevice(pOut);
            GpuTransferHelper.FreeDevice(pIdx);
            GpuTransferHelper.FreeDevice(pAct);
        }
    }

    /// <inheritdoc />
    public void MoeCombineSlots(Tensor output, Tensor slotOut, Tensor topkWeight, Tensor? shared, Tensor? sharedGateLogit, int topk)
    {
        using NvtxRange _nvtx = NvtxRange.Push("MoeCombineSlots");
        using OpScope _op = EnterOp();
        EnsureKernels();
        RequireMoeKernels();
        int hidden = (int)output.Shape[output.Shape.Rank - 1];
        int tokens = (int)(output.ElementCount / hidden);
        if (slotOut.ElementCount != (long)tokens * topk * hidden)
            throw new ArgumentException("slotOut must hold topk rows of hidden per token.", nameof(slotOut));
        if (topkWeight.ElementCount != (long)tokens * topk) throw new ArgumentException("topkWeight must hold topk weights per token.", nameof(topkWeight));
        ulong pOut = 0, pSlots = 0, pW = 0, pShared = 0, pGate = 0;
        bool cached = false;
        try
        {
            pSlots = GpuTransferHelper.CopyToDevice(slotOut);
            pW = GpuTransferHelper.CopyToDevice(topkWeight);
            if (shared is not null) pShared = GpuTransferHelper.CopyToDevice(shared);
            if (sharedGateLogit is not null) pGate = GpuTransferHelper.CopyToDevice(sharedGateLogit);
            nuint bytes = GpuTransferHelper.ByteSize(output);
            pOut = GpuTransferHelper.AllocateDevice(bytes);
            _kernels!.LaunchMoeCombineSlots(pOut, pSlots, pW, pShared, pGate, tokens, hidden, topk, _stream.Handle);
            GpuTransferHelper.CacheActivation(output, pOut, bytes);
            cached = true;
        }
        finally
        {
            if (!cached) GpuTransferHelper.FreeDevice(pOut);
            GpuTransferHelper.FreeDevice(pSlots);
            GpuTransferHelper.FreeDevice(pW);
            if (pShared != 0) GpuTransferHelper.FreeDevice(pShared);
            if (pGate != 0) GpuTransferHelper.FreeDevice(pGate);
        }
    }

    /// <summary>Resolves a group of per-expert weights to its base device address and per-expert byte stride. The experts must be
    /// resident weights placed back to back (<see cref="IBackend.PreloadWeightGroups"/> does that). The first, second, last and six
    /// evenly spaced members are checked against the stride (a per-call cost independent of the expert count), so a group whose members were re-placed individually is refused rather than read at
    /// a wrong address.</summary>
    private bool TryResolveExpertGroup(IReadOnlyList<Tensor> experts, out ulong baseAddr, out long stride)
    {
        baseAddr = 0;
        stride = 0;
        int count = experts.Count;
        if (count == 0) return false;
        Tensor first = experts[0];
        if (!GpuTransferHelper.IsWeightCached(first)) return false;
        ulong p0 = GpuTransferHelper.CopyToDevice(first);
        if (count == 1)
        {
            baseAddr = p0;
            stride = (long)GpuTransferHelper.ByteSize(first);
            return true;
        }
        Tensor second = experts[1];
        if (!GpuTransferHelper.IsWeightCached(second)) return false;
        ulong p1 = GpuTransferHelper.CopyToDevice(second);
        if (p1 <= p0) return false;
        long step = (long)(p1 - p0);
        if (step < (long)GpuTransferHelper.ByteSize(first)) return false;
        for (int t = 2; t <= 8; t++)
        {
            int i = (int)((long)(count - 1) * t / 8);
            Tensor member = experts[i];
            if (!GpuTransferHelper.IsWeightCached(member)) return false;
            if (GpuTransferHelper.CopyToDevice(member) != p0 + (ulong)(step * i)) return false;
        }
        baseAddr = p0;
        stride = step;
        return true;
    }

    /// <summary>The Q8_1 form (int8 values, per-32 scale and sum) of <paramref name="rows"/> activation rows of length
    /// <paramref name="k"/>: the producer's sidecar when a single row carries one, else quantized into the persistent scratch, or into
    /// transient buffers when the scratch would have to grow while the stream is being captured.</summary>
    private (ulong xq, ulong xd, ulong xs, bool transient) PrepareActivationQ8(Tensor x, ulong pX, int rows, int k)
    {
        if (rows == 1 && GpuTransferHelper.TryGetSidecar(x, k, out ulong scXq, out ulong scXd, out ulong scXs))
            return (scXq, scXd, scXs, false);
        long blocks = (long)rows * (k / 32);
        nuint xqBytes = (nuint)(((long)rows * k + 255) & ~255L);
        nuint xdBytes = (nuint)((blocks * sizeof(float) + 255) & ~255L);
        ulong scratch = EnsureDp4aScratch(xqBytes + 2 * xdBytes);
        bool transient = scratch == 0;
        ulong xq = transient ? GpuTransferHelper.AllocateDevice((nuint)((long)rows * k)) : scratch;
        ulong xd = transient ? GpuTransferHelper.AllocateDevice((nuint)(blocks * sizeof(float))) : scratch + xqBytes;
        ulong xs = transient ? GpuTransferHelper.AllocateDevice((nuint)(blocks * sizeof(float))) : scratch + xqBytes + xdBytes;
        _kernels!.LaunchQuantizeActivationQ8_1(xq, xd, xs, pX, rows, k, _stream.Handle);
        return (xq, xd, xs, transient);
    }

    private static void ReleaseActivationQ8((ulong xq, ulong xd, ulong xs, bool transient) q)
    {
        if (!q.transient) return;
        GpuTransferHelper.FreeDevice(q.xq);
        GpuTransferHelper.FreeDevice(q.xd);
        GpuTransferHelper.FreeDevice(q.xs);
    }

    /// <inheritdoc />
    public bool SupportsMoeExpertsGrouped(DType expertType)
    {
        if (_kernels is null || !_kernels.HasMoePrefillKernels || !_kernels.HasMoeKernels) return false;
        if (!expertType.IsQuantized || !_kernels.GgufDequantTypes.Contains(expertType)) return false;
        // An NVFP4 expert carries its own output scale on its view, which the grouped GEMMs over a stack do not read.
        if (expertType == DType.NVFP4) return false;
        DType gemm = ResolveGemmDtype(DType.F32, expertType);
        return gemm == DType.BF16 || gemm == DType.F16;
    }

    /// <inheritdoc />
    public void MoeExpertsGrouped(Tensor expertOut, Tensor x, Tensor permutedToken, ReadOnlySpan<int> offsets,
        IReadOnlyList<Tensor> gateExperts, IReadOnlyList<Tensor> upExperts, IReadOnlyList<Tensor> downExperts, bool gelu)
    {
        using NvtxRange _nvtx = NvtxRange.Push("MoeExpertsGrouped");
        using OpScope _op = EnterOp();
        EnsureKernels();
        int experts = gateExperts.Count;
        if (offsets.Length != experts + 1) throw new ArgumentException("offsets must hold experts + 1 entries.", nameof(offsets));
        Tensor g0 = gateExperts[0], u0 = upExperts[0], d0 = downExperts[0];
        DType gemmDtype = ResolveGemmDtype(DType.F32, g0.DType);
        if (!SupportsMoeExpertsGrouped(g0.DType) || !SupportsMoeExpertsGrouped(d0.DType) || u0.DType != g0.DType
            || ResolveGemmDtype(DType.F32, d0.DType) != gemmDtype)
            throw new NotSupportedException($"MoeExpertsGrouped has no path for gate {g0.DType} / down {d0.DType}.");
        int inter = (int)g0.Shape[0], hidden = (int)g0.Shape[1];
        int rows = offsets[experts];
        if (expertOut.ElementCount != (long)rows * hidden) throw new ArgumentException("expertOut must hold one row of hidden per routed pair.", nameof(expertOut));
        int maxCount = 0;
        for (int e = 0; e < experts; e++) maxCount = Math.Max(maxCount, offsets[e + 1] - offsets[e]);
        bool bf16 = gemmDtype == DType.BF16;
        int gemmType = CublasApi.DataTypeOf(gemmDtype);
        int elem = gemmDtype.SizeInBytes;

        ulong pX = 0, pPerm = 0, pOut = 0, permX = 0, gateOut = 0, upOut = 0, act = 0, wsGate = 0, wsUp = 0, wsDown = 0;
        bool cachedOut = false;
        try
        {
            pX = GpuTransferHelper.CopyToDevice(x);
            pPerm = GpuTransferHelper.CopyToDevice(permutedToken);
            nuint outBytes = GpuTransferHelper.ByteSize(expertOut);
            pOut = GpuTransferHelper.AllocateDevice(outBytes);
            if (rows > 0)
            {
                permX = GpuTransferHelper.AllocateDevice((nuint)((long)rows * hidden * elem));
                _kernels!.LaunchMoeGatherRows16(permX, pX, pPerm, rows, hidden, bf16, _stream.Handle);

                // The direct route uses none of the cuBLAS routes' buffers, so it runs before they are allocated.
                if (bf16 && TryExpertsGroupedMma(pOut, permX, rows, experts, offsets, hidden, inter, gateExperts, upExperts, downExperts, gelu))
                {
                    GpuTransferHelper.CacheActivation(expertOut, pOut, outBytes);
                    cachedOut = true;
                    return;
                }
                gateOut = GpuTransferHelper.AllocateDevice((nuint)((long)maxCount * inter * sizeof(float)));
                upOut = GpuTransferHelper.AllocateDevice((nuint)((long)maxCount * inter * sizeof(float)));
                act = GpuTransferHelper.AllocateDevice((nuint)((long)maxCount * inter * elem));
                long wsBytes = (long)inter * hidden * elem;
                wsGate = GpuTransferHelper.AllocateDevice((nuint)wsBytes);
                wsUp = GpuTransferHelper.AllocateDevice((nuint)wsBytes);
                wsDown = GpuTransferHelper.AllocateDevice((nuint)wsBytes);

                if (TryExpertsGroupedBatched(pOut, permX, rows, experts, offsets, hidden, inter, gateExperts, upExperts, downExperts,
                        gemmDtype, gelu))
                {
                    GpuTransferHelper.CacheActivation(expertOut, pOut, outBytes);
                    cachedOut = true;
                    return;
                }

                float alpha = 1f, beta = 0f;
                int compute = Compute32F(gemmType);
                for (int e = 0; e < experts; e++)
                {
                    int first = offsets[e], count = offsets[e + 1] - first;
                    if (count == 0) continue;
                    ulong pG = GpuTransferHelper.CopyToDevice(gateExperts[e]);
                    ulong pU = GpuTransferHelper.CopyToDevice(upExperts[e]);
                    ulong pD = GpuTransferHelper.CopyToDevice(downExperts[e]);
                    try
                    {
                        ulong wG = ExpertWeightCast(gateExperts[e], pG, gemmDtype, wsGate);
                        ulong wU = ExpertWeightCast(upExperts[e], pU, gemmDtype, wsUp);
                        ulong wD = ExpertWeightCast(downExperts[e], pD, gemmDtype, wsDown);
                        ulong a = permX + (ulong)((long)first * hidden * elem);
                        // Row-major out[count, n] = a[count, k] x w[n, k]^T is column-major out^T[n, count] = w^T x a^T.
                        CublasApi.cublasGemmEx(_cublasHandle, CublasApi.CUBLAS_OP_T, CublasApi.CUBLAS_OP_N, inter, count, hidden, &alpha,
                            wG, gemmType, hidden, a, gemmType, hidden, &beta, gateOut, CublasApi.CUDA_R_32F, inter, compute,
                            CublasApi.CUBLAS_GEMM_DEFAULT).ThrowOnCublasError();
                        CublasApi.cublasGemmEx(_cublasHandle, CublasApi.CUBLAS_OP_T, CublasApi.CUBLAS_OP_N, inter, count, hidden, &alpha,
                            wU, gemmType, hidden, a, gemmType, hidden, &beta, upOut, CublasApi.CUDA_R_32F, inter, compute,
                            CublasApi.CUBLAS_GEMM_DEFAULT).ThrowOnCublasError();
                        _kernels.LaunchMoeActMul16(act, gateOut, upOut, (long)count * inter, gelu, bf16, _stream.Handle);
                        ulong dst = pOut + (ulong)((long)first * hidden * sizeof(float));
                        CublasApi.cublasGemmEx(_cublasHandle, CublasApi.CUBLAS_OP_T, CublasApi.CUBLAS_OP_N, hidden, count, inter, &alpha,
                            wD, gemmType, inter, act, gemmType, inter, &beta, dst, CublasApi.CUDA_R_32F, hidden, compute,
                            CublasApi.CUBLAS_GEMM_DEFAULT).ThrowOnCublasError();
                    }
                    finally
                    {
                        GpuTransferHelper.FreeDevice(pG);
                        GpuTransferHelper.FreeDevice(pU);
                        GpuTransferHelper.FreeDevice(pD);
                    }
                }
            }
            GpuTransferHelper.CacheActivation(expertOut, pOut, outBytes);
            cachedOut = true;
        }
        finally
        {
            if (!cachedOut) GpuTransferHelper.FreeDevice(pOut);
            foreach (ulong p in new[] { permX, gateOut, upOut, act, wsGate, wsUp, wsDown })
                if (p != 0) GpuTransferHelper.FreeDevice(p);
            GpuTransferHelper.FreeDevice(pPerm);
            GpuTransferHelper.FreeDevice(pX);
        }
    }

    /// <summary>The 16-bit form of an expert weight for the GEMM: the cached cast when one exists, a newly cached one while free
    /// memory stays above the quantized-weight headroom (the budget gate <c>Linear</c> applies), else a transient cast into
    /// <paramref name="workspace"/>.</summary>
    private ulong ExpertWeightCast(Tensor weight, ulong deviceWeight, DType gemmDtype, ulong workspace)
    {
        if (CacheWeightCasts && GpuTransferHelper.IsWeightCached(weight))
        {
            if (GpuTransferHelper.TryGetWeightCast(weight, gemmDtype, out ulong cached)) return cached;
            nuint castBytes = (nuint)(weight.ElementCount * gemmDtype.SizeInBytes);
            (long freeBytes, long totalBytes) = CudaMemory.GetMemInfo();
            long headroom = Math.Max(4L << 30, totalBytes / 3);
            if (freeBytes <= 0 || freeBytes - (long)castBytes >= headroom)
            {
                ulong cast = GpuTransferHelper.AllocateDevice(castBytes);
                CastOnGpu(cast, deviceWeight, weight.DType, gemmDtype, weight.ElementCount);
                GpuTransferHelper.CacheWeightCast(weight, gemmDtype, cast, castBytes);
                return cast;
            }
        }
        CastOnGpu(workspace, deviceWeight, weight.DType, gemmDtype, weight.ElementCount);
        return workspace;
    }

    /// <inheritdoc />
    public void MoeCombinePairs(Tensor output, Tensor expertOut, Tensor pairSlot, Tensor topkWeight, Tensor? shared,
        Tensor? sharedGateLogit, int topk)
    {
        using NvtxRange _nvtx = NvtxRange.Push("MoeCombinePairs");
        using OpScope _op = EnterOp();
        EnsureKernels();
        int hidden = (int)output.Shape[output.Shape.Rank - 1];
        int tokens = (int)(output.ElementCount / hidden);
        int expertRows = (int)(expertOut.ElementCount / hidden);
        ulong pOut = 0, pExp = 0, pSlot = 0, pW = 0, pShared = 0, pGate = 0;
        bool cached = false;
        try
        {
            pExp = GpuTransferHelper.CopyToDevice(expertOut);
            pSlot = GpuTransferHelper.CopyToDevice(pairSlot);
            pW = GpuTransferHelper.CopyToDevice(topkWeight);
            if (shared is not null) pShared = GpuTransferHelper.CopyToDevice(shared);
            if (sharedGateLogit is not null) pGate = GpuTransferHelper.CopyToDevice(sharedGateLogit);
            nuint bytes = GpuTransferHelper.ByteSize(output);
            pOut = GpuTransferHelper.AllocateDevice(bytes);
            _kernels!.LaunchMoeCombinePairs(pOut, pExp, pSlot, pW, pShared, pGate, tokens, hidden, topk, expertRows, _stream.Handle);
            GpuTransferHelper.CacheActivation(output, pOut, bytes);
            cached = true;
        }
        finally
        {
            if (!cached) GpuTransferHelper.FreeDevice(pOut);
            GpuTransferHelper.FreeDevice(pExp);
            GpuTransferHelper.FreeDevice(pSlot);
            GpuTransferHelper.FreeDevice(pW);
            if (pShared != 0) GpuTransferHelper.FreeDevice(pShared);
            if (pGate != 0) GpuTransferHelper.FreeDevice(pGate);
        }
    }

    private bool _groupedGemmBroken;

    /// <summary>True for the errors that mean "this cuBLAS cannot run the grouped call" (unsupported, invalid for these types, wrong
    /// architecture) or a kernel module that is absent; allocation and execution failures are not refusals.</summary>
    private static bool IsGroupedGemmRefusal(Exception ex) =>
        ex is NotSupportedException or InvalidOperationException
        || (ex is CudaException ce && ce.Message.StartsWith("CUBLAS_STATUS_", StringComparison.Ordinal)
            && (ce.Message.Contains("NOT_SUPPORTED") || ce.Message.Contains("INVALID_VALUE") || ce.Message.Contains("ARCH_MISMATCH")));

    /// <summary>The expert GEMMs of a large batch read straight from the resident quantized stacks (moe_grouped_mma.ptx): the rows are cut
    /// into tiles of at most <see cref="CudaKernels.MoeGroupedTileRows"/> rows of one expert, gate and up run as one launch with the activation
    /// fused (BF16 product), and down writes the F32 expert-major rows. No weight is expanded in global memory. Returns false, with nothing
    /// launched, when the knob is off, a projection's type or a size has no kernel, or the experts are not resident stacks.</summary>
    private bool TryExpertsGroupedMma(ulong pOut, ulong permX, int rows, int experts, ReadOnlySpan<int> offsets, int hidden, int inter,
        IReadOnlyList<Tensor> gateExperts, IReadOnlyList<Tensor> upExperts, IReadOnlyList<Tensor> downExperts, bool gelu)
    {
        if (!EngineKnobs.MoeGroupedMma.Value) return false;
        bool taken = TryExpertsGroupedMmaRoute(pOut, permX, rows, experts, offsets, hidden, inter, gateExperts, upExperts, downExperts, gelu);
        if (taken) GroupedMmaCalls++;
        else GroupedMmaDeclines++;
        return taken;
    }

    /// <summary>Grouped expert calls the direct quantized route (<see cref="TryExpertsGroupedMma"/>) ran; tests assert the route with it.</summary>
    public long GroupedMmaCalls { get; private set; }

    /// <summary>Grouped expert calls with <c>numerics.moeGroupedMma</c> on that the direct route declined (a type, size, alignment or residency
    /// it has no kernel for), so the cuBLAS route ran them.</summary>
    public long GroupedMmaDeclines { get; private set; }

    private bool TryExpertsGroupedMmaRoute(ulong pOut, ulong permX, int rows, int experts, ReadOnlySpan<int> offsets, int hidden, int inter,
        IReadOnlyList<Tensor> gateExperts, IReadOnlyList<Tensor> upExperts, IReadOnlyList<Tensor> downExperts, bool gelu)
    {
        DType gateType = gateExperts[0].DType, downType = downExperts[0].DType;
        if (upExperts[0].DType != gateType || !_kernels!.HasMoeGroupedMma(gateType) || !_kernels.HasMoeGroupedMma(downType)) return false;
        if (hidden % CudaKernels.MoeGroupedTileColumns != 0 || inter % CudaKernels.MoeGroupedTileColumns != 0
            || hidden % CudaKernels.MoeGroupedTileDepth != 0 || inter % CudaKernels.MoeGroupedTileDepth != 0
            || hidden % gateType.BlockElementCount != 0 || inter % downType.BlockElementCount != 0) return false;
        int tileRows = CudaKernels.MoeGroupedTileRows, tileCount = 0, active = 0;
        for (int e = 0; e < experts; e++)
        {
            int count = offsets[e + 1] - offsets[e];
            tileCount += (count + tileRows - 1) / tileRows;
            if (count > 0) active++;
        }
        // Few experts with many rows each (Mixtral) stay on the dense per-expert GEMMs; the grid's second axis holds the tiles.
        if (tileCount > 0 && (rows >= DenseExpertRows * (long)active || tileCount > ushort.MaxValue)) return false;
        long gateRowBytes = (long)hidden / gateType.BlockElementCount * gateType.BlockByteSize;
        long downRowBytes = (long)inter / downType.BlockElementCount * downType.BlockByteSize;
        ulong gBase = 0, uBase = 0, dBase = 0;
        long gStride = 0, dStride = 0;
        bool stacked = TryResolveExpertGroup(gateExperts, out gBase, out gStride) && TryResolveExpertGroup(upExperts, out uBase, out long uStride)
            && TryResolveExpertGroup(downExperts, out dBase, out dStride) && uStride == gStride;
        // Q4_K and Q5_K shares are read 16 bytes at a time, so every expert's rows must start 16-byte aligned.
        if (stacked && (!MmaAligned(gateType, gBase, gStride, gateRowBytes) || !MmaAligned(gateType, uBase, gStride, gateRowBytes)
            || !MmaAligned(downType, dBase, dStride, downRowBytes))) return false;
        // Experts that are not one stack (an offload cache's copies and the misses uploaded for this call) are read through a device table of
        // each active expert's three addresses; every one must already be on the device, since this route never uploads.
        ulong[]? table = stacked ? null
            : ExpertAddressTable(offsets, gateExperts, upExperts, downExperts, gateType, downType, gateRowBytes, downRowBytes);
        if (!stacked && table is null) return false;
        if (tileCount == 0) return true;
        int[] tiles = new int[4 * tileCount];
        int at = 0;
        for (int e = 0; e < experts; e++)
        {
            for (int first = offsets[e]; first < offsets[e + 1]; first += tileRows)
            {
                tiles[at++] = e;
                tiles[at++] = first;
                tiles[at++] = Math.Min(tileRows, offsets[e + 1] - first);
                tiles[at++] = 0;
            }
        }
        ulong pTiles = 0, act = 0, pTable = 0;
        try
        {
            pTiles = GpuTransferHelper.AllocateDevice((nuint)(tiles.Length * sizeof(int)));
            fixed (int* tp = tiles) CudaMemory.CopyHostToDeviceAsync(pTiles, tp, (nuint)(tiles.Length * sizeof(int)), _stream.Handle);
            act = GpuTransferHelper.AllocateDevice((nuint)((long)rows * inter * sizeof(ushort)));
            if (table is null)
            {
                _kernels.LaunchMoeGroupedGateUp(gateType, act, permX, gBase, uBase, gStride, gateRowBytes, pTiles, tileCount, inter, hidden, gelu,
                    _stream.Handle);
                _kernels.LaunchMoeGroupedDown(downType, pOut, act, dBase, dStride, downRowBytes, pTiles, tileCount, hidden, inter, _stream.Handle);
                return true;
            }
            nuint tableBytes = (nuint)(table.Length * sizeof(ulong));
            pTable = GpuTransferHelper.AllocateDevice(tableBytes);
            fixed (ulong* host = table) CudaMemory.CopyHostToDeviceAsync(pTable, host, tableBytes, _stream.Handle);
            _kernels.LaunchMoeGroupedGateUpTable(gateType, act, permX, pTable, gateRowBytes, pTiles, tileCount, inter, hidden, gelu, _stream.Handle);
            _kernels.LaunchMoeGroupedDownTable(downType, pOut, act, pTable, downRowBytes, pTiles, tileCount, hidden, inter, _stream.Handle);
            GroupedTableCalls++;
            return true;
        }
        finally
        {
            if (pTable != 0) GpuTransferHelper.FreeDevice(pTable);
            if (act != 0) GpuTransferHelper.FreeDevice(act);
            if (pTiles != 0) GpuTransferHelper.FreeDevice(pTiles);
        }
    }

    /// <summary>Grouped expert calls that read the experts through an address table (not one resident stack); tests count them.</summary>
    public long GroupedTableCalls { get; private set; }

    /// <summary>The gate, up and down device addresses of every expert with rows in <paramref name="offsets"/> (<c>[3e]</c>, <c>[3e + 1]</c>,
    /// <c>[3e + 2]</c>; zero for experts with none), or null when the table kernels are absent, an active expert's weight is not on the
    /// device, or a Q4_K/Q5_K matrix is not 16-byte aligned.</summary>
    private ulong[]? ExpertAddressTable(ReadOnlySpan<int> offsets, IReadOnlyList<Tensor> gateExperts, IReadOnlyList<Tensor> upExperts,
        IReadOnlyList<Tensor> downExperts, DType gateType, DType downType, long gateRowBytes, long downRowBytes)
    {
        if (!_kernels!.HasMoeGroupedMmaTable(gateType) || !_kernels.HasMoeGroupedMmaTable(downType)) return null;
        int experts = gateExperts.Count;
        ulong[] table = new ulong[3 * experts];
        for (int e = 0; e < experts; e++)
        {
            if (offsets[e + 1] == offsets[e]) continue;
            Tensor g = gateExperts[e], u = upExperts[e], d = downExperts[e];
            if (g.DType != gateType || u.DType != gateType || d.DType != downType) return null;
            if (!GpuTransferHelper.IsWeightCached(g) || !GpuTransferHelper.IsWeightCached(u) || !GpuTransferHelper.IsWeightCached(d)) return null;
            ulong pg = GpuTransferHelper.CopyToDevice(g), pu = GpuTransferHelper.CopyToDevice(u), pd = GpuTransferHelper.CopyToDevice(d);
            if (!MmaAligned(gateType, pg, 0, gateRowBytes) || !MmaAligned(gateType, pu, 0, gateRowBytes)
                || !MmaAligned(downType, pd, 0, downRowBytes))
                return null;
            table[3 * e] = pg;
            table[3 * e + 1] = pu;
            table[3 * e + 2] = pd;
        }
        return table;
    }

    /// <summary>True when moe_grouped_mma may read a stack of <paramref name="type"/> at <paramref name="basePtr"/>: Q4_K and Q5_K rows (16-byte
    /// loads) start on 16-byte boundaries in every expert; the other types read two bytes at a time.</summary>
    private static bool MmaAligned(DType type, ulong basePtr, long stride, long rowBytes) =>
        type != DType.Q4_K && type != DType.Q5_K || basePtr % 16 == 0 && stride % 16 == 0 && rowBytes % 16 == 0;

    /// <summary>Average rows per active expert from which a dense GEMM per expert beats cuBLAS's grouped kernel (Mixtral: ~1000 rows per expert; Qwen3-30B-A3B: ~60).</summary>
    private const int DenseExpertRows = 384;

    /// <summary>The expert GEMMs of a large batch as grouped cuBLAS calls: the layer's expert stack is dequantized once per projection
    /// (a stacked group is one flat run of quant blocks), then each batch of experts takes one grouped call for gate, one for up and one for
    /// down instead of a GEMM per expert and projection. Returns false, with nothing launched, when the experts are not a resident stack,
    /// too few are active to pay for dequantizing them all, memory is short, or cuBLAS refused the grouped call earlier.</summary>
    private unsafe bool TryExpertsGroupedBatched(ulong pOut, ulong permX, int rows, int experts, ReadOnlySpan<int> offsets, int hidden, int inter,
        IReadOnlyList<Tensor> gateExperts, IReadOnlyList<Tensor> upExperts, IReadOnlyList<Tensor> downExperts, DType gemmDtype, bool gelu)
    {
        if (_groupedGemmBroken || !EngineKnobs.MoeGroupedGemm.Value) return false;
        int active = 0, maxCount = 0;
        for (int e = 0; e < experts; e++)
        {
            int c = offsets[e + 1] - offsets[e];
            if (c > 0) active++;
            maxCount = Math.Max(maxCount, c);
        }
        if (active < Math.Max(8, experts / 4)) return false;
        if (!TryResolveExpertGroup(gateExperts, out ulong gBase, out long gStride)
            || !TryResolveExpertGroup(upExperts, out ulong uBase, out long uStride)
            || !TryResolveExpertGroup(downExperts, out ulong dBase, out long dStride)) return false;

        int elem = gemmDtype.SizeInBytes;
        bool bf16 = gemmDtype == DType.BF16;
        long matElems = (long)inter * hidden;
        long matBytes = matElems * elem;
        long stackBytes = matBytes * experts;
        if (matElems * experts > int.MaxValue) return false;   // the dequant launch counts elements in an int
        int rowBudget = Math.Max(maxCount, 16384);
        long tempBytes = (long)rowBudget * (3L * inter + hidden) * elem;
        // A dequantized stack is cached on the layer's first expert (and released with those weights) while free memory stays above the
        // headroom a quantized weight cast keeps; otherwise it is dequantized into a buffer freed after the call.
        DType marker = StackCastMarker(gemmDtype);
        ulong wsGate = 0, wsUp = 0, wsDown = 0, gateOut = 0, upOut = 0, act = 0, downTmp = 0, ptrDev = 0;
        bool haveGate = GpuTransferHelper.TryGetWeightCast(gateExperts[0], marker, out wsGate);
        bool haveUp = GpuTransferHelper.TryGetWeightCast(upExperts[0], marker, out wsUp);
        bool haveDown = GpuTransferHelper.TryGetWeightCast(downExperts[0], marker, out wsDown);
        int missing = (haveGate ? 0 : 1) + (haveUp ? 0 : 1) + (haveDown ? 0 : 1);
        (long freeBytes, long totalBytes) = CudaMemory.GetMemInfo();
        long headroom = Math.Max(4L << 30, totalBytes / 3);
        bool cacheStacks = CacheWeightCasts && missing > 0 && freeBytes > 0 && freeBytes - missing * stackBytes - tempBytes >= headroom;
        // A planner may deliberately leave room for individual slices only. Physical free memory
        // can greatly exceed the request limit, even though the same experts fit one at a time.
        long scratch = checked(tempBytes + 9L * experts * sizeof(ulong) + (cacheStacks ? 0 : missing * stackBytes));
        if (scratch > GroupedExpertScratchLimitBytes) return false;
        if (!cacheStacks && freeBytes > 0 && freeBytes < missing * stackBytes + tempBytes + (2L << 30)) return false;
        bool ownGate = false, ownUp = false, ownDown = false;   // buffers this call must free (not cached)
        try
        {
            ulong Stack(Tensor first, ulong basePtr, ref ulong have, bool already, ref bool own)
            {
                if (already) return have;
                ulong ws = GpuTransferHelper.AllocateDevice((nuint)stackBytes);
                try
                {
                    // The stacks are flat runs of quant blocks: one dequant launch per projection covers every expert.
                    CastOnGpu(ws, basePtr, first.DType, gemmDtype, matElems * experts);
                }
                catch
                {
                    GpuTransferHelper.FreeDevice(ws);
                    throw;
                }
                if (cacheStacks) GpuTransferHelper.CacheWeightCast(first, marker, ws, (nuint)stackBytes);
                else own = true;
                return ws;
            }
            wsGate = Stack(gateExperts[0], gBase, ref wsGate, haveGate, ref ownGate);
            wsUp = Stack(upExperts[0], uBase, ref wsUp, haveUp, ref ownUp);
            wsDown = Stack(downExperts[0], dBase, ref wsDown, haveDown, ref ownDown);
            // The grouped call writes 16-bit outputs only (cuBLAS refuses 16-bit operands with an F32 result), so gate, up and the down
            // result are 16-bit here and the down rows are widened to the F32 expert-major buffer after each batch.
            gateOut = GpuTransferHelper.AllocateDevice((nuint)((long)rowBudget * inter * elem));
            upOut = GpuTransferHelper.AllocateDevice((nuint)((long)rowBudget * inter * elem));
            act = GpuTransferHelper.AllocateDevice((nuint)((long)rowBudget * inter * elem));
            downTmp = GpuTransferHelper.AllocateDevice((nuint)((long)rowBudget * hidden * elem));

            int gemmType = CublasApi.DataTypeOf(gemmDtype);
            int compute = Compute32F(gemmType);
            bool denseExperts = rows >= DenseExpertRows * (long)active;
            ulong[] hostPtrs = new ulong[9 * experts];
            int[] opT = new int[experts], opN = new int[experts], mArr = new int[experts], nGate = new int[experts], kGate = new int[experts],
                nDown = new int[experts], kDown = new int[experts], ldK = new int[experts], ldInter = new int[experts], ldH = new int[experts], ones = new int[experts];
            float[] alphas = new float[experts], betas = new float[experts];
            ptrDev = GpuTransferHelper.AllocateDevice((nuint)(hostPtrs.Length * sizeof(ulong)));

            int batchFirst = 0;
            while (batchFirst < experts)
            {
                // A batch is the next run of experts whose rows fit the temp budget (an expert is never split).
                int batchRowStart = offsets[batchFirst], batchEnd = batchFirst, group = 0;
                while (batchEnd < experts && (offsets[batchEnd + 1] - batchRowStart <= rowBudget || group == 0))
                {
                    if (offsets[batchEnd + 1] > offsets[batchEnd]) group++;
                    batchEnd++;
                }
                if (group == 0) { batchFirst = batchEnd; continue; }

                int gi = 0;
                for (int e = batchFirst; e < batchEnd; e++)
                {
                    int c = offsets[e + 1] - offsets[e];
                    if (c == 0) continue;
                    long local = offsets[e] - batchRowStart;
                    ulong x = permX + (ulong)((long)offsets[e] * hidden * elem);
                    // gate: A = gate weight, B = activations, C = gate output
                    hostPtrs[0 * group + gi] = wsGate + (ulong)(e * matBytes);
                    hostPtrs[1 * group + gi] = x;
                    hostPtrs[2 * group + gi] = gateOut + (ulong)(local * inter * elem);
                    // up
                    hostPtrs[3 * group + gi] = wsUp + (ulong)(e * matBytes);
                    hostPtrs[4 * group + gi] = x;
                    hostPtrs[5 * group + gi] = upOut + (ulong)(local * inter * elem);
                    // down: B = the activated product, C = this expert's rows of the expert-major output
                    hostPtrs[6 * group + gi] = wsDown + (ulong)(e * matBytes);
                    hostPtrs[7 * group + gi] = act + (ulong)(local * inter * elem);
                    hostPtrs[8 * group + gi] = downTmp + (ulong)(local * hidden * elem);
                    opT[gi] = CublasApi.CUBLAS_OP_T; opN[gi] = CublasApi.CUBLAS_OP_N;
                    mArr[gi] = c; nGate[gi] = inter; kGate[gi] = hidden; nDown[gi] = hidden; kDown[gi] = inter;
                    ldK[gi] = hidden; ldInter[gi] = inter; ldH[gi] = hidden; ones[gi] = 1; alphas[gi] = 1f; betas[gi] = 0f;
                    gi++;
                }
                fixed (ulong* hp = hostPtrs)
                    CudaMemory.CopyHostToDeviceAsync(ptrDev, hp, (nuint)(9 * group * sizeof(ulong)), _stream.Handle);
                ulong At(int slot) => ptrDev + (ulong)(slot * group * sizeof(ulong));
                int batchRows = offsets[batchEnd] - batchRowStart;

                if (denseExperts)
                {
                    // Few, large experts: a dense GEMM per expert reaches far more of the tensor-core peak than the grouped kernel does.
                    float one = 1f, zero = 0f;
                    for (int e = batchFirst; e < batchEnd; e++)
                    {
                        int c = offsets[e + 1] - offsets[e];
                        if (c == 0) continue;
                        long local = offsets[e] - batchRowStart;
                        ulong x = permX + (ulong)((long)offsets[e] * hidden * elem);
                        CublasApi.cublasGemmEx(_cublasHandle, CublasApi.CUBLAS_OP_T, CublasApi.CUBLAS_OP_N, inter, c, hidden, &one,
                            wsGate + (ulong)(e * matBytes), gemmType, hidden, x, gemmType, hidden, &zero,
                            gateOut + (ulong)(local * inter * elem), gemmType, inter, compute, CublasApi.CUBLAS_GEMM_DEFAULT).ThrowOnCublasError();
                        CublasApi.cublasGemmEx(_cublasHandle, CublasApi.CUBLAS_OP_T, CublasApi.CUBLAS_OP_N, inter, c, hidden, &one,
                            wsUp + (ulong)(e * matBytes), gemmType, hidden, x, gemmType, hidden, &zero,
                            upOut + (ulong)(local * inter * elem), gemmType, inter, compute, CublasApi.CUBLAS_GEMM_DEFAULT).ThrowOnCublasError();
                    }
                    _kernels!.LaunchMoeActMul16x16(act, gateOut, upOut, (long)batchRows * inter, gelu, bf16, _stream.Handle);
                    for (int e = batchFirst; e < batchEnd; e++)
                    {
                        int c = offsets[e + 1] - offsets[e];
                        if (c == 0) continue;
                        long local = offsets[e] - batchRowStart;
                        CublasApi.cublasGemmEx(_cublasHandle, CublasApi.CUBLAS_OP_T, CublasApi.CUBLAS_OP_N, hidden, c, inter, &one,
                            wsDown + (ulong)(e * matBytes), gemmType, inter, act + (ulong)(local * inter * elem), gemmType, inter, &zero,
                            downTmp + (ulong)(local * hidden * elem), gemmType, hidden, compute, CublasApi.CUBLAS_GEMM_DEFAULT).ThrowOnCublasError();
                    }
                    CastOnGpu(pOut + (ulong)((long)batchRowStart * hidden * sizeof(float)), downTmp, gemmDtype, DType.F32, batchRows * hidden);
                    batchFirst = batchEnd;
                    continue;
                }

                fixed (int* pT = opT, pN = opN, pM = mArr, pNg = nGate, pKg = kGate, pNd = nDown, pKd = kDown, pLk = ldK, pLi = ldInter, pLh = ldH, pOne = ones)
                fixed (float* pA = alphas, pB = betas)
                {
                    // Row-major out[m, n] = x[m, k] . w[n, k]^T is column-major out^T[n, m] = w^T . x^T, as in the per-expert call.
                    CublasApi.cublasGemmGroupedBatchedEx(_cublasHandle, pT, pN, pNg, pM, pKg, pA, At(0), gemmType, pLk, At(1), gemmType, pLk, pB,
                        At(2), gemmType, pLi, group, pOne, compute).ThrowOnCublasError();
                    CublasApi.cublasGemmGroupedBatchedEx(_cublasHandle, pT, pN, pNg, pM, pKg, pA, At(3), gemmType, pLk, At(4), gemmType, pLk, pB,
                        At(5), gemmType, pLi, group, pOne, compute).ThrowOnCublasError();
                    _kernels!.LaunchMoeActMul16x16(act, gateOut, upOut, (long)batchRows * inter, gelu, bf16, _stream.Handle);
                    CublasApi.cublasGemmGroupedBatchedEx(_cublasHandle, pT, pN, pNd, pM, pKd, pA, At(6), gemmType, pLi, At(7), gemmType, pLi, pB,
                        At(8), gemmType, pLh, group, pOne, compute).ThrowOnCublasError();
                    CastOnGpu(pOut + (ulong)((long)batchRowStart * hidden * sizeof(float)), downTmp, gemmDtype, DType.F32, batchRows * hidden);
                }
                batchFirst = batchEnd;
            }
            return true;
        }
        catch (Exception ex) when (IsGroupedGemmRefusal(ex))
        {
            // Refused (older cuBLAS, or a type combination without a grouped kernel): remember it and let the per-expert path run.
            // Any other failure (an allocation, a launch, a sticky CUDA error) is not a refusal and propagates.
            _groupedGemmBroken = true;
            HartsyInference.Core.Logging.Logs.Warning($"[Cuda] grouped expert GEMM unavailable ({ex.Message}); using one GEMM per expert.");
            return false;
        }
        finally
        {
            foreach (ulong p in new[] { gateOut, upOut, act, downTmp, ptrDev })
                if (p != 0) GpuTransferHelper.FreeDevice(p);
            if (ownGate && wsGate != 0) GpuTransferHelper.FreeDevice(wsGate);
            if (ownUp && wsUp != 0) GpuTransferHelper.FreeDevice(wsUp);
            if (ownDown && wsDown != 0) GpuTransferHelper.FreeDevice(wsDown);
        }
    }

    /// <summary>Cache key type for a dequantized expert stack: distinct from every dtype a single weight is cast to, so a stack and the
    /// per-expert cast of the same first expert never alias.</summary>
    private static DType StackCastMarker(DType gemmDtype) => new("MoeStack." + gemmDtype.Name, gemmDtype.SizeInBytes, false);
}
