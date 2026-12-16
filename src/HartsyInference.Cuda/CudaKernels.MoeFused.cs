using HartsyInference.Core.Tensors;

namespace HartsyInference.Cuda;

// Fused MoE decode kernels (Kernels/moe/moe_fused_*.cu): the routed experts and the shared expert of a small batch in two launches, the
// expert ids read from device memory. The backend passes the activation quantized once for the call (xq/actQ); with 0 there, each block
// quantizes its rows in shared memory instead, which the kernels keep as an A/B seam.
public sealed partial class CudaKernels
{
    /// <summary>Warps per block of both fused kernels: each block reads its token's quantized activation once for this many output rows.</summary>
    internal const int MoeFusedWarps = 16;

    private CudaModule? _moeFusedQ4kModule, _moeFusedQ5kModule, _moeFusedQ6kModule, _moeFusedQ8_0Module;
    private nint _moeFusedGateUpQ5k, _moeFusedDownQ5k;
    private nint _moeFusedGateUpQ4k, _moeFusedDownQ4k, _moeFusedGateUpQ6k, _moeFusedDownQ6k, _moeFusedGateUpQ8_0, _moeFusedDownQ8_0;

    /// <summary>True when the fused gate/up and down kernels exist for routed experts stored as <paramref name="dtype"/>.</summary>
    public bool HasMoeFusedKernel(DType dtype) => FusedGateUp(dtype) != 0 && FusedDown(dtype) != 0;

    private void LoadMoeFusedKernels()
    {
        string q4k = Ptx("moe_fused_q4k");
        if (CanLoad(q4k))
        {
            _moeFusedQ4kModule = LoadOwnedModule(q4k);
            _moeFusedGateUpQ4k = _moeFusedQ4kModule.GetFunction("moe_fused_gateup_q4k");
            _moeFusedDownQ4k = _moeFusedQ4kModule.GetFunction("moe_fused_down_q4k");
        }
        string q5k = Ptx("moe_fused_q5k");
        if (CanLoad(q5k))
        {
            _moeFusedQ5kModule = LoadOwnedModule(q5k);
            _moeFusedGateUpQ5k = _moeFusedQ5kModule.GetFunction("moe_fused_gateup_q5k");
            _moeFusedDownQ5k = _moeFusedQ5kModule.GetFunction("moe_fused_down_q5k");
        }
        string q6k = Ptx("moe_fused_q6k");
        if (CanLoad(q6k))
        {
            _moeFusedQ6kModule = LoadOwnedModule(q6k);
            _moeFusedGateUpQ6k = _moeFusedQ6kModule.GetFunction("moe_fused_gateup_q6k");
            _moeFusedDownQ6k = _moeFusedQ6kModule.GetFunction("moe_fused_down_q6k");
        }
        string q8 = Ptx("moe_fused_q8_0");
        if (CanLoad(q8))
        {
            _moeFusedQ8_0Module = LoadOwnedModule(q8);
            _moeFusedGateUpQ8_0 = _moeFusedQ8_0Module.GetFunction("moe_fused_gateup_q8_0");
            _moeFusedDownQ8_0 = _moeFusedQ8_0Module.GetFunction("moe_fused_down_q8_0");
        }
    }

    private nint FusedGateUp(DType dtype) =>
        dtype == DType.Q4_K ? _moeFusedGateUpQ4k : dtype == DType.Q5_K ? _moeFusedGateUpQ5k : dtype == DType.Q6_K ? _moeFusedGateUpQ6k : dtype == DType.Q8_0 ? _moeFusedGateUpQ8_0 : 0;

    private nint FusedDown(DType dtype) =>
        dtype == DType.Q4_K ? _moeFusedDownQ4k : dtype == DType.Q5_K ? _moeFusedDownQ5k : dtype == DType.Q6_K ? _moeFusedDownQ6k : dtype == DType.Q8_0 ? _moeFusedDownQ8_0 : 0;

    /// <summary>Dynamic shared memory of a fused kernel that quantizes <paramref name="length"/> activation values to Q8_1 itself (no
    /// pre-quantized rows passed); 0 is taken when they are passed.</summary>
    internal static int MoeFusedSharedBytes(int length) => ((length + 15) & ~15) + 2 * (length / 32) * sizeof(float);

    /// <summary>Gate and up of every routed (token, slot) row and of each token's shared row, with the activation, plus each token's
    /// shared-gate logit. <paramref name="sharedQ8"/> says the shared projections are Q8_0 rather than <paramref name="format"/>; 0 pointers
    /// mean no shared expert or no shared gate.</summary>
    /// <param name="rowPtrs">0 for a resident stack (<paramref name="gateW"/> + id * <paramref name="expertStride"/>); else a device table of
    /// 3 * tokens * topk row pointers (gate rows, then up, then down), 0 for a pair that runs elsewhere.</param>
    public unsafe void LaunchMoeFusedGateUp(DType format, ulong act, ulong gateLogit, ulong x, ulong gateW, ulong upW, ulong ids, long expertStride,
        ulong rowPtrs, ulong sharedGateW, ulong sharedUpW, ulong sharedGateScoreW, bool sharedQ8, int n, int sharedN, int k, int topk, int tokens, int numExperts,
        bool gelu, nint stream, ulong xq = 0, ulong xd = 0, ulong xs = 0)
    {
        nint fn = FusedGateUp(format);
        if (fn == 0) throw new InvalidOperationException($"moe_fused kernels for {format} are not present in the Ptx folder.");
        if (format == DType.Q4_K) RequireQ4kGemvAlignment(gateW | upW, 0);
        ulong aA = act, glA = gateLogit, xA = x, gA = gateW, uA = upW, iA = ids, rpA = rowPtrs, sgA = sharedGateW, suA = sharedUpW, ssA = sharedGateScoreW;
        long strideA = expertStride;
        int fmtA = sharedQ8 ? 1 : 0, nA = n, nsA = sharedN, kA = k, tA = topk, tokA = tokens, eA = numExperts, geluA = gelu ? 1 : 0;
        ulong xqA = xq, xdA = xd, xsA = xs;
        void** a = stackalloc void*[22];
        a[0] = &aA; a[1] = &glA; a[2] = &xA; a[3] = &gA; a[4] = &uA; a[5] = &iA; a[6] = &strideA; a[7] = &rpA; a[8] = &sgA; a[9] = &suA;
        a[10] = &ssA; a[11] = &fmtA; a[12] = &nA; a[13] = &nsA; a[14] = &kA; a[15] = &tA; a[16] = &tokA; a[17] = &eA; a[18] = &geluA;
        a[19] = &xqA; a[20] = &xdA; a[21] = &xsA;
        int rows = tokens * (topk + (sharedUpW != 0 ? 1 : 0));
        uint gridX = (uint)((Math.Max(n, sharedN) + MoeFusedWarps - 1) / MoeFusedWarps);
        uint smemBytes = xq != 0 ? 0u : (uint)MoeFusedSharedBytes(k);
        CudaDriverApi.cuLaunchKernel(fn, gridX, (uint)rows, 1, 32, MoeFusedWarps, 1, smemBytes, stream, (nint)a, 0).ThrowOnError();
    }

    /// <summary>Down of every routed row and the shared row, summed per token as <c>sigmoid(gateLogit) * shared + sum_j w_j * routed_j</c>.</summary>
    public unsafe void LaunchMoeFusedDown(DType format, ulong output, ulong act, ulong gateLogit, ulong topkWeight, ulong downW, ulong ids,
        long expertStride, ulong rowPtrs, ulong sharedDownW, bool sharedQ8, int hidden, int n, int sharedN, int topk, int tokens,
            int numExperts, nint stream,
        ulong actQ = 0, ulong actD = 0, ulong actS = 0)
    {
        nint fn = FusedDown(format);
        if (fn == 0) throw new InvalidOperationException($"moe_fused kernels for {format} are not present in the Ptx folder.");
        if (format == DType.Q4_K) RequireQ4kGemvAlignment(downW, 0);
        ulong oA = output, aA = act, glA = gateLogit, wA = topkWeight, dA = downW, iA = ids, rpA = rowPtrs, sdA = sharedDownW;
        long strideA = expertStride;
        int fmtA = sharedQ8 ? 1 : 0, hA = hidden, nA = n, nsA = sharedN, tA = topk, tokA = tokens, eA = numExperts;
        ulong aqA = actQ, adA = actD, asA = actS;
        void** a = stackalloc void*[19];
        a[0] = &oA; a[1] = &aA; a[2] = &glA; a[3] = &wA; a[4] = &dA; a[5] = &iA; a[6] = &strideA; a[7] = &rpA; a[8] = &sdA; a[9] = &fmtA;
        a[10] = &hA; a[11] = &nA; a[12] = &nsA; a[13] = &tA; a[14] = &tokA; a[15] = &eA;
        a[16] = &aqA; a[17] = &adA; a[18] = &asA;
        int length = topk * n + (sharedDownW != 0 ? sharedN : 0);
        uint gridX = (uint)((hidden + MoeFusedWarps - 1) / MoeFusedWarps);
        uint smemBytes = actQ != 0 ? 0u : (uint)MoeFusedSharedBytes(length);
        CudaDriverApi.cuLaunchKernel(fn, gridX, (uint)tokens, 1, 32, MoeFusedWarps, 1, smemBytes, stream, (nint)a, 0)
            .ThrowOnError();
    }
}
