namespace HartsyInference.Cuda;

// The Gated DeltaNet step of one token (Kernels/lm/ssm_decode_step_f32.cu): conv, norms, gates and state update with each head's rows
// split over blocks, then the gated norm and the conv carry update. The same bits as the prefill kernels for one token, in two launches
// instead of six.
public sealed partial class CudaKernels
{
    /// <summary>Widest key or value head the step holds in shared memory (GDN_MAX_HEAD).</summary>
    public const int SsmDecodeStepMaxHeadDim = 256;

    private const uint SsmDecodeStepThreads = 256;

    private CudaModule? _ssmDecodeStepModule;
    private nint _ssmGdnRows, _ssmGdnNormHistory;

    /// <summary>True when ssm_decode_step_f32.ptx loaded.</summary>
    public bool HasSsmDecodeStepKernels => _ssmGdnNormHistory != 0;

    // Optional module: its absence leaves the step on the prefill kernels.
    private void LoadSsmDecodeStepKernels()
    {
        string path = Ptx("ssm_decode_step_f32");
        if (!CanLoad(path)) return;
        _ssmDecodeStepModule = LoadOwnedModule(path);
        _ssmGdnRows = _ssmDecodeStepModule.GetFunction("ssm_gdn_rows_f32");
        _ssmGdnNormHistory = _ssmDecodeStepModule.GetFunction("ssm_gdn_norm_history_f32");
    }

    /// <summary>One token's Gated DeltaNet step from its qk and v projections (before the conv): the state rows of each head split over
    /// blocks of 16 (a half-warp per row), then the gated norm of each head's readout and the carry update, which runs after every block
    /// has read the old carry.</summary>
    public unsafe void LaunchSsmGatedDeltaStep(ulong output, ulong state, ulong qk, ulong v, ulong z, ulong alphaRaw, ulong betaRaw,
        ulong history, ulong convW, ulong dtBias, ulong ssmA, ulong normW, int kHeads, int sk, int hv, int sv, int kernel, float l2Eps,
        float qScale, float normEps, bool sigmoidGate, nint stream)
    {
        if (!HasSsmDecodeStepKernels) throw new InvalidOperationException("ssm_decode_step_f32.ptx not present in the Ptx folder.");
        ulong oA = output, sA = state, qkA = qk, vA = v, zA = z, alA = alphaRaw, beA = betaRaw, hA = history, wA = convW, dA = dtBias,
            aA = ssmA, nA = normW;
        uint khA = (uint)kHeads, skA = (uint)sk, hvA = (uint)hv, svA = (uint)sv, kA = (uint)kernel, gA = sigmoidGate ? 1u : 0u;
        float l2A = l2Eps, qsA = qScale, neA = normEps;
        void** a = stackalloc void*[17];
        a[0] = &oA; a[1] = &sA; a[2] = &qkA; a[3] = &vA; a[4] = &alA; a[5] = &beA; a[6] = &hA; a[7] = &wA; a[8] = &dA; a[9] = &aA;
        a[10] = &khA; a[11] = &skA; a[12] = &hvA; a[13] = &svA; a[14] = &kA; a[15] = &l2A; a[16] = &qsA;
        uint rowsPerBlock = SsmDecodeStepThreads / 32 * 2, splits = ((uint)sv + rowsPerBlock - 1) / rowsPerBlock;
        CudaDriverApi.cuLaunchKernel(_ssmGdnRows, (uint)hv, splits, 1, SsmDecodeStepThreads, 1, 1, 0, stream, (nint)a, 0).ThrowOnError();
        uint qkDim = (uint)(2 * kHeads * sk), convDim = qkDim + (uint)(hv * sv);
        void** u = stackalloc void*[13];
        u[0] = &oA; u[1] = &zA; u[2] = &nA; u[3] = &hA; u[4] = &qkA; u[5] = &vA; u[6] = &hvA; u[7] = &svA; u[8] = &neA; u[9] = &gA;
        u[10] = &convDim; u[11] = &qkDim; u[12] = &kA;
        uint historyBlocks = (convDim + SsmDecodeStepThreads - 1) / SsmDecodeStepThreads;
        CudaDriverApi.cuLaunchKernel(_ssmGdnNormHistory, (uint)hv + historyBlocks, 1, 1, SsmDecodeStepThreads, 1, 1, 0, stream, (nint)u, 0)
            .ThrowOnError();
    }
}
