namespace HartsyInference.Cuda;

// The Gated DeltaNet step of one token (Kernels/lm/ssm_decode_step_f32.cu): conv, norms, gates, state update and gated norm in one
// launch per layer, then the conv carry update. The same bits as the prefill kernels for one token, in two launches instead of six.
public sealed partial class CudaKernels
{
    /// <summary>Widest key or value head the step holds in shared memory (GDN_MAX_HEAD).</summary>
    public const int SsmDecodeStepMaxHeadDim = 256;

    private const uint SsmDecodeStepThreads = 256;

    private CudaModule? _ssmDecodeStepModule;
    private nint _ssmGdnStep, _ssmGdnHistory;

    /// <summary>True when ssm_decode_step_f32.ptx loaded.</summary>
    public bool HasSsmDecodeStepKernels => _ssmGdnHistory != 0;

    // Optional module: its absence leaves the step on the prefill kernels.
    private void LoadSsmDecodeStepKernels()
    {
        string path = Ptx("ssm_decode_step_f32");
        if (!CanLoad(path)) return;
        _ssmDecodeStepModule = LoadOwnedModule(path);
        _ssmGdnStep = _ssmDecodeStepModule.GetFunction("ssm_gdn_step_f32");
        _ssmGdnHistory = _ssmDecodeStepModule.GetFunction("ssm_gdn_history_f32");
    }

    /// <summary>One token's Gated DeltaNet step from its qk and v projections (before the conv), then the carry update, which runs after
    /// every head has read the old carry.</summary>
    public unsafe void LaunchSsmGatedDeltaStep(ulong output, ulong state, ulong qk, ulong v, ulong z, ulong alphaRaw, ulong betaRaw,
        ulong history, ulong convW, ulong dtBias, ulong ssmA, ulong normW, int kHeads, int sk, int hv, int sv, int kernel, float l2Eps,
        float qScale, float normEps, bool sigmoidGate, nint stream)
    {
        if (!HasSsmDecodeStepKernels) throw new InvalidOperationException("ssm_decode_step_f32.ptx not present in the Ptx folder.");
        ulong oA = output, sA = state, qkA = qk, vA = v, zA = z, alA = alphaRaw, beA = betaRaw, hA = history, wA = convW, dA = dtBias,
            aA = ssmA, nA = normW;
        uint khA = (uint)kHeads, skA = (uint)sk, hvA = (uint)hv, svA = (uint)sv, kA = (uint)kernel, gA = sigmoidGate ? 1u : 0u;
        float l2A = l2Eps, qsA = qScale, neA = normEps;
        void** a = stackalloc void*[21];
        a[0] = &oA; a[1] = &sA; a[2] = &qkA; a[3] = &vA; a[4] = &zA; a[5] = &alA; a[6] = &beA; a[7] = &hA; a[8] = &wA; a[9] = &dA;
        a[10] = &aA; a[11] = &nA; a[12] = &khA; a[13] = &skA; a[14] = &hvA; a[15] = &svA; a[16] = &kA; a[17] = &l2A; a[18] = &qsA;
        a[19] = &neA; a[20] = &gA;
        CudaDriverApi.cuLaunchKernel(_ssmGdnStep, (uint)hv, 1, 1, SsmDecodeStepThreads, 1, 1, 0, stream, (nint)a, 0).ThrowOnError();
        uint qkDim = (uint)(2 * kHeads * sk), convDim = qkDim + (uint)(hv * sv);
        void** u = stackalloc void*[6];
        u[0] = &hA; u[1] = &qkA; u[2] = &vA; u[3] = &convDim; u[4] = &qkDim; u[5] = &kA;
        CudaDriverApi.cuLaunchKernel(_ssmGdnHistory, (convDim + BlockSize - 1) / BlockSize, 1, 1, BlockSize, 1, 1, 0, stream, (nint)u, 0)
            .ThrowOnError();
    }
}
