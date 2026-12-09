namespace HartsyInference.Cuda;

// The fused Gated DeltaNet decode step (Kernels/lm/ssm_decode_fused_f32.cu): conv, norms, gates, state update and gated norm of one
// token in one launch, then the conv carry update.
public sealed partial class CudaKernels
{
    /// <summary>Widest key or value head the fused step holds in shared memory (GDN_MAX_SK / GDN_MAX_SV).</summary>
    public const int SsmDecodeMaxHeadDim = 256;

    private const uint SsmDecodeThreads = 256;

    private CudaModule? _ssmDecodeModule;
    private nint _ssmGdnDecode, _ssmGdnHistory;

    /// <summary>True when ssm_decode_fused_f32.ptx loaded.</summary>
    public bool HasSsmDecodeFusedKernels => _ssmGdnHistory != 0;

    // Optional module: its absence leaves the step on the composed ops.
    private void LoadSsmDecodeFusedKernels()
    {
        string path = Ptx("ssm_decode_fused_f32");
        if (!CanLoad(path)) return;
        _ssmDecodeModule = LoadOwnedModule(path, required: false);
        _ssmGdnDecode = _ssmDecodeModule.GetFunction("ssm_gdn_decode_f32");
        _ssmGdnHistory = _ssmDecodeModule.GetFunction("ssm_gdn_history_f32");
    }

    /// <summary>One token's Gated DeltaNet step from its fused projection row, then the carry update (after every head read the old carry).</summary>
    public unsafe void LaunchSsmGatedDeltaDecode(ulong output, ulong state, ulong projection, ulong history, ulong convW, ulong dtBias,
        ulong ssmA, ulong normW, int kernel, int kHeads, int sk, int hv, int sv, float l2Eps, float qScale, float normEps, bool sigmoidGate,
        nint stream)
    {
        if (!HasSsmDecodeFusedKernels) throw new InvalidOperationException("ssm_decode_fused_f32.ptx not present in the Ptx folder.");
        ulong oA = output, sA = state, pA = projection, hA = history, wA = convW, dA = dtBias, aA = ssmA, nA = normW;
        int khA = kHeads, skA = sk, hvA = hv, svA = sv, kA = kernel, gA = sigmoidGate ? 1 : 0;
        float l2A = l2Eps, qsA = qScale, neA = normEps;
        void** a = stackalloc void*[17];
        a[0] = &oA; a[1] = &sA; a[2] = &pA; a[3] = &hA; a[4] = &wA; a[5] = &dA; a[6] = &aA; a[7] = &nA;
        a[8] = &khA; a[9] = &skA; a[10] = &hvA; a[11] = &svA; a[12] = &kA; a[13] = &l2A; a[14] = &qsA; a[15] = &neA; a[16] = &gA;
        CudaDriverApi.cuLaunchKernel(_ssmGdnDecode, (uint)hv, 1, 1, SsmDecodeThreads, 1, 1, 0, stream, (nint)a, 0).ThrowOnError();
        int convDim = 2 * kHeads * sk + hv * sv;
        void** u = stackalloc void*[4];
        u[0] = &hA; u[1] = &pA; u[2] = &convDim; u[3] = &kA;
        CudaDriverApi.cuLaunchKernel(_ssmGdnHistory, (uint)((convDim + BlockSize - 1) / BlockSize), 1, 1, BlockSize, 1, 1, 0, stream, (nint)u, 0)
            .ThrowOnError();
    }
}
