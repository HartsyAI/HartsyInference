namespace HartsyInference.Cuda;

// Query-tiled F32 attention test and benchmark hooks: the per-head GEMM loops the strided-batched launches replaced, kept so a test can
// run both on one backend and compare, and a probe between a tile's GEMMs so a test can throw mid-loop.
public sealed partial class CudaBackend
{
    /// <summary>Test and benchmark hook: <see cref="SdpaTiledF32Core"/> issues one <c>cublasGemmEx</c> per head for QKᵀ and for PV,
    /// as it did before the strided-batched launches, instead of one launch per tile for each.</summary>
    internal bool SdpaTiledPerHeadGemmsForTest { get; set; }

    /// <summary>Test hook: called with the tile's first query row after each tile's QKᵀ, before its softmax.</summary>
    internal Action<long>? SdpaTiledTileProbeForTest { get; set; }

    /// <summary>The per-head QKᵀ loop: <paramref name="qTile"/> is head 0's first query row of the tile.</summary>
    private unsafe void TiledQkPerHeadForTest(ulong qTile, ulong pK, ulong scores, int heads, long rows, long skv, long d,
        long strideQ, long strideK, long tileStride, float alpha)
    {
        float beta = 0f;
        for (long bh = 0; bh < heads; bh++)
        {
            CublasApi.cublasGemmEx(
                _cublasHandle,
                CublasApi.CUBLAS_OP_T, CublasApi.CUBLAS_OP_N,
                (int)skv, (int)rows, (int)d,
                &alpha,
                pK + (ulong)(bh * strideK * sizeof(float)), CublasApi.CUDA_R_32F, (int)d,
                qTile + (ulong)(bh * strideQ * sizeof(float)), CublasApi.CUDA_R_32F, (int)d,
                &beta,
                scores + (ulong)(bh * tileStride * sizeof(float)), CublasApi.CUDA_R_32F, (int)skv,
                SdpaF32Compute, CublasApi.CUBLAS_GEMM_DEFAULT).ThrowOnCublasError();
        }
    }

    /// <summary>The per-head PV loop: <paramref name="oTile"/> is head 0's first output row of the tile.</summary>
    private unsafe void TiledPvPerHeadForTest(ulong pV, ulong scores, ulong oTile, int heads, long rows, long skv, long d,
        long strideV, long tileStride, long strideOut)
    {
        float one = 1f, zero = 0f;
        for (long bh = 0; bh < heads; bh++)
        {
            CublasApi.cublasGemmEx(
                _cublasHandle,
                CublasApi.CUBLAS_OP_N, CublasApi.CUBLAS_OP_N,
                (int)d, (int)rows, (int)skv,
                &one,
                pV + (ulong)(bh * strideV * sizeof(float)), CublasApi.CUDA_R_32F, (int)d,
                scores + (ulong)(bh * tileStride * sizeof(float)), CublasApi.CUDA_R_32F, (int)skv,
                &zero,
                oTile + (ulong)(bh * strideOut * sizeof(float)), CublasApi.CUDA_R_32F, (int)d,
                SdpaF32Compute, CublasApi.CUBLAS_GEMM_DEFAULT).ThrowOnCublasError();
        }
    }
}
