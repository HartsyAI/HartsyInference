using HartsyInference.Core.Configuration;

namespace HartsyInference.Cuda;

// The query-tiled F32 attention core's two GEMM forms per tile: one strided-batched launch over every head in plain F32, or one
// cublasGemmEx per head in SdpaF32Compute (the form the core had before the batched one), and the rule between them.
public sealed partial class CudaBackend
{
    /// <summary>Which GEMM form the tiled core runs: chosen per tile by <see cref="UsesBatchedGemms"/>, or forced by a test or benchmark.</summary>
    internal enum TiledGemmForm { Auto, PerHead, Batched }

    /// <summary>The smallest tile height, in query rows, at which the strided-batched form runs. Measured on an RTX 3060 at the H3 shape
    /// (56 heads × 128, 5,120 keys): faster at 256 rows (1.37×), slower at 32 (0.88×), because the plain-F32 batched kernel loses to the
    /// per-head TF32-permitted calls at small tile heights. Rows between are unmeasured, so they keep the per-head form until the
    /// <c>SdpaTiledStridedBatchedSpeedTests</c> sweep places the crossover.</summary>
    internal const long BatchedMinTileRows = 256;

    /// <summary>Test and benchmark hook: forces one GEMM form for every tile; <see cref="TiledGemmForm.Auto"/> follows the rule.</summary>
    internal TiledGemmForm SdpaTiledGemmFormForTest { get; set; }

    /// <summary>The form this call forces: the test hook when set, else <c>numerics.sdpaTiledGemmForm</c>; Auto follows the rule.</summary>
    private TiledGemmForm ForcedTiledGemmForm() => SdpaTiledGemmFormForTest != TiledGemmForm.Auto ? SdpaTiledGemmFormForTest
        : EngineKnobs.SdpaTiledGemmForm.Value switch
        {
            "perhead" => TiledGemmForm.PerHead,
            "batched" => TiledGemmForm.Batched,
            _ => TiledGemmForm.Auto,
        };

    /// <summary>Test hook: called with the tile's first query row after each tile's QKᵀ, before its softmax.</summary>
    internal Action<long>? SdpaTiledTileProbeForTest { get; set; }

    /// <summary>Whether a tile of <paramref name="tileRows"/> query rows runs the strided-batched form. The per-head form below it is the
    /// core's form before the batched one, so a tile that falls back is neither slower nor less accurate than it was.</summary>
    internal static bool UsesBatchedGemms(long tileRows) => tileRows >= BatchedMinTileRows;

    /// <summary>The per-head QKᵀ loop: <paramref name="qTile"/> is head 0's first query row of the tile.</summary>
    private unsafe void TiledQkPerHead(ulong qTile, ulong pK, ulong scores, int heads, long rows, long skv, long d,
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
    private unsafe void TiledPvPerHead(ulong pV, ulong scores, ulong oTile, int heads, long rows, long skv, long d,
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
