using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda.Profiling;
using HartsyInference.Core.Backends.Gpu;
using HartsyInference.Core.Backends.Latent;
using HartsyInference.Core.Backends.Host;

namespace HartsyInference.Cuda;

// Single-latent sparse attention, indexer, hyper-connection, latent-cache quantization, window and rope primitives.
public sealed partial class CudaBackend
{
    /// <summary>Query tokens from which <see cref="IndexerScores"/> over F32 keys takes the tiled kernel (a decode row keeps the warp
    /// kernel).</summary>
    private const int IndexerTiledMinTokens = 8;

    /// <summary><see cref="IndexerScores"/> calls that ran the tiled kernel; tests read it.</summary>
    internal long IndexerScoresTiledCalls { get; private set; }

    /// <summary>Test hook: whether this device and PTX file run the tiled indexer-score kernel for these query shapes.</summary>
    internal bool IndexerScoresTiledServedForTest(int heads, int dim)
    {
        using OpScope _op = EnterOp();
        EnsureKernels();
        return _kernels is { } k && k.CanRunIndexerScoresTiled(heads, dim);
    }

    /// <inheritdoc />
    public void SparseLatentAttention(Tensor output, Tensor query, in LatentSource window, in LatentSource main,
        Tensor indices, int windowSlots, Tensor sink, float scale)
    {
        using NvtxRange _nvtx = NvtxRange.Push("SparseLatentAttention");
        SparseLatentAttentionReference.Validate(output, query, window, main, indices, windowSlots, sink);
        LatentEncodings.RequireDeviceKernel(window.Encoding, "CUDA SparseLatentAttention");
        LatentEncodings.RequireDeviceKernel(main.Encoding, "CUDA SparseLatentAttention");
        int k = (int)indices.Shape[1];
        if (k > CudaKernels.LatentAttentionMaxK)
            throw new NotSupportedException(
                $"CUDA SparseLatentAttention holds k <= {CudaKernels.LatentAttentionMaxK} probabilities in shared memory; got {k}.");
        using OpScope _op = EnterOp();
        EnsureKernels();
        RequireAttentionKernels();
        int tokens = (int)query.Shape[0], heads = (int)query.Shape[1], dim = (int)query.Shape[2];
        ulong pQ = 0, pIdx = 0, pSink = 0, pOut = 0, pWc = 0, pWs = 0, pMc = 0, pMs = 0;
        bool cached = false;
        try
        {
            pQ = GpuTransferHelper.CopyToDevice(query);
            pIdx = GpuTransferHelper.CopyToDevice(indices);
            pSink = GpuTransferHelper.CopyToDevice(sink);
            UploadSource(window, out pWc, out pWs);
            UploadSource(main, out pMc, out pMs);
            nuint bytes = GpuTransferHelper.ByteSize(output);
            pOut = GpuTransferHelper.AllocateDevice(bytes);
            _kernels!.LaunchSparseLatentAttention(pOut, pQ, pWc, pWs, pMc, pMs, pIdx, pSink, tokens, heads, dim, k,
                windowSlots, main.Rows, window.Encoding, main.Encoding, scale, _stream.Handle);
            GpuTransferHelper.CacheActivation(output, pOut, bytes);
            cached = true;
        }
        finally
        {
            if (!cached) GpuTransferHelper.FreeDevice(pOut);
            FreeAll(pQ, pIdx, pSink, pWc, pWs, pMc, pMs);
        }
    }

    /// <inheritdoc />
    public void IndexerScores(Tensor scores, Tensor query, in LatentSource keys, Tensor headWeights, Tensor compressLens,
        Tensor? candidates, float scale)
    {
        using NvtxRange _nvtx = NvtxRange.Push("IndexerScores");
        IndexerScoresReference.Validate(scores, query, keys, headWeights, compressLens, candidates);
        LatentEncodings.RequireDeviceKernel(keys.Encoding, "CUDA IndexerScores");
        int tokens = (int)query.Shape[0], heads = (int)query.Shape[1], dim = (int)query.Shape[2];
        if (keys.Rows > 0 && dim > CudaKernels.IndexerMaxDim)
            throw new NotSupportedException($"CUDA IndexerScores supports dim <= {CudaKernels.IndexerMaxDim}; got {dim}.");
        if (keys.Rows == 0) return;
        if (tokens > 65535)
            throw new NotSupportedException($"CUDA IndexerScores supports at most 65535 query tokens per call; got {tokens}.");
        using OpScope _op = EnterOp();
        EnsureKernels();
        RequireAttentionKernels();
        ulong pQ = 0, pW = 0, pLen = 0, pCand = 0, pOut = 0, pKc = 0, pKs = 0;
        bool cached = false;
        try
        {
            pQ = GpuTransferHelper.CopyToDevice(query);
            pW = GpuTransferHelper.CopyToDevice(headWeights);
            pLen = GpuTransferHelper.CopyToDevice(compressLens);
            if (candidates is not null) pCand = GpuTransferHelper.CopyToDevice(candidates);
            UploadSource(keys, out pKc, out pKs);
            nuint bytes = GpuTransferHelper.ByteSize(scores);
            pOut = GpuTransferHelper.AllocateDevice(bytes);
            // Many query tokens over F32 keys: the tiled kernel stages keys and queries in shared memory, the same values to the bit.
            if (keys.Encoding == LatentEncoding.F32 && tokens >= IndexerTiledMinTokens && EngineKnobs.IndexerScoresTiled.Value
                && _kernels!.CanRunIndexerScoresTiled(heads, dim))
            {
                _kernels.LaunchIndexerScoresTiled(pOut, pQ, pKc, pW, pLen, pCand, tokens, heads, dim, keys.Rows, scale, _stream.Handle);
                IndexerScoresTiledCalls++;
            }
            else
                _kernels!.LaunchIndexerScores(pOut, pQ, pKc, pKs, pW, pLen, pCand, tokens, heads, dim, keys.Rows, keys.Encoding,
                    scale, _stream.Handle);
            GpuTransferHelper.CacheActivation(scores, pOut, bytes);
            cached = true;
        }
        finally
        {
            if (!cached) GpuTransferHelper.FreeDevice(pOut);
            FreeAll(pQ, pW, pLen, pCand, pKc, pKs);
        }
    }

    /// <inheritdoc />
    public void HcSplitSinkhorn(Tensor pre, Tensor post, Tensor comb, Tensor mixes, Tensor scale, Tensor bias, int hc,
        int iters, float eps, float preEps, float postMult)
    {
        using NvtxRange _nvtx = NvtxRange.Push("HcSplitSinkhorn");
        HcReference.ValidateSplit(pre, post, comb, mixes, scale, bias, hc, iters);
        HcReference.ValidateDeviceSplit(eps, preEps, postMult);
        using OpScope _op = EnterOp();
        EnsureKernels();
        RequireAttentionKernels();
        int tokens = (int)(mixes.ElementCount / ((2 + hc) * hc));
        ulong pM = 0, pS = 0, pB = 0, pPre = 0, pPost = 0, pComb = 0;
        bool cPre = false, cPost = false, cComb = false;
        try
        {
            pM = GpuTransferHelper.CopyToDevice(mixes);
            pS = GpuTransferHelper.CopyToDevice(scale);
            pB = GpuTransferHelper.CopyToDevice(bias);
            nuint preBytes = GpuTransferHelper.ByteSize(pre), postBytes = GpuTransferHelper.ByteSize(post);
            nuint combBytes = GpuTransferHelper.ByteSize(comb);
            pPre = GpuTransferHelper.AllocateDevice(preBytes);
            pPost = GpuTransferHelper.AllocateDevice(postBytes);
            pComb = GpuTransferHelper.AllocateDevice(combBytes);
            _kernels!.LaunchHcSplitSinkhorn(pPre, pPost, pComb, pM, pS, pB, tokens, hc, iters, eps, _stream.Handle);
            GpuTransferHelper.CacheActivation(pre, pPre, preBytes); cPre = true;
            GpuTransferHelper.CacheActivation(post, pPost, postBytes); cPost = true;
            GpuTransferHelper.CacheActivation(comb, pComb, combBytes); cComb = true;
        }
        finally
        {
            if (!cPre) GpuTransferHelper.FreeDevice(pPre);
            if (!cPost) GpuTransferHelper.FreeDevice(pPost);
            if (!cComb) GpuTransferHelper.FreeDevice(pComb);
            FreeAll(pM, pS, pB);
        }
    }

    /// <inheritdoc />
    public void HcPreMix(Tensor output, Tensor x, Tensor pre)
    {
        using NvtxRange _nvtx = NvtxRange.Push("HcPreMix");
        HcReference.ValidatePreMix(output, x, pre);
        using OpScope _op = EnterOp();
        EnsureKernels();
        RequireAttentionKernels();
        long tokens = x.Shape[0];
        int hc = (int)x.Shape[1], dim = (int)x.Shape[2];
        ulong pX = 0, pPre = 0, pOut = 0;
        bool cached = false;
        try
        {
            pX = GpuTransferHelper.CopyToDevice(x);
            pPre = GpuTransferHelper.CopyToDevice(pre);
            nuint bytes = GpuTransferHelper.ByteSize(output);
            pOut = GpuTransferHelper.AllocateDevice(bytes);
            _kernels!.LaunchHcPreMix(pOut, pX, pPre, tokens, hc, dim, _stream.Handle);
            GpuTransferHelper.CacheActivation(output, pOut, bytes);
            cached = true;
        }
        finally
        {
            if (!cached) GpuTransferHelper.FreeDevice(pOut);
            FreeAll(pX, pPre);
        }
    }

    /// <inheritdoc />
    public void HcPostMix(Tensor output, Tensor x, Tensor residual, Tensor post, Tensor comb)
    {
        using NvtxRange _nvtx = NvtxRange.Push("HcPostMix");
        HcReference.ValidatePostMix(output, x, residual, post, comb);
        using OpScope _op = EnterOp();
        EnsureKernels();
        RequireAttentionKernels();
        long tokens = residual.Shape[0];
        int hc = (int)residual.Shape[1], dim = (int)residual.Shape[2];
        ulong pX = 0, pRes = 0, pPost = 0, pComb = 0, pOut = 0;
        bool cached = false;
        try
        {
            pX = GpuTransferHelper.CopyToDevice(x);
            pRes = GpuTransferHelper.CopyToDevice(residual);
            pPost = GpuTransferHelper.CopyToDevice(post);
            pComb = GpuTransferHelper.CopyToDevice(comb);
            nuint bytes = GpuTransferHelper.ByteSize(output);
            pOut = GpuTransferHelper.AllocateDevice(bytes);
            _kernels!.LaunchHcPostMix(pOut, pX, pRes, pPost, pComb, tokens, hc, dim, _stream.Handle);
            GpuTransferHelper.CacheActivation(output, pOut, bytes);
            cached = true;
        }
        finally
        {
            if (!cached) GpuTransferHelper.FreeDevice(pOut);
            FreeAll(pX, pRes, pPost, pComb);
        }
    }

    /// <inheritdoc />
    public void ActQuantDequantInPlace(Tensor x, LatentEncoding encoding)
    {
        using NvtxRange _nvtx = NvtxRange.Push("ActQuantDequantInPlace");
        LatentQuantReference.ValidateActQuant(x, encoding);
        int group = LatentEncodings.GroupSize(encoding);
        if (group == 0) return;
        using OpScope _op = EnterOp();
        EnsureKernels();
        RequireAttentionKernels();
        if (encoding == LatentEncoding.Fp8E4M3Ue8m0x128 && !_kernels!.HasActQuantFp8x128Kernel)
            throw new NotSupportedException("CUDA ActQuantDequantInPlace needs the FP8x128 entry of latent_quant.ptx.");
        ulong pX = 0;
        try
        {
            pX = GpuTransferHelper.CopyToDevice(x);
            long groups = x.ElementCount / group;
            if (encoding == LatentEncoding.Fp8E4M3Ue8m0x128)
                _kernels!.LaunchActQuantDequantFp8x128(pX, groups, _stream.Handle);
            else
                _kernels!.LaunchActQuantDequantInPlace(pX, groups, encoding, _stream.Handle);
            RecacheInPlace(x, pX);
        }
        finally
        {
            // pX is the tensor's own cached buffer now; FreeDevice ignores cached pointers.
            GpuTransferHelper.FreeDevice(pX);
        }
    }

    /// <inheritdoc />
    public void BuildWindowIndices(Tensor indices, int windowSize, int seqLen, int startPos)
    {
        using NvtxRange _nvtx = NvtxRange.Push("BuildWindowIndices");
        WindowIndicesReference.Validate(indices, windowSize, seqLen, startPos);
        using OpScope _op = EnterOp();
        EnsureKernels();
        RequireAttentionKernels();
        (int rows, int cols) = WindowIndicesReference.Shape(windowSize, seqLen, startPos);
        ulong pOut = 0;
        bool cached = false;
        try
        {
            nuint bytes = GpuTransferHelper.ByteSize(indices);
            pOut = GpuTransferHelper.AllocateDevice(bytes);
            _kernels!.LaunchWindowIndices(pOut, windowSize, startPos, rows, cols, _stream.Handle);
            GpuTransferHelper.CacheActivation(indices, pOut, bytes);
            cached = true;
        }
        finally
        {
            if (!cached) GpuTransferHelper.FreeDevice(pOut);
        }
    }

    // Uploads a source's codes and scales; both stay 0 for an empty source or for F32 (no scales).
    private static void UploadSource(in LatentSource source, out ulong codes, out ulong scales)
    {
        codes = 0;
        scales = 0;
        if (source.Rows == 0) return;
        codes = GpuTransferHelper.CopyToDevice(source.Codes!);
        if (source.Scales is not null) scales = GpuTransferHelper.CopyToDevice(source.Scales);
    }

    // An in-place op rebinds the tensor to its updated device buffer; stale callbacks must go first (pitfall #17).
    private static void RecacheInPlace(Tensor tensor, ulong devicePtr)
    {
        tensor._gpuSyncCallback = null;
        tensor._gpuDisposeCallback = null;
        GpuTransferHelper.CacheActivation(tensor, devicePtr, GpuTransferHelper.ByteSize(tensor));
    }

    private static void FreeAll(params ulong[] pointers)
    {
        foreach (ulong p in pointers)
            if (p != 0) GpuTransferHelper.FreeDevice(p);
    }

    private void RequireAttentionKernels()
    {
        if (!_kernels!.HasAttentionKernels)
            throw new NotSupportedException("The latent attention PTX modules (Kernels/latent) are not available on this device.");
    }
}
