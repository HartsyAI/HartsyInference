using HartsyInference.Core.Backends.Attention;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda.Profiling;

namespace HartsyInference.Cuda;

// Causal prefill attention through the tensor-core FlashAttention-2 kernel.
public sealed partial class CudaBackend
{
    /// <summary>Smallest query block the FlashAttention-2 kernel takes; a single decode row stays on the split-K path.</summary>
    internal const int Fa2MinQueryRows = 16;

    private void FlashAttentionFa2(Tensor output, Tensor query, Tensor key, Tensor value, int b, int hq, int hkv, int tq, int keyStride,
        int d, int kvLen, int kvGroup, int qOffset, float scale, int slidingWindow, bool f16Kv)
    {
        using NvtxRange _nvtx = NvtxRange.Push("FlashAttention.Fa2");
        using OpScope _op = EnterOp();
        EnsureKernels();
        ulong pQ = 0, pK = 0, pV = 0, pOut = 0, kTmp = 0, vTmp = 0;
        bool cachedOutput = false;
        try
        {
            pQ = GpuTransferHelper.CopyToDevice(query);
            pK = GpuTransferHelper.CopyToDevice(key);
            pV = GpuTransferHelper.CopyToDevice(value);
            nuint outBytes = GpuTransferHelper.ByteSize(output);
            pOut = GpuTransferHelper.AllocateDevice(outBytes);
            ulong kUse = pK, vUse = pV;
            int stride = keyStride;
            if (!f16Kv)
            {
                // The F32 cache becomes a tight F16 copy of its valid positions; one pass over kvLen rows per KV head.
                nuint bytes = (nuint)((long)b * hkv * kvLen * d * sizeof(ushort));
                kTmp = GpuTransferHelper.AllocateDevice(bytes);
                vTmp = GpuTransferHelper.AllocateDevice(bytes);
                AttentionEvidence.Observed(AttentionEvidenceKind.Workspace, "cuda.fa2.kv.f16", 2 * (long)bytes, count: 2);
                AttentionEvidence.Observed(AttentionEvidenceKind.Cast, "cuda.fa2.kv.f16", 2 * (long)bytes, count: 2);
                _kernels!.LaunchKvToF16(kTmp, vTmp, pK, pV, b * hkv, kvLen, keyStride, d, _stream.Handle);
                kUse = kTmp;
                vUse = vTmp;
                stride = kvLen;
            }
            _kernels!.LaunchFa2Causal(pOut, pQ, kUse, vUse, b, hq, tq, d, hkv, stride, kvLen, kvGroup, qOffset, scale, slidingWindow, _stream.Handle);
            GpuTransferHelper.CacheActivation(output, pOut, outBytes);
            cachedOutput = true;
        }
        finally
        {
            if (!cachedOutput) GpuTransferHelper.FreeDevice(pOut);
            GpuTransferHelper.FreeDevice(pQ);
            GpuTransferHelper.FreeDevice(pK);
            GpuTransferHelper.FreeDevice(pV);
            if (kTmp != 0) GpuTransferHelper.FreeDevice(kTmp);
            if (vTmp != 0) GpuTransferHelper.FreeDevice(vTmp);
        }
    }

    /// <summary>True when the grouped-query flash-decoding kernel can serve this single-row decode call.</summary>
    private bool DecodeGqaEligible(int b, int tq, bool causal, int hq, int hkv, int kvGroup, int d) =>
        tq == 1 && causal && hkv > 0 && hq == hkv * kvGroup && _kernels is { HasDecodeGqa: true } && CudaKernels.DecodeGqaSupports(d, kvGroup)
        && CudaKernels.GridYzFits(hkv, b) && EngineKnobs.FlashDecodeGqa.Value;

    /// <summary>Grouped-query flash-decoding into <paramref name="pOut"/>: partial states per (split, KV head), then the shared combine.
    /// With <paramref name="devicePos"/> the split count follows the cache capacity <paramref name="keySpan"/> so a captured graph keeps its grid.
    /// With <paramref name="pageTable"/> the keys and values are rows of F32 page buffers of <paramref name="keyStride"/> rows a head, found
    /// through that table; the split geometry is the contiguous call's, so the same rows give the same partials.</summary>
    private void RunFlashDecodeGqa(ulong pOut, ulong pQ, ulong pK, ulong pV, int b, int hq, int hkv, int keyStride, int keySpan, int d, int kvLen,
        int kvGroup, int qOffset, float scale, float softcap, int window, ulong devicePos, bool f16Kv, AttnSidecar sidecar = default,
        ulong pageTable = 0, int pageShift = 0)
    {
        // One wave: shared memory leaves room for four blocks per SM with an F16 cache and two with F32, so more blocks than that run a half-empty second wave.
        int target = (f16Kv ? 4 : 2) * _context.MultiprocessorCount;
        int splits = Math.Clamp((target + b * hkv - 1) / (b * hkv), 1, Math.Min(64, Math.Max(1, keySpan / 64)));
        int chunk = (keySpan + splits - 1) / splits;
        splits = (keySpan + chunk - 1) / chunk;
        long n = (long)b * hq;
        DecodePartials partials = default;
        try
        {
            partials = RentDecodePartials(n, splits, d, "cuda.flash.decode.partials");
            ulong pM = partials.M, pL = partials.L, pAcc = partials.Acc;
            if (pageTable != 0)
                _kernels!.LaunchFlashDecodeGqaPaged(pM, pL, pAcc, pQ, pK, pV, hq, d, hkv, keyStride, kvLen, kvGroup, qOffset, scale, softcap, window,
                    splits, chunk, pageTable, pageShift, _stream.Handle);
            else
                _kernels!.LaunchFlashDecodeGqa(pM, pL, pAcc, pQ, pK, pV, b, hq, d, hkv, keyStride, kvLen, kvGroup, qOffset, scale, softcap, window,
                    splits, chunk, devicePos, f16Kv, _stream.Handle);
            if (sidecar.Xq != 0)
                _kernels.LaunchFlashAttentionCombineQ8(pOut, sidecar.Xq, sidecar.Xd, sidecar.Xs, pM, pL, pAcc, b, hq, 1, d, splits, _stream.Handle);
            else
                _kernels.LaunchFlashAttentionCombine(pOut, pM, pL, pAcc, b, hq, 1, d, splits, _stream.Handle);
        }
        finally
        {
            ReturnDecodePartials(in partials);
        }
    }

    /// <summary>The paged decode row's admission: the single-row causal call the contiguous grouped decode (F.4) takes, over F32
    /// pages of a power-of-two size, with the paged kernel loaded. Anything else over paged keys and values is gathered by the caller.</summary>
    private bool PagedDecodeAdmits(in AttentionCall c)
    {
        if (c.KvPages is not { } pages) return false;
        int size = pages.PageSize, group = c.KvGroup <= 0 ? 1 : c.KvGroup;
        return size > 0 && (size & (size - 1)) == 0 && c.Batch == 1 && c.Logits.Sinks is null && c.Logits.AlibiSlopes is null
            && c.Mask.Bias is null && c.Mask.WindowRight is null && c.Mask.BlockSize == 0 && c.Positions.KvLength >= 64
            && c.Query.DType == DType.F32 && c.Output.DType == DType.F32 && c.Key.DType == DType.F32 && c.Value.DType == DType.F32
            && _kernels is { HasDecodeGqaPaged: true }
            && DecodeGqaEligible(1, c.QueryTokens, c.Mask.Causal, c.Heads, c.KvHeads, group, c.QkHeadDim);
    }

    /// <summary>One decode row over paged keys and values (F.8): the grouped decode kernel reading each row through the page table.</summary>
    private unsafe void FlashAttentionDecodePaged(in AttentionCall c)
    {
        AttentionKvPages pages = c.KvPages!.Value;
        Tensor output = c.Output.Storage, query = c.Query.Storage, keyPages = c.Key.Storage, valuePages = c.Value.Storage, table = pages.Table;
        int hq = c.Heads, hkv = c.KvHeads, d = c.QkHeadDim, poolRows = c.KeyTokens, kvLen = c.Positions.KvLength;
        int group = c.KvGroup <= 0 ? 1 : c.KvGroup;
        using OpScope _op = EnterOp(nameof(FlashAttention));
        EnsureKernels();
        ulong pQ = 0, pK = 0, pV = 0, pT = 0, pOut = 0;
        bool cachedOutput = false;
        try
        {
            pQ = GpuTransferHelper.CopyToDevice(query);
            pK = GpuTransferHelper.CopyToDevice(keyPages);
            pV = GpuTransferHelper.CopyToDevice(valuePages);
            pT = GpuTransferHelper.CopyToDevice(table);
            // The owner replaces the table tensor when the table changes, so its device copy serves every call until then
            // instead of being uploaded for each layer of each step.
            if (!GpuTransferHelper.IsActivationCached(table) && !GpuTransferHelper.IsWeightCached(table))
                GpuTransferHelper.CacheActivation(table, pT, GpuTransferHelper.ByteSize(table));
            nuint outBytes = GpuTransferHelper.ByteSize(output);
            pOut = GpuTransferHelper.AllocateDevice(outBytes);
            t_attentionRoute = "F.8";
            RunFlashDecodeGqa(pOut, pQ, pK, pV, 1, hq, hkv, poolRows, kvLen, d, kvLen, group, c.Positions.QueryOffset, c.Scale, c.Logits.Softcap,
                c.Mask.LegacySlidingWindow, 0, f16Kv: false, pageTable: pT, pageShift: System.Numerics.BitOperations.Log2((uint)pages.PageSize));
            GpuTransferHelper.CacheActivation(output, pOut, outBytes);
            cachedOutput = true;
        }
        finally
        {
            if (!cachedOutput) GpuTransferHelper.FreeDevice(pOut);
            GpuTransferHelper.FreeDevice(pQ);
            GpuTransferHelper.FreeDevice(pK);
            GpuTransferHelper.FreeDevice(pV);
            GpuTransferHelper.FreeDevice(pT);
        }
    }

    /// <summary>The most partial-state workspace a decode with sequence lengths may ask for. A step of many rows over many
    /// sequences multiplies the states; past this the row declines and the call is refused, not run in pieces.</summary>
    private const long DecodeLengthsWorkspaceLimit = 256L << 20;

    /// <summary>The split geometry of a decode with sequence lengths: the contiguous decode's rule over the longest sequence.</summary>
    private (int Splits, int Chunk) DecodeLengthsSplits(in AttentionCall c)
    {
        int span = 1;
        foreach (int length in c.SequenceLengths!) span = Math.Max(span, Math.Min(length, c.KeyTokens));
        long blocks = (long)c.Batch * c.QueryTokens * c.KvHeads;
        int target = 2 * _context.MultiprocessorCount;
        int splits = (int)Math.Clamp((target + blocks - 1) / blocks, 1, Math.Min(64, Math.Max(1, span / 64)));
        int chunk = (span + splits - 1) / splits;
        return ((span + chunk - 1) / chunk, chunk);
    }

    /// <summary>The lengths row's admission (F.9). It takes only a call with sequence lengths, so the single-length decode rows
    /// keep every call they had: F32 head-major Q, a head-major cache whose keys and values are both F32, both F16 or both
    /// BF16, the <c>[B, S, Hq × D]</c> output, grouped heads the decode kernel is built for, and a workspace inside
    /// <see cref="DecodeLengthsWorkspaceLimit"/>.</summary>
    private bool DecodeLengthsAdmits(in AttentionCall c)
    {
        if (c.SequenceLengths is null || _kernels is not { HasDecodeLengths: true }) return false;
        int group = c.KvGroup <= 0 ? 1 : c.KvGroup;
        long rows = (long)c.Batch * c.QueryTokens, outputRows = rows * c.Heads;
        if (c.Query.Layout != AttentionLayout.HeadMajor || c.Key.Layout != AttentionLayout.HeadMajor || c.Value.Layout != AttentionLayout.HeadMajor
            || c.Output.Layout != AttentionLayout.TokenMajor || c.ValueHeadDim != c.QkHeadDim || c.Heads != c.KvHeads * group
            || c.Key.DType != c.Value.DType || !_kernels.DecodeLengthsSupports(c.QkHeadDim, group, c.Key.DType)
            || !CudaKernels.GridYzFits(c.KvHeads, rows) || outputRows > int.MaxValue)
            return false;
        return outputRows * DecodeLengthsSplits(in c).Splits * (c.QkHeadDim + 2) * sizeof(float) <= DecodeLengthsWorkspaceLimit;
    }

    /// <summary>The paged lengths row's admission (F.10): the lengths row's call over one shared page buffer, read through a
    /// <c>[B, pages]</c> table of a power-of-two page size.</summary>
    private bool DecodeLengthsPagedAdmits(in AttentionCall c)
    {
        if (c.KvPages is not { } pages || c.SequenceLengths is null) return false;
        int size = pages.PageSize;
        return size > 0 && (size & (size - 1)) == 0 && pages.Table.ElementCount % c.Batch == 0 && DecodeLengthsAdmits(in c);
    }

    /// <summary>Test hook: whether this device and PTX file serve a decode with sequence lengths at this head dim, group
    /// and cache type. Head dim 256 is left out where a block cannot have the shared memory it needs.</summary>
    internal bool DecodeLengthsServedForTest(int headDim, int group, DType cache) =>
        _kernels is { HasDecodeLengths: true } kernels && kernels.DecodeLengthsSupports(headDim, group, cache);

    /// <summary>A decode whose sequences have their own key lengths, with the LSE when the call names one (F.9).</summary>
    private unsafe void FlashAttentionDecodeLengths(in AttentionCall c)
    {
        Tensor output = c.Output.Storage, query = c.Query.Storage, key = c.Key.Storage, value = c.Value.Storage;
        Tensor? lse = c.Lse;
        int batch = c.Batch, rows = c.QueryTokens, hq = c.Heads, hkv = c.KvHeads, d = c.QkHeadDim, capacity = c.KeyTokens;
        int group = c.KvGroup <= 0 ? 1 : c.KvGroup;
        (int splits, int chunk) = DecodeLengthsSplits(in c);
        using OpScope _op = EnterOp(nameof(FlashAttention));
        EnsureKernels();
        using Tensor lengths = new(new TensorShape(batch), DType.I32);
        c.SequenceLengths!.CopyTo(lengths.AsSpan<int>());
        ulong pQ = 0, pK = 0, pV = 0, pLengths = 0, pOut = 0, pLse = 0, pTable = 0;
        bool cachedOutput = false, cachedLse = false;
        DecodePartials partials = default;
        try
        {
            pQ = GpuTransferHelper.CopyToDevice(query);
            pK = GpuTransferHelper.CopyToDevice(key);
            pV = GpuTransferHelper.CopyToDevice(value);
            // The lengths are the host's and change every step: they are uploaded for the call. A caller that issues this
            // for every layer of a step uploads the same array each time; before one does, the lengths should arrive as a
            // tensor its owner replaces, as the page table does.
            // A caller that keeps the lengths on the device (a captured step) hands them over as a tensor its owner rewrites.
            if (c.DeviceSequenceLengths is { } deviceLengths)
            {
                pLengths = GpuTransferHelper.CopyToDevice(deviceLengths);
            }
            else
            {
                pLengths = GpuTransferHelper.CopyToDevice(lengths);
                AttentionEvidence.Observed(AttentionEvidenceKind.StagingCopy, "cuda.flash.decode.lengths", batch * sizeof(int));
            }
            int tableStride = 0, pageShift = 0;
            if (c.KvPages is { } pages)
            {
                pTable = GpuTransferHelper.CopyToDevice(pages.Table);
                tableStride = (int)(pages.Table.ElementCount / batch);
                pageShift = System.Numerics.BitOperations.Log2((uint)pages.PageSize);
            }
            nuint outBytes = GpuTransferHelper.ByteSize(output), lseBytes = lse is null ? 0 : GpuTransferHelper.ByteSize(lse);
            pOut = GpuTransferHelper.AllocateDevice(outBytes);
            if (lse is not null) pLse = GpuTransferHelper.AllocateDevice(lseBytes);
            partials = RentDecodePartials((long)batch * rows * hq, splits, d, "cuda.flash.decode.lengths.partials");
            _kernels!.LaunchFlashDecodeLengths(partials.M, partials.L, partials.Acc, pQ, pK, pV, pLengths, batch, rows, hq, d, hkv, capacity, group,
                c.Mask.Causal, c.Scale, splits, chunk, key.DType, _stream.Handle, pTable, tableStride, pageShift);
            _kernels.LaunchFlashDecodeLengthsCombine(pOut, pLse, partials.M, partials.L, partials.Acc, batch, rows, hq, d, splits, _stream.Handle);
            GpuTransferHelper.CacheActivation(output, pOut, outBytes);
            cachedOutput = true;
            if (lse is not null)
            {
                GpuTransferHelper.CacheActivation(lse, pLse, lseBytes);
                cachedLse = true;
            }
        }
        finally
        {
            ReturnDecodePartials(in partials);
            if (!cachedOutput) GpuTransferHelper.FreeDevice(pOut);
            if (!cachedLse && pLse != 0) GpuTransferHelper.FreeDevice(pLse);
            GpuTransferHelper.FreeDevice(pQ);
            GpuTransferHelper.FreeDevice(pK);
            GpuTransferHelper.FreeDevice(pV);
            GpuTransferHelper.FreeDevice(pLengths);
            GpuTransferHelper.FreeDevice(pTable);
        }
    }

    /// <summary>Fewest one-row sequences the block row (F.11) takes: below a block's 16 rows the per-row decode (F.10) is as fast.</summary>
    private const int PagedPrefillMinRows = 16;

    /// <summary>The paged block row's admission (F.11): one query row per sequence, F32 query, cache and output, lines of distinct
    /// pages (<see cref="AttentionKvPages.DistinctPages"/>) of a power-of-two page size that divides the 32-key tile, a group of at
    /// most 8 query heads, head dim 128 or 256, <c>numerics.pagedPrefillF16</c> on, and <c>numerics.sdpaNoF16</c> (no F16 attention
    /// anywhere) off.</summary>
    private bool PagedPrefillAdmits(in AttentionCall c)
    {
        if (c.KvPages is not { } pages || c.SequenceLengths is null || !pages.DistinctPages || c.Lse is not null || c.DeviceSequenceLengths is not null)
            return false;
        int group = c.KvGroup <= 0 ? 1 : c.KvGroup, size = pages.PageSize;
        return EngineKnobs.PagedPrefillF16.Value && !EngineKnobs.SdpaNoF16.Value && _kernels is { } k && k.PagedPrefillSupports(c.QkHeadDim, group)
            && c.QueryTokens == 1 && c.Batch >= PagedPrefillMinRows && size > 0 && size <= 32 && (size & (size - 1)) == 0 &&
                k.PagedUnionFits(c.KeyTokens / size)
            && pages.Table.ElementCount % c.Batch == 0 && c.Heads == c.KvHeads * group && c.ValueHeadDim == c.QkHeadDim
            && c.Query.DType == DType.F32 && c.Output.DType == DType.F32 && c.Key.DType == DType.F32 && c.Value.DType == DType.F32
            && c.Query.Layout == AttentionLayout.HeadMajor && c.Key.Layout == AttentionLayout.HeadMajor && c.Value.Layout == AttentionLayout.HeadMajor
            && c.Output.Layout == AttentionLayout.TokenMajor && CudaKernels.GridYzFits(c.KvHeads, 1)
            && (pages.HighestPage + 1L) * size <= c.KeyTokens && (long)c.Batch * c.Heads <= int.MaxValue;
    }

    /// <summary>Test hook: whether this device and PTX file serve the paged block row at this head dim and group.</summary>
    internal bool PagedPrefillServedForTest(int headDim, int group) => _kernels is { } k && k.PagedPrefillSupports(headDim, group);

    /// <summary>Test hook: the most pages the union kernel's admission takes (<see cref="CudaKernels.PagedUnionFits"/>, whole bitmap words),
    /// whether one page more is refused, and the pages the kernel lists when launched at that most for 16 one-row sequences that each read
    /// all of their own page (0 to 15, ascending, when it ran).</summary>
    internal unsafe (int Pages, bool NextRefused, int[] Listed) PagedUnionEdgeForTest(int pageSize)
    {
        using OpScope _op = EnterOp();
        EnsureKernels();
        CudaKernels k = _kernels!;
        int words = 0;
        while (k.PagedUnionFits((words + 1) * 32)) words++;
        int pagesHeld = words * 32;
        const int batch = 16, line = 1, maxUnion = 16 * line;
        using Tensor table = new(new TensorShape(batch, line), DType.I32);
        using Tensor lengths = new(new TensorShape(batch), DType.I32);
        for (int b = 0; b < batch; b++)
        {
            table.AsSpan<int>()[b] = b;
            lengths.AsSpan<int>()[b] = pageSize;
        }
        ulong pTable = 0, pLengths = 0, pPages = 0, pMasks = 0, pSlots = 0, pCount = 0, pLast = 0, pLastCount = 0;
        try
        {
            pTable = GpuTransferHelper.CopyToDevice(table);
            pLengths = GpuTransferHelper.CopyToDevice(lengths);
            pPages = GpuTransferHelper.AllocateDevice(maxUnion * sizeof(int));
            pMasks = GpuTransferHelper.AllocateDevice(maxUnion * sizeof(uint));
            pSlots = GpuTransferHelper.AllocateDevice(maxUnion * sizeof(int));
            pCount = GpuTransferHelper.AllocateDevice(sizeof(int));
            pLast = GpuTransferHelper.AllocateDevice(batch * sizeof(int));
            pLastCount = GpuTransferHelper.AllocateDevice(batch * sizeof(int));
            k.LaunchPagedUnion(pPages, pMasks, pSlots, pCount, pLast, pLastCount, pTable, pLengths, batch, line, pageSize, pagesHeld, maxUnion,
                _stream.Handle);
            _stream.Synchronize();
            int count;
            CudaDriverApi.cuMemcpyDtoH((nint)(&count), pCount, sizeof(int)).ThrowOnError();
            int[] listed = new int[Math.Clamp(count, 0, maxUnion)];
            fixed (int* p = listed)
            {
                if (listed.Length > 0) CudaDriverApi.cuMemcpyDtoH((nint)p, pPages, (nuint)(listed.Length * sizeof(int))).ThrowOnError();
            }
            return (pagesHeld, !k.PagedUnionFits(pagesHeld + 1), listed);
        }
        finally
        {
            GpuTransferHelper.FreeDevice(pTable);
            GpuTransferHelper.FreeDevice(pLengths);
            GpuTransferHelper.FreeDevice(pPages);
            GpuTransferHelper.FreeDevice(pMasks);
            GpuTransferHelper.FreeDevice(pSlots);
            GpuTransferHelper.FreeDevice(pCount);
            GpuTransferHelper.FreeDevice(pLast);
            GpuTransferHelper.FreeDevice(pLastCount);
        }
    }

    /// <summary>Many one-row sequences over shared pages (F.11): <see cref="CudaKernels.LaunchPagedUnion"/> lists each 16-row block's
    /// pages, then <see cref="CudaKernels.LaunchPagedPrefill"/> attends each block against them.</summary>
    private unsafe void FlashAttentionPagedPrefill(in AttentionCall c)
    {
        Tensor output = c.Output.Storage, query = c.Query.Storage, key = c.Key.Storage, value = c.Value.Storage;
        AttentionKvPages pages = c.KvPages!.Value;
        int batch = c.Batch, hq = c.Heads, hkv = c.KvHeads, d = c.QkHeadDim, capacity = c.KeyTokens;
        int group = c.KvGroup <= 0 ? 1 : c.KvGroup, line = (int)(pages.Table.ElementCount / batch);
        int blocks = (batch + 15) / 16, maxUnion = 16 * line, pagesHeld = capacity / pages.PageSize;
        using OpScope _op = EnterOp(nameof(FlashAttention));
        EnsureKernels();
        using Tensor lengths = new(new TensorShape(batch), DType.I32);
        c.SequenceLengths!.CopyTo(lengths.AsSpan<int>());
        ulong pQ = 0, pK = 0, pV = 0, pLengths = 0, pOut = 0, pTable = 0, pPages = 0, pMasks = 0, pSlots = 0, pCount = 0, pLast = 0, pLastCount = 0;
        bool cachedOutput = false;
        try
        {
            pQ = GpuTransferHelper.CopyToDevice(query);
            pK = GpuTransferHelper.CopyToDevice(key);
            pV = GpuTransferHelper.CopyToDevice(value);
            pTable = GpuTransferHelper.CopyToDevice(pages.Table);
            pLengths = GpuTransferHelper.CopyToDevice(lengths);
            AttentionEvidence.Observed(AttentionEvidenceKind.StagingCopy, "cuda.flash.prefill.lengths.paged", batch * sizeof(int));
            nuint outBytes = GpuTransferHelper.ByteSize(output);
            pOut = GpuTransferHelper.AllocateDevice(outBytes);
            pPages = GpuTransferHelper.AllocateDevice((nuint)((long)blocks * maxUnion * sizeof(int)));
            pMasks = GpuTransferHelper.AllocateDevice((nuint)((long)blocks * maxUnion * sizeof(uint)));
            pSlots = GpuTransferHelper.AllocateDevice((nuint)((long)blocks * maxUnion * sizeof(int)));
            pCount = GpuTransferHelper.AllocateDevice((nuint)(blocks * sizeof(int)));
            pLast = GpuTransferHelper.AllocateDevice((nuint)(batch * sizeof(int)));
            pLastCount = GpuTransferHelper.AllocateDevice((nuint)(batch * sizeof(int)));
            _kernels!.LaunchPagedUnion(pPages, pMasks, pSlots, pCount, pLast, pLastCount, pTable, pLengths, batch, line, pages.PageSize, pagesHeld,
                maxUnion, _stream.Handle);
            _kernels.LaunchPagedPrefill(pOut, pQ, pK, pV, pPages, pMasks, pSlots, pCount, pLast, pLastCount, batch, hq, hkv, capacity, group,
                pages.PageSize, maxUnion, c.Scale, d, _stream.Handle);
            GpuTransferHelper.CacheActivation(output, pOut, outBytes);
            cachedOutput = true;
        }
        finally
        {
            if (!cachedOutput) GpuTransferHelper.FreeDevice(pOut);
            GpuTransferHelper.FreeDevice(pQ);
            GpuTransferHelper.FreeDevice(pK);
            GpuTransferHelper.FreeDevice(pV);
            GpuTransferHelper.FreeDevice(pTable);
            GpuTransferHelper.FreeDevice(pLengths);
            GpuTransferHelper.FreeDevice(pPages);
            GpuTransferHelper.FreeDevice(pMasks);
            GpuTransferHelper.FreeDevice(pSlots);
            GpuTransferHelper.FreeDevice(pCount);
            GpuTransferHelper.FreeDevice(pLast);
            GpuTransferHelper.FreeDevice(pLastCount);
        }
    }

    /// <summary>True for a key/value cache pair the fused graph-decode scatter kernels can write: both F32, or both F16 with the F16 twins loaded.</summary>
    private bool KvScatterCacheOk(Tensor kCache, Tensor vCache) =>
        kCache.DType == vCache.DType && (kCache.DType == DType.F32 || (kCache.DType == DType.F16 && _kernels is { HasKvScatterF16: true }));
}
