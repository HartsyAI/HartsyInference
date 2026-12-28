namespace HartsyInference.Cuda;

// Causal grouped-query FlashAttention-2 for LLM prefill (Kernels/lm/flash_attn_causal_f16.cu): F16 tensor cores, F32 accumulation.
public sealed partial class CudaKernels
{
    private const string Fa2CausalKernel = "flash_attn_causal_f16";
    private const string KvScatterF16Kernel = "kv_scatter_f16";
    private const string DecodeGqaKernel = "flash_attn_decode_gqa";

    private CudaModule? _fa2Module, _decodeGqaModule, _decodeGqaPagedModule, _decodeLengthsModule, _decodeMergeModule, _kvScatterF16Module, _normFastModule;
    private readonly nint[] _normFast = new nint[6], _addNormFast = new nint[6];   // index log2(K): K = 2, 4, 8, 16, 32 -> 1..5

    /// <summary>Test hook: route the RMSNorm Q8 launchers to the reference kernels even when the fast ones loaded.</summary>
    internal bool ForceReferenceNorm { get; set; }
    private nint _kvScatterQkvF16, _kvScatterQkNormF16, _kvAppendF16Sat, _castF32ToF16Sat;

    /// <summary>True when kv_scatter_f16.ptx loaded its saturating F32-to-F16 cast (the cuDNN SDPA input cast).</summary>
    public bool HasCastF32ToF16Sat => _castF32ToF16Sat != 0;

    /// <summary>True when kv_scatter_f16.ptx loaded: the fused graph-decode scatter kernels for an F16 key/value cache.</summary>
    public bool HasKvScatterF16 => _kvScatterQkvF16 != 0 && _kvScatterQkNormF16 != 0;
    private nint _fa2D128, _fa2D64, _kvToF16;
    private nint _decF32D128, _decF32D64, _decF16D128, _decF16D64;

    /// <summary>True when flash_attn_decode_gqa.ptx loaded.</summary>
    public bool HasDecodeGqa => _decF32D128 != 0 && _decF32D64 != 0 && _decF16D128 != 0 && _decF16D64 != 0;

    private nint _decPagedD128, _decPagedD64;

    /// <summary>True when flash_attn_decode_gqa_paged.ptx loaded: the grouped-query decode kernel that follows a page table.
    /// A build without the file leaves this false, and a paged call is then gathered into a contiguous buffer.</summary>
    public bool HasDecodeGqaPaged => _decPagedD128 != 0 && _decPagedD64 != 0;

    // Index: cache type (0 = F32, 1 = F16, 2 = BF16) * 2 + (head dim 128 ? 0 : 1).
    private readonly nint[] _decLengths = new nint[6];

    /// <summary>The head-dim-256 entry points of the lengths decode, one a cache type (F32, F16, BF16); zero where the PTX
    /// file was built before them or the device cannot give a block their shared memory.</summary>
    private readonly nint[] _decLengths256 = new nint[3];
    private nint _decLengthsCombine;

    /// <summary>True when flash_attn_decode_lengths.ptx loaded: the grouped-query decode that takes a key length per sequence
    /// and returns the LSE, over an F32 cache at least. A build without the file leaves this false, and such a call is then
    /// refused.</summary>
    public bool HasDecodeLengths => _decLengthsCombine != 0 && _decLengths[0] != 0 && _decLengths[1] != 0;

    /// <summary>Whether the loaded lengths decode reads keys and values of <paramref name="cache"/>: F32, and F16 and BF16
    /// when the PTX file has those entry points. A file built before them leaves the half types unread, and a call over
    /// such a cache is then refused; the F32 kernel and the rest of the backend are unaffected.</summary>
    public bool DecodeLengthsReads(HartsyInference.Core.Tensors.DType cache)
    {
        int type = DecodeLengthsCacheIndex(cache);
        return type >= 0 && _decLengths[type * 2] != 0 && _decLengths[type * 2 + 1] != 0;
    }

    /// <summary>Whether the loaded lengths decode serves this head dim, group and cache type: 64 and 128 where the cache
    /// type's entry points loaded, and 256 where that one did and the device gives a block its shared memory. Head dim
    /// 256 is this kernel's alone: the single-length and paged decodes stay at 64 and 128 (<see cref="DecodeGqaSupports"/>),
    /// so the two rules are not one.</summary>
    public bool DecodeLengthsSupports(int d, int group, HartsyInference.Core.Tensors.DType cache)
    {
        int type = DecodeLengthsCacheIndex(cache);
        if (type < 0 || group < 1 || group > 16) return false;
        return d == 256 ? _decLengths256[type] != 0 : (d == 128 || d == 64) && DecodeLengthsReads(cache);
    }

    private static int DecodeLengthsCacheIndex(HartsyInference.Core.Tensors.DType cache) =>
        cache == HartsyInference.Core.Tensors.DType.F32 ? 0 : cache == HartsyInference.Core.Tensors.DType.F16 ? 1
        : cache == HartsyInference.Core.Tensors.DType.BF16 ? 2 : -1;

    private nint _decMerge;

    /// <summary>True when flash_attn_decode_merge.ptx loaded: the speculative-decode merge. A build without the file leaves
    /// this false, and a merge is then refused.</summary>
    public bool HasDecodeMerge => _decMerge != 0;

    /// <summary>Head dimension and query-head group the grouped-query decode kernel is built for.</summary>
    public static bool DecodeGqaSupports(int d, int group) => (d == 128 || d == 64) && group >= 1 && group <= 16;

    /// <summary>Dynamic shared memory of one decode block: the query heads, a K tile (padded rows), a V tile and the probabilities.</summary>
    private static int DecodeSharedBytes(int d, int kvGroup, bool f16Kv) =>
        (Math.Min(kvGroup, 16) * d + 8 * 32) * sizeof(float) + (32 * (d + 4) + 32 * d) * (f16Kv ? sizeof(ushort) : sizeof(float));

    /// <summary>True when flash_attn_causal_f16.ptx loaded and the device has the m16n8k16 F16 tensor-core instruction (sm_80 and later).</summary>
    public bool HasFa2Causal => _fa2D128 != 0 && _fa2D64 != 0 && _kvToF16 != 0 && CudaArch.HasMmaK16(Sm);

    /// <summary>Checks the three PTX targets required for F16 KV without creating a CUDA context.</summary>
    internal static bool HasF16KvModules(string directory, int sm) =>
        EligiblePtxPath(directory, Fa2CausalKernel, sm) is not null
        && EligiblePtxPath(directory, KvScatterF16Kernel, sm) is not null
        && EligiblePtxPath(directory, DecodeGqaKernel, sm) is not null;

    private void LoadFa2Kernels()
    {
        // Each module gates on its own load. A missing FA2 module (sm_80-only, so no Turing build) must not skip the modules
        // below it, which Turing runs and the F16 KV cache and cuDNN rows depend on.
        string path = Ptx(Fa2CausalKernel);
        if (CanLoad(path))
        {
            _fa2Module = LoadOwnedModule(path);
            _fa2D128 = _fa2Module.GetFunction("lm_fa2_causal_d128");
            _fa2D64 = _fa2Module.GetFunction("lm_fa2_causal_d64");
            _kvToF16 = _fa2Module.GetFunction("lm_kv_to_f16");
        }
        string scatter = Ptx(KvScatterF16Kernel);
        if (CanLoad(scatter))
        {
            _kvScatterF16Module = LoadOwnedModule(scatter);
            _kvScatterQkvF16 = _kvScatterF16Module.GetFunction("lm_qkv_rope_scatter_f16kv");
            _kvScatterQkNormF16 = _kvScatterF16Module.GetFunction("lm_qknorm_rope_scatter_f16kv");
            _kvAppendF16Sat = _kvScatterF16Module.GetFunction("lm_kv_append_f16_sat");
            // A kv_scatter_f16.ptx built before this entry point lacks it: leave the handle at zero so HasCastF32ToF16Sat is false
            // and the cuDNN SDPA path declines, instead of failing the whole backend's construction.
            try { _castF32ToF16Sat = _kvScatterF16Module.GetFunction("cast_f32_to_f16_sat"); }
            catch (CudaException) { _castF32ToF16Sat = 0; }
        }
        string normFast = Ptx("lm_norm_q8_fast");
        if (CanLoad(normFast))
        {
            _normFastModule = LoadOwnedModule(normFast);
            for (int log = 1; log <= 5; log++)
            {
                _normFast[log] = _normFastModule.GetFunction($"lm_rmsnorm_q8_1_fast_k{1 << log}");
                _addNormFast[log] = _normFastModule.GetFunction($"lm_add_rmsnorm_q8_1_fast_k{1 << log}");
            }
        }
        string decode = Ptx(DecodeGqaKernel);
        if (CanLoad(decode))
        {
            _decodeGqaModule = LoadOwnedModule(decode);
            _decF32D128 = _decodeGqaModule.GetFunction("lm_fa_decode_gqa_f32_d128");
            _decF32D64 = _decodeGqaModule.GetFunction("lm_fa_decode_gqa_f32_d64");
            _decF16D128 = _decodeGqaModule.GetFunction("lm_fa_decode_gqa_f16_d128");
            _decF16D64 = _decodeGqaModule.GetFunction("lm_fa_decode_gqa_f16_d64");
        }
        string paged = Ptx("flash_attn_decode_gqa_paged");
        if (CanLoad(paged))
        {
            _decodeGqaPagedModule = LoadOwnedModule(paged);
            _decPagedD128 = _decodeGqaPagedModule.GetFunction("lm_fa_decode_gqa_paged_f32_d128");
            _decPagedD64 = _decodeGqaPagedModule.GetFunction("lm_fa_decode_gqa_paged_f32_d64");
        }
        string lengths = Ptx("flash_attn_decode_lengths");
        if (CanLoad(lengths))
        {
            _decodeLengthsModule = LoadOwnedModule(lengths);
            string[] types = ["f32", "f16", "bf16"];
            for (int t = 0; t < types.Length; t++)
            {
                // The half-type entry points came after the F32 ones: a PTX file built before them lacks them, and their
                // handles then stay at zero instead of failing the backend's construction. The F32 ones are required.
                string d128 = $"lm_fa_decode_lengths_{types[t]}_d128", d64 = $"lm_fa_decode_lengths_{types[t]}_d64";
                _decLengths[t * 2] = t == 0 ? _decodeLengthsModule.GetFunction(d128) : _decodeLengthsModule.TryGetFunction(d128);
                _decLengths[t * 2 + 1] = t == 0 ? _decodeLengthsModule.GetFunction(d64) : _decodeLengthsModule.TryGetFunction(d64);
                // Head dim 256 came later still, and its block needs more shared memory than a kernel gets without
                // asking. The opt-in is sized for the largest group; a device that cannot give it leaves the handle
                // at zero, and a call at 256 over that cache type is then refused.
                nint d256 = _decodeLengthsModule.TryGetFunction($"lm_fa_decode_lengths_{types[t]}_d256");
                int shared = DecodeSharedBytes(256, 16, f16Kv: t != 0);
                // CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8. A driver that refuses the opt-in leaves the
                // handle at zero like the other cases: the backend still loads, and the call is refused.
                if (d256 != 0 && shared <= MaxDynamicSharedBytes && CudaDriverApi.cuFuncSetAttribute(d256, 8, shared) == 0)
                    _decLengths256[t] = d256;
            }
            _decLengthsCombine = _decodeLengthsModule.GetFunction("lm_fa_decode_lengths_combine");
        }
        string pagedPrefill = Ptx("flash_attn_paged_prefill_f16");
        if (CanLoad(pagedPrefill) && CudaArch.HasMmaK16(Sm))
        {
            _pagedPrefillModule = LoadOwnedModule(pagedPrefill);
            _pagedUnion = _pagedPrefillModule.GetFunction("lm_paged_union");
            // CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES = 1: the static shared memory of the function as the driver loaded it.
            if (CudaDriverApi.cuFuncGetAttribute(out int staticShared, 1, _pagedUnion) == 0) _pagedUnionStaticShared = (staticShared + 15) & ~15;
            // Head dim 256 at a group of 8 stages 67.5 KB of queries, past what a kernel gets without asking: the opt-in is sized
            // for the largest group, and a device that cannot give it leaves the handle at zero (the call goes to F.10).
            foreach ((int d, int slot) in new[] { (256, 0), (128, 1) })
            {
                nint fn = _pagedPrefillModule.TryGetFunction($"lm_fa2_paged_prefill_d{d}");
                int shared = PagedPrefillSharedBytes(d, 8);
                if (fn != 0 && shared <= MaxDynamicSharedBytes && CudaDriverApi.cuFuncSetAttribute(fn, 8, shared) == 0) _pagedPrefill[slot] = fn;
            }
        }
        string merge = Ptx("flash_attn_decode_merge");
        if (CanLoad(merge))
        {
            _decodeMergeModule = LoadOwnedModule(merge);
            _decMerge = _decodeMergeModule.GetFunction("lm_fa_decode_merge_f32");
        }
    }

    /// <summary>Head dimensions the kernel is built for.</summary>
    public static bool Fa2SupportsHeadDim(int d) => d == 64 || d == 128;

    private CudaModule? _pagedPrefillModule;
    private nint _pagedUnion;
    private readonly nint[] _pagedPrefill = new nint[2];   // head dim 256, 128

    /// <summary>Whether flash_attn_paged_prefill_f16.ptx serves a block of one-row sequences at this head dim and query-head group
    /// (one warp per query head, at most 8), on a device with the m16n8k16 F16 instruction and the shared memory it needs.</summary>
    public bool PagedPrefillSupports(int d, int group) =>
        _pagedUnion != 0 && group >= 1 && group <= 8 && (d == 256 ? _pagedPrefill[0] != 0 : d == 128 && _pagedPrefill[1] != 0);

    /// <summary>Dynamic shared memory of one paged block: the group's staged query rows, or a key and a value tile of 32 rows, at the
    /// padded stride, whichever is larger.</summary>
    private static int PagedPrefillSharedBytes(int d, int group) => Math.Max(group * 16, 2 * 32) * (d + 8) * sizeof(ushort);

    /// <summary>Dynamic shared memory of the union kernel for a cache of <paramref name="pagesHeld"/> pages: one bit per page, in words.</summary>
    public static int PagedUnionSharedBytes(int pagesHeld) => 2 * ((pagesHeld + 31) / 32) * sizeof(uint);

    /// <summary>Static shared memory lm_paged_union declares in flash_attn_paged_prefill_f16.cu (<c>int total</c> and <c>int chunk[256]</c>),
    /// for a driver that does not report the loaded function's.</summary>
    private const int PagedUnionStaticSharedFallback = (1 + 256) * sizeof(int);

    /// <summary>Shared memory the union kernel holds before its dynamic bytes: its static block (read from the loaded function), rounded up
    /// to the 16-byte boundary the dynamic block starts at (<c>pp_bits</c> is declared <c>.align 16</c>).</summary>
    private int _pagedUnionStaticShared = (PagedUnionStaticSharedFallback + 15) & ~15;

    /// <summary>Whether the union kernel fits the default per-block shared memory it launches under (no opt-in is set on it), static, its
    /// alignment and dynamic together. A cache past that is not admitted to the block row, and its calls stay on F.10.</summary>
    public bool PagedUnionFits(int pagesHeld) => PagedUnionSharedBytes(pagesHeld) <= DefaultDynamicSharedBytes - _pagedUnionStaticShared;

    /// <summary>Lists each 16-row block's pages (ascending, with one bit per row that reads each) and each row's last page and how
    /// many of its slots the row reads.</summary>
    public unsafe void LaunchPagedUnion(ulong unionPages, ulong unionMask, ulong unionSlots, ulong unionCount, ulong rowLast,
        ulong rowLastCount, ulong table,
        ulong lengths, int batch, int line, int pageSize, int pagesHeld, int maxUnion, nint stream)
    {
        if (_pagedUnion == 0) throw new InvalidOperationException("flash_attn_paged_prefill_f16.ptx not present in the Ptx folder.");
        ulong pA = unionPages, mA = unionMask, sA = unionSlots, cA = unionCount, lA = rowLast, lcA = rowLastCount, tA = table, lenA = lengths;
        int bA = batch, lineA = line, sizeA = pageSize, heldA = pagesHeld, maxA = maxUnion;
        void** a = stackalloc void*[13];
        a[0] = &pA; a[1] = &mA; a[2] = &sA; a[3] = &cA; a[4] = &lA; a[5] = &lcA; a[6] = &tA; a[7] = &lenA; a[8] = &bA; a[9] = &lineA;
        a[10] = &sizeA; a[11] = &heldA; a[12] = &maxA;
        CudaDriverApi.cuLaunchKernel(_pagedUnion, (uint)((batch + 15) / 16), 1, 1, 256, 1, 1, (uint)PagedUnionSharedBytes(pagesHeld),
            stream, (nint)a, 0)
            .ThrowOnError();
    }

    /// <summary>Attends each 16-row block against the pages <see cref="LaunchPagedUnion"/> listed: one block per (row block, KV head),
    /// one warp per query head of the group.</summary>
    public unsafe void LaunchPagedPrefill(ulong output, ulong q, ulong k, ulong v, ulong unionPages, ulong unionMask, ulong unionSlots,
        ulong unionCount,
        ulong rowLast, ulong rowLastCount, int batch, int hq, int hkv, int poolRows, int kvGroup, int pageSize, int maxUnion, float scale, int d,
        nint stream)
    {
        nint fn = d == 256 ? _pagedPrefill[0] : d == 128 ? _pagedPrefill[1] : 0;
        if (fn == 0 || !PagedPrefillSupports(d, kvGroup))
            throw new InvalidOperationException($"flash_attn_paged_prefill_f16 has no kernel for head dim {d}, group {kvGroup}.");
        ulong oA = output, qA = q, kA = k, vA = v, pA = unionPages, mA = unionMask, sA = unionSlots, cA = unionCount, lA = rowLast,
            lcA = rowLastCount;
        int bA = batch, hqA = hq, hkvA = hkv, lkA = poolRows, gA = kvGroup, sizeA = pageSize, maxA = maxUnion;
        float scaleA = scale;
        void** a = stackalloc void*[18];
        a[0] = &oA; a[1] = &qA; a[2] = &kA; a[3] = &vA; a[4] = &pA; a[5] = &mA; a[6] = &sA; a[7] = &cA; a[8] = &lA; a[9] = &lcA;
        a[10] = &bA; a[11] = &hqA; a[12] = &hkvA; a[13] = &lkA; a[14] = &gA; a[15] = &sizeA; a[16] = &maxA; a[17] = &scaleA;
        CudaDriverApi.cuLaunchKernel(fn, (uint)((batch + 15) / 16), (uint)hkv, 1, (uint)(32 * kvGroup), 1, 1,
            (uint)PagedPrefillSharedBytes(d, kvGroup), stream, (nint)a, 0).ThrowOnError();
    }

    /// <summary>The device limit on a grid's y and z extents.</summary>
    public const int MaxGridYz = 65_535;

    /// <summary>Whether a launch's grid y and z extents stay inside <see cref="MaxGridYz"/>.</summary>
    public static bool GridYzFits(long y, long z) => y is > 0 and <= MaxGridYz && z is > 0 and <= MaxGridYz;

    /// <summary>Whether <see cref="LaunchKvToF16"/>'s grid covers <paramref name="kvLen"/> positions of <paramref name="d"/> dims.</summary>
    public static bool KvToF16GridFits(long kvLen, long d) => (kvLen * d / 4 + 255) / 256 <= MaxGridYz;

    /// <summary>Dynamic shared memory of one block: a key tile and a value tile of 64 rows at the padded stride.</summary>
    private static int Fa2SharedBytes(int d) => 2 * 64 * (d + 8) * sizeof(ushort);

    /// <summary>Attention of a query block against F16 keys and values with a causal (and optional sliding-window) mask.</summary>
    /// <param name="keyStride">Sequence stride (positions) of the key and value buffers; only the first <paramref name="kvLen"/> are read.</param>
    public unsafe void LaunchFa2Causal(ulong output, ulong q, ulong k, ulong v, int b, int hq, int tq, int d, int hkv, int keyStride,
        int kvLen, int kvGroup, int qOffset, float scale, int window, nint stream)
    {
        nint fn = d == 128 ? _fa2D128 : _fa2D64;
        if (fn == 0 || !Fa2SupportsHeadDim(d)) throw new InvalidOperationException($"flash_attn_causal_f16 has no kernel for head dim {d}.");
        ulong oA = output, qA = q, kA = k, vA = v;
        int hqA = hq, tqA = tq, hkvA = hkv, lkA = keyStride, kvLenA = kvLen, groupA = kvGroup, offA = qOffset, winA = window;
        float scaleA = scale;
        void** a = stackalloc void*[13];
        a[0] = &oA; a[1] = &qA; a[2] = &kA; a[3] = &vA; a[4] = &hqA; a[5] = &tqA; a[6] = &hkvA; a[7] = &lkA; a[8] = &kvLenA;
        a[9] = &groupA; a[10] = &offA; a[11] = &scaleA; a[12] = &winA;
        CudaDriverApi.cuLaunchKernel(fn, (uint)((tq + 63) / 64), (uint)hq, (uint)b, 128, 1, 1, (uint)Fa2SharedBytes(d), stream, (nint)a, 0)
            .ThrowOnError();
    }

    /// <summary>Tight F16 copy of the first <paramref name="kvLen"/> positions of an F32 key/value cache laid out [rows, keyStride, d].</summary>
    public unsafe void LaunchKvToF16(ulong dstK, ulong dstV, ulong srcK, ulong srcV, int rows, int kvLen, int keyStride, int d, nint stream)
    {
        if (_kvToF16 == 0) throw new InvalidOperationException("flash_attn_causal_f16.ptx not present in the Ptx folder.");
        ulong dk = dstK, dv = dstV, sk = srcK, sv = srcV;
        int kvA = kvLen, lkA = keyStride, dA = d;
        void** a = stackalloc void*[7];
        a[0] = &dk; a[1] = &dv; a[2] = &sk; a[3] = &sv; a[4] = &kvA; a[5] = &lkA; a[6] = &dA;
        long per = (long)kvLen * d / 4;
        CudaDriverApi.cuLaunchKernel(_kvToF16, (uint)rows, (uint)((per + 255) / 256), 1, 256, 1, 1, 0, stream, (nint)a, 0).ThrowOnError();
    }

    /// <summary>Partial online-softmax states of one decode row per sequence, one block per (split, KV head, sequence); merge them with the flash-attention combine kernel.</summary>
    /// <param name="devicePos">Device pointer to {kvLen, qOffset} for graph replay, or 0 to use the host values.</param>
    public unsafe void LaunchFlashDecodeGqa(ulong partialM, ulong partialL, ulong partialAcc, ulong q, ulong k, ulong v, int b, int hq, int d,
        int hkv, int keyStride, int kvLen, int kvGroup, int qOffset, float scale, float softcap, int window, int splits, int chunk,
        ulong devicePos, bool f16Kv, nint stream)
    {
        nint fn = f16Kv ? (d == 128 ? _decF16D128 : _decF16D64) : (d == 128 ? _decF32D128 : _decF32D64);
        if (fn == 0 || !DecodeGqaSupports(d, kvGroup)) throw new InvalidOperationException($"flash_attn_decode_gqa has no kernel for head dim {d}, group {kvGroup}.");
        ulong mA = partialM, lA = partialL, accA = partialAcc, qA = q, posA = devicePos, kA = k, vA = v;
        int hqA = hq, hkvA = hkv, lkA = keyStride, kvLenA = kvLen, groupA = kvGroup, offA = qOffset, winA = window, gA = splits, chunkA = chunk;
        float scaleA = scale, capA = softcap;
        void** a = stackalloc void*[18];
        a[0] = &mA; a[1] = &lA; a[2] = &accA; a[3] = &qA; a[4] = &hqA; a[5] = &hkvA; a[6] = &lkA; a[7] = &kvLenA; a[8] = &groupA;
        a[9] = &offA; a[10] = &scaleA; a[11] = &capA; a[12] = &winA; a[13] = &gA; a[14] = &chunkA; a[15] = &posA; a[16] = &kA; a[17] = &vA;
        CudaDriverApi.cuLaunchKernel(fn, (uint)splits, (uint)hkv, (uint)b, 256, 1, 1, (uint)DecodeSharedBytes(d, kvGroup, f16Kv), stream, (nint)a, 0).ThrowOnError();
    }

    /// <summary><see cref="LaunchFlashDecodeGqa"/> for one sequence whose F32 keys and values are rows of page buffers:
    /// row <c>r</c> is buffer row <c>(pageTable[r >> pageShift] << pageShift) + (r mod pageSize)</c>.</summary>
    /// <param name="poolRows">Rows of each head in the page buffers.</param>
    /// <param name="pageTable">Device pointer to the sequence's I32 page table.</param>
    /// <param name="pageShift">log2 of the page size.</param>
    public unsafe void LaunchFlashDecodeGqaPaged(ulong partialM, ulong partialL, ulong partialAcc, ulong q, ulong k, ulong v, int hq, int d,
        int hkv, int poolRows, int kvLen, int kvGroup, int qOffset, float scale, float softcap, int window, int splits, int chunk,
        ulong pageTable, int pageShift, nint stream)
    {
        nint fn = d == 128 ? _decPagedD128 : _decPagedD64;
        if (fn == 0 || !DecodeGqaSupports(d, kvGroup)) throw new InvalidOperationException($"flash_attn_decode_gqa_paged has no kernel for head dim {d}, group {kvGroup}.");
        ulong mA = partialM, lA = partialL, accA = partialAcc, qA = q, tableA = pageTable, kA = k, vA = v;
        int hqA = hq, hkvA = hkv, lkA = poolRows, kvLenA = kvLen, groupA = kvGroup, offA = qOffset, winA = window, gA = splits, chunkA = chunk;
        int shiftA = pageShift;
        float scaleA = scale, capA = softcap;
        void** a = stackalloc void*[19];
        a[0] = &mA; a[1] = &lA; a[2] = &accA; a[3] = &qA; a[4] = &hqA; a[5] = &hkvA; a[6] = &lkA; a[7] = &kvLenA; a[8] = &groupA;
        a[9] = &offA; a[10] = &scaleA; a[11] = &capA; a[12] = &winA; a[13] = &gA; a[14] = &chunkA; a[15] = &tableA; a[16] = &shiftA;
        a[17] = &kA; a[18] = &vA;
        CudaDriverApi.cuLaunchKernel(fn, (uint)splits, (uint)hkv, 1, 256, 1, 1, (uint)DecodeSharedBytes(d, kvGroup, f16Kv: false), stream, (nint)a, 0).ThrowOnError();
    }

    /// <summary>Partial states of a decode whose sequences have their own key lengths: one block per (split, KV head, sequence
    /// and query row). Query row <c>r</c> of sequence <c>b</c> reads the first <c>min(lengths[b], capacity)</c> rows of its
    /// cache, or under the causal rule the rows up to position <c>length − rows + r</c>.</summary>
    /// <param name="lengths">Device pointer to one I32 length per sequence.</param>
    /// <param name="cache">The type of the keys and values: F32, F16 or BF16.</param>
    /// <param name="pageTable">0 for in-place rows; else a device I32 table <c>[batch, tableStride]</c> through which every sequence
    /// reads the one shared page buffer (<c>k</c>, <c>v</c> of batch 1) in pages of <c>1 &lt;&lt; pageShift</c> rows.</param>
    public unsafe void LaunchFlashDecodeLengths(ulong partialM, ulong partialL, ulong partialAcc, ulong q, ulong k, ulong v, ulong lengths,
        int batch, int rows, int hq, int d, int hkv, int capacity, int kvGroup, bool causal, float scale, int splits, int chunk,
        HartsyInference.Core.Tensors.DType cache, nint stream, ulong pageTable = 0, int tableStride = 0, int pageShift = 0)
    {
        int type = DecodeLengthsCacheIndex(cache);
        nint fn = type < 0 ? 0 : d == 256 ? _decLengths256[type] : _decLengths[type * 2 + (d == 128 ? 0 : 1)];
        if (fn == 0 || !DecodeLengthsSupports(d, kvGroup, cache))
            throw new InvalidOperationException($"flash_attn_decode_lengths has no kernel for head dim {d}, group {kvGroup}, a {cache} cache.");
        ulong mA = partialM, lA = partialL, accA = partialAcc, qA = q, lenA = lengths, kA = k, vA = v, tableA = pageTable;
        int hqA = hq, hkvA = hkv, lkA = capacity, sA = rows, groupA = kvGroup, causalA = causal ? 1 : 0, gA = splits, chunkA = chunk;
        int strideA = tableStride, shiftA = pageShift;
        float scaleA = scale;
        void** a = stackalloc void*[19];
        a[0] = &mA; a[1] = &lA; a[2] = &accA; a[3] = &qA; a[4] = &hqA; a[5] = &hkvA; a[6] = &lkA; a[7] = &lenA; a[8] = &sA;
        a[9] = &groupA; a[10] = &causalA; a[11] = &scaleA; a[12] = &gA; a[13] = &chunkA; a[14] = &kA; a[15] = &vA; a[16] = &tableA;
        a[17] = &strideA; a[18] = &shiftA;
        CudaDriverApi.cuLaunchKernel(fn, (uint)splits, (uint)hkv, (uint)(batch * rows), 256, 1, 1,
            (uint)DecodeSharedBytes(d, kvGroup, f16Kv: type != 0), stream, (nint)a, 0).ThrowOnError();
    }

    /// <summary>Merges the partial states <see cref="LaunchFlashDecodeLengths"/> wrote: the output as <c>[B, S, Hq × D]</c> and,
    /// when <paramref name="lse"/> is not 0, each row's LSE as <c>[B, Hq, S]</c>.</summary>
    public unsafe void LaunchFlashDecodeLengthsCombine(ulong output, ulong lse, ulong partialM, ulong partialL, ulong partialAcc, int batch,
        int rows, int hq, int d, int splits, nint stream)
    {
        if (_decLengthsCombine == 0) throw new InvalidOperationException("flash_attn_decode_lengths.ptx not present in the Ptx folder.");
        ulong oA = output, lseA = lse, mA = partialM, lA = partialL, accA = partialAcc;
        int hqA = hq, sA = rows, dA = d, gA = splits;
        void** a = stackalloc void*[9];
        a[0] = &oA; a[1] = &lseA; a[2] = &mA; a[3] = &lA; a[4] = &accA; a[5] = &hqA; a[6] = &sA; a[7] = &dA; a[8] = &gA;
        CudaDriverApi.cuLaunchKernel(_decLengthsCombine, (uint)((long)batch * rows * hq), 1, 1, (uint)d, 1, 1, 0, stream, (nint)a, 0).ThrowOnError();
    }

    /// <summary>The speculative-decode merge: one block per output row, in the <c>[B, S, Hq × D]</c> output's order.</summary>
    /// <param name="mask">Device pointer to one I32 mask per step row.</param>
    public unsafe void LaunchFlashDecodeMerge(ulong merged, ulong prefix, ulong lse, ulong q, ulong k, ulong v, ulong mask, int batch, int rows,
        int hq, int hkv, int d, float scale, nint stream)
    {
        if (_decMerge == 0) throw new InvalidOperationException("flash_attn_decode_merge.ptx not present in the Ptx folder.");
        ulong mA = merged, pA = prefix, lseA = lse, qA = q, kA = k, vA = v, maskA = mask;
        int hqA = hq, hkvA = hkv, sA = rows, dA = d;
        float scaleA = scale;
        void** a = stackalloc void*[12];
        a[0] = &mA; a[1] = &pA; a[2] = &lseA; a[3] = &qA; a[4] = &kA; a[5] = &vA; a[6] = &maskA; a[7] = &hqA; a[8] = &hkvA; a[9] = &sA;
        a[10] = &dA; a[11] = &scaleA;
        CudaDriverApi.cuLaunchKernel(_decMerge, (uint)((long)batch * rows * hq), 1, 1, 32, 1, 1, 0, stream, (nint)a, 0).ThrowOnError();
    }

    /// <summary>Fused graph-decode QKV epilogue writing an F16 key/value cache (q stays F32).</summary>
    public unsafe void LaunchQkvRopeScatterF16Kv(ulong qOut, ulong kCache, ulong vCache, ulong qIn, ulong kIn, ulong vIn,
        ulong cos, ulong sin, int nq, int nkv, int headDim, int rotaryDim, bool interleaved, int maxSeq, ulong devicePos, nint stream)
    {
        ulong qA = qOut, kA = kCache, vA = vCache, qiA = qIn, kiA = kIn, viA = vIn, cA = cos, sA = sin, dpA = devicePos;
        uint nqA = (uint)nq, nkvA = (uint)nkv, dA = (uint)headDim, rdA = (uint)rotaryDim, msA = (uint)maxSeq;
        int ilA = interleaved ? 1 : 0;
        void** args = stackalloc void*[15];
        args[0] = &qA; args[1] = &kA; args[2] = &vA; args[3] = &qiA; args[4] = &kiA; args[5] = &viA;
        args[6] = &cA; args[7] = &sA;
        args[8] = &nqA; args[9] = &nkvA; args[10] = &dA; args[11] = &rdA; args[12] = &ilA; args[13] = &msA; args[14] = &dpA;
        long total = ((long)nq + 2L * nkv) * headDim;
        uint grid = (uint)((total + BlockSize - 1) / BlockSize);
        CudaDriverApi.cuLaunchKernel(_kvScatterQkvF16, grid, 1, 1, BlockSize, 1, 1, 0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>Fused per-head QK-norm + RoPE + scatter into an F16 key/value cache (q stays F32).</summary>
    public unsafe void LaunchQkNormRopeScatterF16Kv(ulong qOut, ulong kCache, ulong vCache, ulong qIn, ulong kIn, ulong vIn,
        ulong qNormW, ulong kNormW, ulong cos, ulong sin, int nq, int nkv, int headDim, int rotaryDim,
        bool interleaved, float eps, int maxSeq, ulong devicePos, nint stream)
    {
        ulong qA = qOut, kA = kCache, vA = vCache, qiA = qIn, kiA = kIn, viA = vIn, qwA = qNormW, kwA = kNormW,
            cA = cos, sA = sin, dpA = devicePos;
        uint nqA = (uint)nq, nkvA = (uint)nkv, dA = (uint)headDim, rdA = (uint)rotaryDim, msA = (uint)maxSeq;
        int ilA = interleaved ? 1 : 0;
        float epsA = eps;
        void** args = stackalloc void*[18];
        args[0] = &qA; args[1] = &kA; args[2] = &vA; args[3] = &qiA; args[4] = &kiA; args[5] = &viA;
        args[6] = &qwA; args[7] = &kwA; args[8] = &cA; args[9] = &sA;
        args[10] = &nqA; args[11] = &nkvA; args[12] = &dA; args[13] = &rdA; args[14] = &ilA;
        args[15] = &epsA; args[16] = &msA; args[17] = &dpA;
        uint grid = (uint)(nq + 2 * nkv);
        uint sharedMem = BlockSize * sizeof(float);
        CudaDriverApi.cuLaunchKernel(_kvScatterQkNormF16, grid, 1, 1, BlockSize, 1, 1, sharedMem, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>The fast-kernel table slot for a row of <paramref name="normDim"/> elements, or 0 when the row is not 256 * 2^j, j in 1..5, or the fast kernels are off.</summary>
    private int NormFastSlot(int normDim)
    {
        if (ForceReferenceNorm || !HartsyInference.Core.Configuration.EngineKnobs.NormFast.Value || normDim % 256 != 0) return 0;
        int k = normDim / 256;
        if (k < 2 || k > 32 || (k & (k - 1)) != 0) return 0;
        int log = System.Numerics.BitOperations.Log2((uint)k);
        return _normFast[log] != 0 && _addNormFast[log] != 0 ? log : 0;
    }
}
