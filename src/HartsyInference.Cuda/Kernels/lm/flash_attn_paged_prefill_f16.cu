// Paged attention with a key length per sequence, for many one-row sequences whose page lines overlap: a sparse selection's
// prefill, where each query row is a sequence reading its own selected pages (docs/ATTENTION_CONTRACT.md §2, paged keys with
// sequence lengths, lines of distinct pages). F16 tensor cores (mma.sync m16n8k16) with F32 accumulation and the online softmax in
// registers, as flash_attn_causal_f16.cu.
//
// Rows are taken 16 at a time (a row block): lm_paged_union lists the UNION of the pages the block's rows read, in ascending page
// order, with one bit per row saying which rows read each page, and each row's last page and how many of its slots the row reads
// (the line's last page may be partial). lm_fa2_paged_prefill then walks the union in tiles of 32 keys; one warp per query head of
// the KV head's group computes its 16 rows, each row masked to its own pages and to its last page's slots.
//
// Q:   [B, Hq, D] F32 (B sequences of one query row each).   out: [B, Hq, D] F32.
// K/V: [1, Hkv, Lk, D] F32 page buffers; a page is pageSize consecutive buffer rows.
// table: [B, line] I32, row b's pages in order; lengths: [B] I32, row b reads its first lengths[b] keys through its line.
// A row with no key writes zeros.
//
// Build: ../lm/build.sh (sm_80 and later: m16n8k16 F16 MMA).

#include <cuda_fp16.h>
#if defined(__CUDACC_RTC__)
typedef unsigned int uint32_t;
#else
#include <stdint.h>
#endif

#define PP_ROWS 16
#define PP_BC 32
#define PP_PAD 8
#define PP_NEG_INF (-3.402823466e+38f)
#define PP_UNION_THREADS 256

__device__ __forceinline__ void pp_ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p)
{
    const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}

__device__ __forceinline__ void pp_ldmatrix_x4_trans(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p)
{
    const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}

__device__ __forceinline__ void pp_mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1)
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t pp_half2(float lo, float hi)
{
    lo = lo > 65504.0f ? 65504.0f : (lo < -65504.0f ? -65504.0f : lo);
    hi = hi > 65504.0f ? 65504.0f : (hi < -65504.0f ? -65504.0f : hi);
    __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&h);
}

// The pages a row reads: the first ceil(length / pageSize) entries of its line, clamped to the line.
__device__ __forceinline__ int pp_row_pages(int length, int pageSize, int line)
{
    if (length <= 0) return 0;
    const int n = (length + pageSize - 1) / pageSize;
    return n < line ? n : line;
}

// One block per row block. unionPages / unionMask / unionSlots: [blocks, maxUnion] (unionSlots: how many of the page's leading slots
// any row of the block reads; the slots past them may never have been written and are staged as zeros); unionCount: [blocks];
// rowLast / rowLastCount: [B].
// Dynamic shared memory: 2 * words uint32 (the page bitmap and each word's rank), words = ceil(pagesHeld / 32).
extern "C" __global__ void __launch_bounds__(PP_UNION_THREADS) lm_paged_union(
    int* __restrict__ unionPages, unsigned int* __restrict__ unionMask, int* __restrict__ unionSlots, int* __restrict__ unionCount,
    int* __restrict__ rowLast, int* __restrict__ rowLastCount,
    const int* __restrict__ table, const int* __restrict__ lengths, int B, int line, int pageSize, int pagesHeld, int maxUnion)
{
    extern __shared__ unsigned int pp_bits[];
    const int words = (pagesHeld + 31) >> 5;
    unsigned int* rank = pp_bits + words;
    __shared__ int total;
    const int blk = blockIdx.x;
    const int b0 = blk * PP_ROWS;
    const int tid = threadIdx.x;

    for (int w = tid; w < words; w += PP_UNION_THREADS) pp_bits[w] = 0u;
    __syncthreads();
    for (int r = 0; r < PP_ROWS; ++r) {
        const int b = b0 + r;
        if (b >= B) break;
        const int n = pp_row_pages(lengths[b], pageSize, line);
        for (int i = tid; i < n; i += PP_UNION_THREADS) {
            const int p = table[(size_t)b * line + i];
            atomicOr(&pp_bits[p >> 5], 1u << (p & 31));
        }
    }
    __syncthreads();
    // Each word's rank: the set bits before it. One thread per chunk of words, then a serial pass over the chunks.
    const int per = (words + PP_UNION_THREADS - 1) / PP_UNION_THREADS;
    __shared__ int chunk[PP_UNION_THREADS];
    int sum = 0;
    for (int w = tid * per; w < min(words, (tid + 1) * per); ++w) sum += __popc(pp_bits[w]);
    chunk[tid] = sum;
    __syncthreads();
    if (tid == 0) {
        int acc = 0;
        for (int t = 0; t < PP_UNION_THREADS; ++t) { const int c = chunk[t]; chunk[t] = acc; acc += c; }
        total = acc;
    }
    __syncthreads();
    int acc = chunk[tid];
    for (int w = tid * per; w < min(words, (tid + 1) * per); ++w) { rank[w] = (unsigned int)acc; acc += __popc(pp_bits[w]); }
    __syncthreads();
    const int count = min(total, maxUnion);
    int* pages = unionPages + (size_t)blk * maxUnion;
    unsigned int* masks = unionMask + (size_t)blk * maxUnion;
    int* slots = unionSlots + (size_t)blk * maxUnion;
    for (int w = tid; w < words; w += PP_UNION_THREADS) {
        unsigned int bits = pp_bits[w];
        int at = (int)rank[w];
        while (bits != 0u && at < maxUnion) {
            const int bit = __ffs(bits) - 1;
            bits &= bits - 1u;
            pages[at] = (w << 5) + bit;
            masks[at] = 0u;
            slots[at] = 0;
            ++at;
        }
    }
    __syncthreads();
    for (int r = 0; r < PP_ROWS; ++r) {
        const int b = b0 + r;
        if (b >= B) break;
        const int n = pp_row_pages(lengths[b], pageSize, line);
        for (int i = tid; i < n; i += PP_UNION_THREADS) {
            const int p = table[(size_t)b * line + i];
            const unsigned int below = pp_bits[p >> 5] & ((1u << (p & 31)) - 1u);
            const int at = (int)rank[p >> 5] + __popc(below);
            if (at < maxUnion) {
                atomicOr(&masks[at], 1u << r);
                atomicMax(&slots[at], i == n - 1 ? lengths[b] - (n - 1) * pageSize : pageSize);
            }
        }
        if (tid == 0) {
            rowLast[b] = n > 0 ? table[(size_t)b * line + n - 1] : -1;
            rowLastCount[b] = n > 0 ? lengths[b] - (n - 1) * pageSize : 0;
        }
    }
    if (tid == 0) unionCount[blk] = count;
}

// One block per (row block, KV head): one warp per query head of the group, 16 rows each. Dynamic shared memory:
// max(group * 16, 2 * PP_BC) * (HD + PP_PAD) halves.
template <int HD>
__device__ __forceinline__ void pp_attend(
    float* __restrict__ out, const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V,
    const int* __restrict__ unionPages, const unsigned int* __restrict__ unionMask, const int* __restrict__ unionSlots,
    const int* __restrict__ unionCount, const int* __restrict__ rowLast, const int* __restrict__ rowLastCount,
    int B, int Hq, int Hkv, int Lk, int kvGroup, int pageSize, int maxUnion, float scale)
{
    constexpr int KS = HD + PP_PAD;
    extern __shared__ __align__(16) unsigned char pp_smem[];
    __half* Ksm = reinterpret_cast<__half*>(pp_smem);
    __half* Vsm = Ksm + PP_BC * KS;
    __shared__ int keySlot[PP_BC];
    __shared__ int keyPage[PP_BC];
    __shared__ unsigned int keyMask[PP_BC];

    const int tid = threadIdx.x;
    const int threads = blockDim.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int blk = blockIdx.x;
    const int hkv = blockIdx.y;
    const int b0 = blk * PP_ROWS;
    const int h = hkv * kvGroup + warp;

    // Stage every warp's 16 query rows as F16 (the key/value region is scratch until the first tile lands).
    for (int idx = tid; idx < kvGroup * PP_ROWS * (HD / 4); idx += threads) {
        const int wr = idx / (HD / 4);              // warp * 16 + row
        const int c4 = idx % (HD / 4);
        const int w = wr / PP_ROWS, r = wr % PP_ROWS;
        uint2 packed = make_uint2(0u, 0u);
        if (b0 + r < B) {
            const float4 v = *reinterpret_cast<const float4*>(Q + ((size_t)(b0 + r) * Hq + hkv * kvGroup + w) * HD + c4 * 4);
            packed.x = pp_half2(v.x, v.y);
            packed.y = pp_half2(v.z, v.w);
        }
        *reinterpret_cast<uint2*>(Ksm + wr * KS + c4 * 4) = packed;
    }
    __syncthreads();
    uint32_t qf[HD / 16][4];
    #pragma unroll
    for (int ks = 0; ks < HD / 16; ++ks) {
        pp_ldmatrix_x4(qf[ks][0], qf[ks][1], qf[ks][2], qf[ks][3],
                       Ksm + (warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * KS + ks * 16 + (lane >> 4) * 8);
    }

    float o[HD / 8][4];
    #pragma unroll
    for (int u = 0; u < HD / 8; ++u) { o[u][0] = o[u][1] = o[u][2] = o[u][3] = 0.0f; }
    float mrow[2] = {PP_NEG_INF, PP_NEG_INF};
    float lrow[2] = {0.0f, 0.0f};
    const float sl2 = scale * 1.4426950408889634f;
    const int r0 = lane >> 2, r1 = r0 + 8;   // this thread's two rows within the block
    const int last0 = b0 + r0 < B ? rowLast[b0 + r0] : -1, lastCount0 = b0 + r0 < B ? rowLastCount[b0 + r0] : 0;
    const int last1 = b0 + r1 < B ? rowLast[b0 + r1] : -1, lastCount1 = b0 + r1 < B ? rowLastCount[b0 + r1] : 0;

    const int count = unionCount[blk];
    const int* pages = unionPages + (size_t)blk * maxUnion;
    const unsigned int* masks = unionMask + (size_t)blk * maxUnion;
    const int* slotsRead = unionSlots + (size_t)blk * maxUnion;
    const int pagesPerTile = PP_BC / pageSize;
    const int tiles = (count + pagesPerTile - 1) / pagesPerTile;
    const size_t headBase = (size_t)hkv * (size_t)Lk * HD;

    for (int tile = 0; tile < tiles; ++tile) {
        __syncthreads();   // the previous tile (or the query staging) is no longer read
        if (tid < PP_BC) {
            const int u = tile * pagesPerTile + tid / pageSize;
            const bool live = u < count;
            const int page = live ? pages[u] : -1;
            keyPage[tid] = page;
            // A slot no row of the block reads may never have been written: it is staged as zero, never read from the buffer.
            keySlot[tid] = live && tid % pageSize < slotsRead[u] ? page * pageSize + tid % pageSize : -1;
            keyMask[tid] = live ? masks[u] : 0u;
        }
        __syncthreads();
        for (int idx = tid; idx < PP_BC * (HD / 4); idx += threads) {
            const int row = idx / (HD / 4);
            const int c4 = idx % (HD / 4);
            const int slot = keySlot[row];
            uint2 kp = make_uint2(0u, 0u), vp = make_uint2(0u, 0u);
            if (slot >= 0) {
                const size_t at = headBase + (size_t)slot * HD + c4 * 4;
                const float4 k = *reinterpret_cast<const float4*>(K + at);
                const float4 v = *reinterpret_cast<const float4*>(V + at);
                kp = make_uint2(pp_half2(k.x, k.y), pp_half2(k.z, k.w));
                vp = make_uint2(pp_half2(v.x, v.y), pp_half2(v.z, v.w));
            }
            *reinterpret_cast<uint2*>(Ksm + row * KS + c4 * 4) = kp;
            *reinterpret_cast<uint2*>(Vsm + row * KS + c4 * 4) = vp;
        }
        __syncthreads();

        float s[PP_BC / 8][4];
        #pragma unroll
        for (int t = 0; t < PP_BC / 8; ++t) {
            s[t][0] = s[t][1] = s[t][2] = s[t][3] = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < HD / 16; ks += 2) {
                uint32_t a0, a1, a2, a3;
                pp_ldmatrix_x4(a0, a1, a2, a3, Ksm + (t * 8 + (lane & 7)) * KS + ks * 16 + (lane >> 3) * 8);
                pp_mma(s[t], qf[ks], a0, a1);
                pp_mma(s[t], qf[ks + 1], a2, a3);
            }
        }
        // A key counts for a row when the row reads its page and, on the row's last page, the slot is within the row's count.
        #pragma unroll
        for (int t = 0; t < PP_BC / 8; ++t) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int key = t * 8 + (lane & 3) * 2 + (e & 1);
                const int r = (e >> 1) ? r1 : r0;
                const int last = (e >> 1) ? last1 : last0, lastCount = (e >> 1) ? lastCount1 : lastCount0;
                const int page = keyPage[key];
                const bool valid = page >= 0 && ((keyMask[key] >> r) & 1u) && (page != last || (key % pageSize) < lastCount);
                s[t][e] = valid ? s[t][e] * sl2 : PP_NEG_INF;
            }
        }

        float mx0 = PP_NEG_INF, mx1 = PP_NEG_INF;
        #pragma unroll
        for (int t = 0; t < PP_BC / 8; ++t) {
            mx0 = fmaxf(mx0, fmaxf(s[t][0], s[t][1]));
            mx1 = fmaxf(mx1, fmaxf(s[t][2], s[t][3]));
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
        const float mNew0 = fmaxf(mrow[0], mx0), mNew1 = fmaxf(mrow[1], mx1);
        const float use0 = mNew0 == PP_NEG_INF ? 0.0f : mNew0;
        const float use1 = mNew1 == PP_NEG_INF ? 0.0f : mNew1;
        const float alpha0 = exp2f(mrow[0] - use0), alpha1 = exp2f(mrow[1] - use1);
        mrow[0] = mNew0;
        mrow[1] = mNew1;

        float sum0 = 0.0f, sum1 = 0.0f;
        uint32_t pa[PP_BC / 16][4];
        #pragma unroll
        for (int t = 0; t < PP_BC / 8; ++t) {
            const float p0 = exp2f(s[t][0] - use0), p1 = exp2f(s[t][1] - use0);
            const float p2 = exp2f(s[t][2] - use1), p3 = exp2f(s[t][3] - use1);
            sum0 += p0 + p1;
            sum1 += p2 + p3;
            pa[t >> 1][(t & 1) * 2 + 0] = pp_half2(p0, p1);
            pa[t >> 1][(t & 1) * 2 + 1] = pp_half2(p2, p3);
        }
        lrow[0] = lrow[0] * alpha0 + sum0;
        lrow[1] = lrow[1] * alpha1 + sum1;
        #pragma unroll
        for (int u = 0; u < HD / 8; ++u) {
            o[u][0] *= alpha0; o[u][1] *= alpha0;
            o[u][2] *= alpha1; o[u][3] *= alpha1;
        }
        #pragma unroll
        for (int kk = 0; kk < PP_BC / 16; ++kk) {
            #pragma unroll
            for (int u = 0; u < HD / 8; u += 2) {
                uint32_t v0, v1, v2, v3;
                pp_ldmatrix_x4_trans(v0, v1, v2, v3, Vsm + (kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * KS + u * 8 + (lane >> 4) * 8);
                pp_mma(o[u], pa[kk], v0, v1);
                pp_mma(o[u + 1], pa[kk], v2, v3);
            }
        }
    }

    float l0 = lrow[0], l1 = lrow[1];
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    const float inv0 = l0 > 0.0f ? 1.0f / l0 : (isnan(l0) ? l0 : 0.0f);
    const float inv1 = l1 > 0.0f ? 1.0f / l1 : (isnan(l1) ? l1 : 0.0f);
    #pragma unroll
    for (int u = 0; u < HD / 8; ++u) {
        const int col = u * 8 + (lane & 3) * 2;
        if (b0 + r0 < B) *reinterpret_cast<float2*>(out + ((size_t)(b0 + r0) * Hq + h) * HD + col) = make_float2(o[u][0] * inv0, o[u][1] * inv0);
        if (b0 + r1 < B) *reinterpret_cast<float2*>(out + ((size_t)(b0 + r1) * Hq + h) * HD + col) = make_float2(o[u][2] * inv1, o[u][3] * inv1);
    }
}

#define PP_ARGS float* __restrict__ out, const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V, \
    const int* __restrict__ unionPages, const unsigned int* __restrict__ unionMask, const int* __restrict__ unionSlots, \
    const int* __restrict__ unionCount, const int* __restrict__ rowLast, const int* __restrict__ rowLastCount, int B, int Hq, int Hkv, int Lk, int kvGroup, int pageSize, \
    int maxUnion, float scale
#define PP_PASS out, Q, K, V, unionPages, unionMask, unionSlots, unionCount, rowLast, rowLastCount, B, Hq, Hkv, Lk, kvGroup, pageSize, maxUnion, scale

extern "C" __global__ void __launch_bounds__(256) lm_fa2_paged_prefill_d256(PP_ARGS) { pp_attend<256>(PP_PASS); }
extern "C" __global__ void __launch_bounds__(256) lm_fa2_paged_prefill_d128(PP_ARGS) { pp_attend<128>(PP_PASS); }
