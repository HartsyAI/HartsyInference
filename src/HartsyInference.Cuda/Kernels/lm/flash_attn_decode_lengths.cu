// Flash-decoding partials for a decode over a cache whose sequences have their own lengths, with the log-sum-exp returned:
// AttentionCall.SequenceLengths and AttentionCall.Lse (docs/ATTENTION_CONTRACT.md, section 2). flash_attn_decode_gqa_paged.cu
// with three changes: the key row is read in place (no page table), the valid length is lengths[b] clamped to the capacity,
// and a block serves query row r of sequence b (blockIdx.z = b * S + r), so a step of S rows is S blocks per KV head.
//
// Causal: the step's S rows are the sequence's last S slots, so row r sits at position kvLen - S + r and reads the slots up to
// it; below position zero it reads nothing. Not causal: every row reads all kvLen slots. No softcap, window, sinks or bias:
// the contract refuses them with sequence lengths.
//
// The partial-state contract, the tiles of 32 keys and the order of arithmetic are that kernel's. The combine below merges a
// row's chunks and writes the output as [B, S, Hq * D] and the LSE as [B, Hq, S]; a row with no key is zeros and -inf.
//
// The body is a copy of the paged kernel's and not a header both include. The paged kernel's shipped PTX is the bytes its
// 4090 campaign was timed on and rebuilt from; moving its body into a shared header is a change to that file, to be made
// when a 4090 run can show the paged PTX unchanged or re-time it.
//
// The cache is F32, F16 or BF16 (keys and values of one type); Q, the partial states and the output are F32. A half-type
// row is widened as it is read, so the arithmetic is the F32 kernel's over the exact stored values.
//
// Paged (table != nullptr): the B sequences share one layer's page buffers [1, Hkv, Lk, D], and row j of sequence b is
// buffer row (table[b * tableStride + (j >> pageShift)] << pageShift) + (j & pageSize - 1). Only rows below the sequence's
// length are read, so table entries past it are never looked at.
//
// No device lengths: they are the host's and are uploaded for each call, so this kernel is not replayed from a captured graph.
//
// Head dim 64, 128 or 256. At 256 a block's shared memory (the query heads, a K tile and a V tile) is past the 48 KB a
// kernel gets without asking: 83,456 bytes for an F32 cache and 50,432 for a half type, so the host opts those entry
// points in and leaves out any the device cannot give that much.
//
// Launch: partials grid = (G, Hkv, B * S), block = 256, dynamic shared memory = DecodeSharedBytes(D) (CudaKernels.Fa2.cs).
// Combine grid = (B * S * Hq, 1, 1), block = D.
//
// Build: ../lm/build.sh (nvrtc).

#include <cuda_fp16.h>
#if defined(__CUDACC_RTC__)
typedef unsigned int uint32_t;   // NVRTC has no host <stdint.h>; the kernels only use uint32_t
#else
#include <stdint.h>
#endif

#define DEC_BK 32
#define DEC_WARPS 8
#define DEC_THREADS 256
#define DEC_MAX_GROUP 16
#define DEC_INF 3.402823466e+38f

// The raw vector one thread moves per step: four elements of the cache's own type, kept as stored in shared memory.
template <typename T> struct DecRaw;
template <> struct DecRaw<float> { using type = float4; };
template <> struct DecRaw<__half> { using type = uint2; };

__device__ __forceinline__ float4 dec_f4(const float4& r) { return r; }
__device__ __forceinline__ float4 dec_f4(const uint2& r)
{
    const __half2 a = *reinterpret_cast<const __half2*>(&r.x);
    const __half2 b = *reinterpret_cast<const __half2*>(&r.y);
    const float2 fa = __half22float2(a), fb = __half22float2(b);
    return make_float4(fa.x, fa.y, fb.x, fb.y);
}
__device__ __forceinline__ float2 dec_ld2(const float* p) { return *reinterpret_cast<const float2*>(p); }
__device__ __forceinline__ float2 dec_ld2(const __half* p) { return __half22float2(*reinterpret_cast<const __half2*>(p)); }

// BF16 is the upper half of an F32, so widening one is a shift. Its own element and raw types keep it apart from F16 in
// overload resolution; the bytes moved are the same four 16-bit elements.
struct DecBf16 { unsigned short bits; };
struct DecBf16x4 { uint2 raw; };
template <> struct DecRaw<DecBf16> { using type = DecBf16x4; };
__device__ __forceinline__ float dec_bf16(unsigned int bits) { return __uint_as_float(bits << 16); }
__device__ __forceinline__ float4 dec_f4(const DecBf16x4& r)
{
    return make_float4(dec_bf16(r.raw.x & 0xffffu), dec_bf16(r.raw.x >> 16), dec_bf16(r.raw.y & 0xffffu), dec_bf16(r.raw.y >> 16));
}
__device__ __forceinline__ float2 dec_ld2(const DecBf16* p)
{
    const unsigned int u = *reinterpret_cast<const unsigned int*>(p);
    return make_float2(dec_bf16(u & 0xffffu), dec_bf16(u >> 16));
}

template <typename KvT, int D>
__device__ __forceinline__ void fa_decode_gqa(
    float* __restrict__ partialM, float* __restrict__ partialL, float* __restrict__ partialAcc,
    const float* __restrict__ Q, const KvT* __restrict__ K, const KvT* __restrict__ V,
    int Hq, int Hkv, int Lk, const int* __restrict__ lengths, int S, int kvGroup, int causal, float scale,
    int G, int chunk, const int* __restrict__ table, int tableStride, int pageShift)
{
    constexpr int KS = D + 4;   // K row stride in elements: 8-16 byte reads of consecutive rows hit distinct banks
    constexpr int DL = D / 32;  // output dimensions per lane
    using Raw = typename DecRaw<KvT>::type;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    const int group = min(kvGroup, DEC_MAX_GROUP);
    float* Qs = reinterpret_cast<float*>(smem_raw);              // group * D floats
    float* Ps = Qs + group * D;                                   // DEC_WARPS * DEC_BK floats
    KvT* Ks = reinterpret_cast<KvT*>(Ps + DEC_WARPS * DEC_BK);    // DEC_BK * KS, the cache's element type
    KvT* Vs = Ks + DEC_BK * KS;                                   // DEC_BK * D

    const int g = blockIdx.x;
    const int hk = blockIdx.y;
    const int b = blockIdx.z / S;
    const int r = blockIdx.z % S;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int kvLen = min(max(lengths[b], 0), Lk);
    const int kMax = causal ? kvLen - S + r : kvLen - 1;   // below zero: the row reads nothing
    const int cStart = g * chunk;
    const int cEnd = min(cStart + chunk, kvLen) - 1;
    const int kStart = cStart;
    const int kEnd = min(cEnd, kMax);

    const int firstHead = hk * kvGroup;
    for (int i = tid; i < group * D; i += DEC_THREADS) {
        const int hi = i / D, d = i % D;
        Qs[hi * D + d] = Q[(((size_t)b * Hq + firstHead + hi) * S + r) * D + d];
    }

    constexpr int SLOTS = (DEC_MAX_GROUP + DEC_WARPS - 1) / DEC_WARPS;   // head slots per warp
    float m[SLOTS], l[SLOTS], acc[SLOTS][DL];
    #pragma unroll
    for (int j = 0; j < SLOTS; ++j) {
        m[j] = -DEC_INF; l[j] = 0.0f;
        #pragma unroll
        for (int e = 0; e < DL; ++e) acc[j][e] = 0.0f;
    }

    const size_t kvBase = ((size_t)(table != nullptr ? 0 : b) * Hkv + hk) * (size_t)Lk * D;
    const int* pages = table != nullptr ? table + (size_t)b * tableStride : nullptr;
    const int pageMask = (1 << pageShift) - 1;

    // The next tile is fetched into registers while the current one is computed, so the key/value stream is never idle behind the math.
    constexpr int LOADS = DEC_BK * (D / 4) / DEC_THREADS;
    Raw rk[LOADS], rv[LOADS];
    auto fetch = [&](int k0) {
        #pragma unroll
        for (int q = 0; q < LOADS; ++q) {
            const int i = tid + q * DEC_THREADS;
            const int row = i / (D / 4), c4 = i % (D / 4);
            rk[q] = Raw{};
            rv[q] = Raw{};
            if (k0 + row <= kEnd) {
                const int j = k0 + row;
                const int slot = pages != nullptr ? (pages[j >> pageShift] << pageShift) + (j & pageMask) : j;
                const size_t at = kvBase + (size_t)slot * D + c4 * 4;
                rk[q] = *reinterpret_cast<const Raw*>(K + at);
                rv[q] = *reinterpret_cast<const Raw*>(V + at);
            }
        }
    };
    if (kStart <= kEnd) fetch(kStart);
    for (int k0 = kStart; k0 <= kEnd; k0 += DEC_BK) {
        __syncthreads();   // the previous tile (and the query staging) are no longer read
        #pragma unroll
        for (int q = 0; q < LOADS; ++q) {
            const int i = tid + q * DEC_THREADS;
            const int row = i / (D / 4), c4 = i % (D / 4);
            *reinterpret_cast<Raw*>(Ks + row * KS + c4 * 4) = rk[q];
            *reinterpret_cast<Raw*>(Vs + row * D + c4 * 4) = rv[q];
        }
        if (k0 + DEC_BK <= kEnd) fetch(k0 + DEC_BK);
        __syncthreads();

        #pragma unroll
        for (int j = 0; j < SLOTS; ++j) {
            const int hi = warp + j * DEC_WARPS;
            if (hi >= group) continue;
            const float* qh = Qs + hi * D;
            const KvT* kr = Ks + lane * KS;
            float s = 0.0f;
            #pragma unroll
            for (int d4 = 0; d4 < D / 4; ++d4) {
                const float4 kk = dec_f4(*reinterpret_cast<const Raw*>(kr + d4 * 4));
                const float4 qq = *reinterpret_cast<const float4*>(qh + d4 * 4);
                s += qq.x * kk.x + qq.y * kk.y + qq.z * kk.z + qq.w * kk.w;
            }
            s *= scale;
            const bool valid = k0 + lane <= kEnd;
            if (!valid) s = -DEC_INF;

            float tm = s;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, o));
            const float mNew = fmaxf(m[j], tm);
            const float corr = l[j] == 0.0f ? 0.0f : __expf(m[j] - mNew);
            const float p = valid ? __expf(s - mNew) : 0.0f;
            float ps = p;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, o);
            l[j] = l[j] * corr + ps;
            m[j] = mNew;

            Ps[warp * DEC_BK + lane] = p;
            __syncwarp();
            #pragma unroll
            for (int e = 0; e < DL; ++e) acc[j][e] *= corr;
            #pragma unroll 8
            for (int kk = 0; kk < DEC_BK; ++kk) {
                const float pk = Ps[warp * DEC_BK + kk];
                if constexpr (DL == 8) {
                    const float4 va = dec_f4(*reinterpret_cast<const Raw*>(Vs + kk * D + lane * 8));
                    const float4 vb = dec_f4(*reinterpret_cast<const Raw*>(Vs + kk * D + lane * 8 + 4));
                    acc[j][0] += pk * va.x; acc[j][1] += pk * va.y; acc[j][2] += pk * va.z; acc[j][3] += pk * va.w;
                    acc[j][4] += pk * vb.x; acc[j][5] += pk * vb.y; acc[j][6] += pk * vb.z; acc[j][7] += pk * vb.w;
                } else if constexpr (DL == 4) {
                    const float4 vv = dec_f4(*reinterpret_cast<const Raw*>(Vs + kk * D + lane * 4));
                    acc[j][0] += pk * vv.x; acc[j][1] += pk * vv.y; acc[j][2] += pk * vv.z; acc[j][3] += pk * vv.w;
                } else {
                    const float2 vv = dec_ld2(Vs + kk * D + lane * 2);
                    acc[j][0] += pk * vv.x; acc[j][1] += pk * vv.y;
                }
            }
            __syncwarp();
        }
    }

    #pragma unroll
    for (int j = 0; j < SLOTS; ++j) {
        const int hi = warp + j * DEC_WARPS;
        if (hi >= group) continue;
        const size_t idx = (size_t)blockIdx.z * Hq + firstHead + hi;   // (b * S + r) * Hq + head: the output's row order
        const size_t pBase = idx * G + g;
        if (lane == 0) { partialM[pBase] = m[j]; partialL[pBase] = l[j]; }
        float* dst = partialAcc + pBase * D + lane * DL;
        if constexpr (DL == 8) {
            *reinterpret_cast<float4*>(dst) = make_float4(acc[j][0], acc[j][1], acc[j][2], acc[j][3]);
            *reinterpret_cast<float4*>(dst + 4) = make_float4(acc[j][4], acc[j][5], acc[j][6], acc[j][7]);
        }
        else if constexpr (DL == 4) *reinterpret_cast<float4*>(dst) = make_float4(acc[j][0], acc[j][1], acc[j][2], acc[j][3]);
        else *reinterpret_cast<float2*>(dst) = make_float2(acc[j][0], acc[j][1]);
    }
}

#define DEC_LENGTHS_ARGS(KvT) float* __restrict__ partialM, float* __restrict__ partialL, float* __restrict__ partialAcc, \
    const float* __restrict__ Q, int Hq, int Hkv, int Lk, const int* __restrict__ lengths, int S, int kvGroup, int causal, \
    float scale, int G, int chunk, const KvT* __restrict__ K, const KvT* __restrict__ V, const int* __restrict__ table, \
    int tableStride, int pageShift

#define DEC_LENGTHS_ENTRY(name, KvT, D) \
    extern "C" __global__ void __launch_bounds__(DEC_THREADS) name(DEC_LENGTHS_ARGS(KvT)) \
    { fa_decode_gqa<KvT, D>(partialM, partialL, partialAcc, Q, K, V, Hq, Hkv, Lk, lengths, S, kvGroup, causal, scale, G, chunk, \
        table, tableStride, pageShift); }

DEC_LENGTHS_ENTRY(lm_fa_decode_lengths_f32_d128, float, 128)
DEC_LENGTHS_ENTRY(lm_fa_decode_lengths_f32_d64, float, 64)
DEC_LENGTHS_ENTRY(lm_fa_decode_lengths_f16_d128, __half, 128)
DEC_LENGTHS_ENTRY(lm_fa_decode_lengths_f16_d64, __half, 64)
DEC_LENGTHS_ENTRY(lm_fa_decode_lengths_bf16_d128, DecBf16, 128)
DEC_LENGTHS_ENTRY(lm_fa_decode_lengths_bf16_d64, DecBf16, 64)
DEC_LENGTHS_ENTRY(lm_fa_decode_lengths_f32_d256, float, 256)
DEC_LENGTHS_ENTRY(lm_fa_decode_lengths_f16_d256, __half, 256)
DEC_LENGTHS_ENTRY(lm_fa_decode_lengths_bf16_d256, DecBf16, 256)

// Merges the G chunk states of one output row and writes it with its LSE. Block x is the row (b * S + r) * Hq + head, which
// is the row's place in the [B, S, Hq * D] output; thread d is the column. A chunk that saw no key has l == 0 and is skipped,
// so a row whose every chunk is empty is zeros with an LSE of -inf. lse may be null.
extern "C" __global__ void lm_fa_decode_lengths_combine(
    float* __restrict__ out, float* __restrict__ lse, const float* __restrict__ partialM, const float* __restrict__ partialL,
    const float* __restrict__ partialAcc, int Hq, int S, int D, int G)
{
    const size_t idx = blockIdx.x;
    const int d = threadIdx.x;
    const size_t base = idx * G;
    float m = -DEC_INF;
    for (int g = 0; g < G; ++g)
        if (partialL[base + g] > 0.0f) m = fmaxf(m, partialM[base + g]);
    float l = 0.0f, a = 0.0f;
    for (int g = 0; g < G; ++g) {
        const float lg = partialL[base + g];
        if (lg > 0.0f) {
            const float w = __expf(partialM[base + g] - m);
            l += lg * w;
            a += partialAcc[(base + g) * D + d] * w;
        }
    }
    out[idx * D + d] = l > 0.0f ? a / l : 0.0f;
    if (d == 0 && lse != nullptr) {
        const size_t z = idx / Hq;
        const int head = (int)(idx % Hq), row = (int)(z % S);
        const size_t b = z / S;
        lse[(b * Hq + head) * S + row] = l > 0.0f ? m + logf(l) : __int_as_float(0xff800000);
    }
}
