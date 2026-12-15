// Expert-grouped GEMMs of MoE prefill straight from the quantized expert stacks. A block takes one tile of an expert's rows (the
// expert-major rows moe_gather_rows_16 writes, as BF16) and MG_BN output columns; the weight tile is dequantized into shared memory as
// BF16 (one rounding of the F32 dequant) and multiplied with mma.sync m16n8k16, F32 accumulate. Nothing of the stack is expanded in
// global memory.
//
//   moe_grouped_gateup_<t>  act[r, n] = BF16(act(x[r] . gate[e, n]) * (x[r] . up[e, n]))     SiLU, or tanh-GELU when gelu != 0
//   moe_grouped_down_<t>    out[r, n] = act[r] . down[e, n]                                      F32
//
// tiles[i] = {expert, first row, rows (1..MG_BM), 0}; grid = (N / MG_BN, tiles), block = MG_THREADS. N % MG_BN == 0, K % MG_BK == 0,
// and a K-quant row is whole 256-value super-blocks. Expert e's matrix starts expertStride bytes after expert e - 1's; rows are rowBytes apart.
// The _ptr entries read expert e's matrices from a device table instead (gate, up and down at ptrs[3e], ptrs[3e + 1], ptrs[3e + 2]), for
// experts that are not one stack: the copies an expert-offload cache holds and the misses uploaded for one call.

#include <cuda_fp16.h>
#include <cuda_bf16.h>

#define MG_BM 64
#define MG_BN 64
#define MG_BK 64
#define MG_LD (MG_BK + 8)   // padded row: the fragment loads of a warp hit 32 distinct banks
#define MG_THREADS 128

#define MG_Q4K 0
#define MG_Q5K 1
#define MG_Q6K 2
#define MG_Q8_0 3

__device__ __forceinline__ float mg_half(const unsigned char* p)
{
    return __half2float(__ushort_as_half((unsigned short)(p[0] | (p[1] << 8))));
}

__device__ __forceinline__ void mg_scale_min_k4(int j, const unsigned char* q, int* d, int* m)
{
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// This thread's raw share of a weight tile: the quantized bytes of 32 values k0..k0+31 (k0 a multiple of 32) of one row, read with
// the widest loads the block layout's alignment allows, and the scale (and offset) that sub-block applies.
struct MgRaw
{
    unsigned int q[8];   // the 32 low bytes (Q4_K, Q5_K: qs; Q6_K: ql; Q8_0: the int8 values)
    unsigned int h[8];   // Q5_K, Q6_K: qh
    float a, b;          // Q4_K, Q5_K: d1, m1; Q6_K: d times the scale of values 0..15 and 16..31; Q8_0: d
};

template <int TYPE>
__device__ __forceinline__ void mg_fetch(MgRaw& raw, const unsigned char* __restrict__ row, int k0)
{
    if (TYPE == MG_Q4K || TYPE == MG_Q5K) {
        // 144- and 176-byte blocks on 16-byte-aligned rows: the qs and qh runs are 16-byte aligned.
        const int blockBytes = TYPE == MG_Q4K ? 144 : 176;
        const unsigned char* b = row + (size_t)(k0 >> 8) * blockBytes;
        const int s = (k0 >> 5) & 7;
        const float d = mg_half(b), dmin = mg_half(b + 2);
        int sc, mn;
        mg_scale_min_k4(s, b + 4, &sc, &mn);
        raw.a = d * sc;
        raw.b = dmin * mn;
        const uint4* q = reinterpret_cast<const uint4*>(b + (TYPE == MG_Q4K ? 16 : 48) + (s >> 1) * 32);
        const uint4 q0 = q[0], q1 = q[1];
        raw.q[0] = q0.x; raw.q[1] = q0.y; raw.q[2] = q0.z; raw.q[3] = q0.w;
        raw.q[4] = q1.x; raw.q[5] = q1.y; raw.q[6] = q1.z; raw.q[7] = q1.w;
        if (TYPE == MG_Q5K) {
            const uint4* qh = reinterpret_cast<const uint4*>(b + 16);
            const uint4 h0 = qh[0], h1 = qh[1];
            raw.h[0] = h0.x; raw.h[1] = h0.y; raw.h[2] = h0.z; raw.h[3] = h0.w;
            raw.h[4] = h1.x; raw.h[5] = h1.y; raw.h[6] = h1.z; raw.h[7] = h1.w;
        }
    } else if (TYPE == MG_Q6K) {
        // 210-byte blocks: two-byte alignment only.
        const unsigned char* b = row + (size_t)(k0 >> 8) * 210;
        const int s = (k0 >> 5) & 7, h = s >> 2, quarter = s & 3;
        const unsigned short* ql = reinterpret_cast<const unsigned short*>(b + 64 * h + (quarter & 1) * 32);
        const unsigned short* qh = reinterpret_cast<const unsigned short*>(b + 128 + 32 * h);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            raw.q[i] = ql[2 * i] | ((unsigned int)ql[2 * i + 1] << 16);
            raw.h[i] = qh[2 * i] | ((unsigned int)qh[2 * i + 1] << 16);
        }
        const signed char* sc = (const signed char*)(b + 192) + 8 * h + 2 * quarter;
        const float d = mg_half(b + 208);
        raw.a = d * sc[0];
        raw.b = d * sc[1];
    } else {
        const unsigned char* b = row + (size_t)(k0 >> 5) * 34;
        const unsigned short* q = reinterpret_cast<const unsigned short*>(b + 2);
        #pragma unroll
        for (int i = 0; i < 8; ++i) raw.q[i] = q[2 * i] | ((unsigned int)q[2 * i + 1] << 16);
        raw.a = mg_half(b);
    }
}

// Byte j of a word as a float, exactly: the byte in the mantissa of 2^23, less 2^23 (no integer conversion instruction).
__device__ __forceinline__ float mg_byte_float(unsigned int word, int j)
{
    return __int_as_float(0x4B000000 | ((word >> (8 * j)) & 0xFF)) - 8388608.0f;
}

// The 32 values of a fetched share as ggml's dequantize_row_* computes them in F32, written to dst as BF16 pairs.
template <int TYPE>
__device__ __forceinline__ void mg_expand(unsigned int* __restrict__ dst, const MgRaw& raw, int k0)
{
    const int s = (k0 >> 5) & 7;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        unsigned int w;   // four quant values, one per byte
        if (TYPE == MG_Q4K) {
            w = (raw.q[i] >> ((s & 1) * 4)) & 0x0F0F0F0Fu;
        } else if (TYPE == MG_Q5K) {
            w = ((raw.q[i] >> ((s & 1) * 4)) & 0x0F0F0F0Fu) | (((raw.h[i] >> s) & 0x01010101u) << 4);
        } else if (TYPE == MG_Q6K) {
            const int quarter = s & 3;
            w = ((raw.q[i] >> ((quarter >> 1) * 4)) & 0x0F0F0F0Fu) | (((raw.h[i] >> (quarter * 2)) & 0x03030303u) << 4);
        } else {
            w = raw.q[i] ^ 0x80808080u;   // int8 + 128
        }
        float v[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float q = mg_byte_float(w, j);
            if (TYPE == MG_Q4K || TYPE == MG_Q5K) v[j] = raw.a * q - raw.b;
            else if (TYPE == MG_Q6K) v[j] = (i < 4 ? raw.a : raw.b) * (q - 32.0f);
            else v[j] = raw.a * (q - 128.0f);
        }
        const __nv_bfloat162 p0 = __floats2bfloat162_rn(v[0], v[1]), p1 = __floats2bfloat162_rn(v[2], v[3]);
        dst[2 * i] = *reinterpret_cast<const unsigned int*>(&p0);
        dst[2 * i + 1] = *reinterpret_cast<const unsigned int*>(&p1);
    }
}

// This thread's share of a weight tile (row n0 + tid / 2, values k0 + (tid & 1) * 32 ..); none past the last row.
template <int TYPE>
__device__ __forceinline__ void mg_fetch_weights(MgRaw& raw, bool& live, const unsigned char* __restrict__ w, long long rowBytes, int n0,
                                                 int N, int k0)
{
    const int n = threadIdx.x >> 1, half = threadIdx.x & 1;
    live = n0 + n < N;
    if (live) mg_fetch<TYPE>(raw, w + (size_t)(n0 + n) * rowBytes, k0 + half * 32);
}

template <int TYPE>
__device__ __forceinline__ void mg_store_weights(unsigned short* __restrict__ dst, const MgRaw& raw, bool live, int k0)
{
    const int n = threadIdx.x >> 1, half = threadIdx.x & 1;
    unsigned int* out = reinterpret_cast<unsigned int*>(dst + n * MG_LD + half * 32);
    if (live) {
        mg_expand<TYPE>(out, raw, k0 + half * 32);
    } else {
        #pragma unroll
        for (int l = 0; l < 16; ++l) out[l] = 0u;
    }
}

#define MG_ROW_LOADS ((MG_BM * MG_BK / 8) / MG_THREADS)

// This thread's 16-byte pieces of the tile's activation rows k0..k0+MG_BK; rows past the tile are zero.
__device__ __forceinline__ void mg_fetch_rows(uint4* v, const unsigned short* __restrict__ x, int first, int count, int K, int k0)
{
    #pragma unroll
    for (int i = 0; i < MG_ROW_LOADS; ++i) {
        const int c = threadIdx.x + i * MG_THREADS, r = c >> 3, cc = c & 7;
        v[i] = r < count ? *reinterpret_cast<const uint4*>(x + (size_t)(first + r) * K + k0 + cc * 8) : make_uint4(0u, 0u, 0u, 0u);
    }
}

__device__ __forceinline__ void mg_store_rows(unsigned short* __restrict__ As, const uint4* v)
{
    #pragma unroll
    for (int i = 0; i < MG_ROW_LOADS; ++i) {
        const int c = threadIdx.x + i * MG_THREADS, r = c >> 3, cc = c & 7;
        *reinterpret_cast<uint4*>(As + r * MG_LD + cc * 8) = v[i];
    }
}

__device__ __forceinline__ void mg_mma(float* c, const unsigned int* a, unsigned int b0, unsigned int b1)
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// One MG_BK step of the warp's 32 x 32 sub-tile: 2 x 4 mma tiles per k16, for one or two weight tiles sharing the A fragments.
template <bool PAIR>
__device__ __forceinline__ void mg_step(const unsigned short* __restrict__ As, const unsigned short* __restrict__ B0,
                                        const unsigned short* __restrict__ B1, float (*acc0)[4][4], float (*acc1)[4][4])
{
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3, wm = warp >> 1, wn = warp & 1;
    #pragma unroll
    for (int kk = 0; kk < MG_BK; kk += 16) {
        unsigned int a[2][4];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const unsigned short* p = As + (wm * 32 + mi * 16 + g) * MG_LD + kk + 2 * t;
            a[mi][0] = *reinterpret_cast<const unsigned int*>(p);
            a[mi][1] = *reinterpret_cast<const unsigned int*>(p + 8 * MG_LD);
            a[mi][2] = *reinterpret_cast<const unsigned int*>(p + 8);
            a[mi][3] = *reinterpret_cast<const unsigned int*>(p + 8 * MG_LD + 8);
        }
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int col = (wn * 32 + ni * 8 + g) * MG_LD + kk + 2 * t;
            const unsigned int b0 = *reinterpret_cast<const unsigned int*>(B0 + col);
            const unsigned int b1 = *reinterpret_cast<const unsigned int*>(B0 + col + 8);
            mg_mma(acc0[0][ni], a[0], b0, b1);
            mg_mma(acc0[1][ni], a[1], b0, b1);
            if (PAIR) {
                const unsigned int u0 = *reinterpret_cast<const unsigned int*>(B1 + col);
                const unsigned int u1 = *reinterpret_cast<const unsigned int*>(B1 + col + 8);
                mg_mma(acc1[0][ni], a[0], u0, u1);
                mg_mma(acc1[1][ni], a[1], u0, u1);
            }
        }
    }
}

template <int TYPE, bool PTRS>
__device__ __forceinline__ void mg_gateup(unsigned short* __restrict__ act, const unsigned short* __restrict__ x,
                                          const unsigned char* __restrict__ gateW, const unsigned char* __restrict__ upW,
                                          long long expertStride, long long rowBytes, const int4* __restrict__ tiles, int N, int K, int gelu,
                                          const unsigned long long* __restrict__ ptrs)
{
    __shared__ __align__(16) unsigned short As[MG_BM * MG_LD];
    __shared__ __align__(16) unsigned short Bg[MG_BN * MG_LD];
    __shared__ __align__(16) unsigned short Bu[MG_BN * MG_LD];
    const int4 tile = tiles[blockIdx.y];
    const int n0 = blockIdx.x * MG_BN;
    const unsigned char* gw = PTRS ? reinterpret_cast<const unsigned char*>(ptrs[3 * tile.x]) : gateW + (size_t)tile.x * expertStride;
    const unsigned char* uw = PTRS ? reinterpret_cast<const unsigned char*>(ptrs[3 * tile.x + 1]) : upW + (size_t)tile.x * expertStride;
    float accG[2][4][4], accU[2][4][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            #pragma unroll
            for (int c = 0; c < 4; ++c) { accG[i][j][c] = 0.0f; accU[i][j][c] = 0.0f; }

    // The next step's global reads are issued before this step's multiplies, so their latency hides behind them.
    uint4 rows[MG_ROW_LOADS];
    MgRaw rg, ru;
    bool live;
    mg_fetch_rows(rows, x, tile.y, tile.z, K, 0);
    mg_fetch_weights<TYPE>(rg, live, gw, rowBytes, n0, N, 0);
    mg_fetch_weights<TYPE>(ru, live, uw, rowBytes, n0, N, 0);
    for (int k0 = 0; k0 < K; k0 += MG_BK) {
        mg_store_rows(As, rows);
        mg_store_weights<TYPE>(Bg, rg, live, k0);
        mg_store_weights<TYPE>(Bu, ru, live, k0);
        __syncthreads();
        if (k0 + MG_BK < K) {
            mg_fetch_rows(rows, x, tile.y, tile.z, K, k0 + MG_BK);
            mg_fetch_weights<TYPE>(rg, live, gw, rowBytes, n0, N, k0 + MG_BK);
            mg_fetch_weights<TYPE>(ru, live, uw, rowBytes, n0, N, k0 + MG_BK);
        }
        mg_step<true>(As, Bg, Bu, accG, accU);
        __syncthreads();
    }

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3, wm = warp >> 1, wn = warp & 1;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            #pragma unroll
            for (int hr = 0; hr < 2; ++hr) {
                const int r = wm * 32 + mi * 16 + g + hr * 8;
                if (r >= tile.z) continue;
                const int col = n0 + wn * 32 + ni * 8 + 2 * t;
                float o[2];
                #pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const float gv = accG[mi][ni][hr * 2 + c], uv = accU[mi][ni][hr * 2 + c];
                    float a;
                    if (gelu) {
                        const float k = 0.7978845608028654f;   // sqrt(2/pi)
                        a = 0.5f * gv * (1.0f + tanhf(k * (gv + 0.044715f * gv * gv * gv)));
                    } else {
                        a = gv / (1.0f + expf(-gv));
                    }
                    o[c] = a * uv;
                }
                *reinterpret_cast<unsigned int*>(act + (size_t)(tile.y + r) * N + col) =
                    (unsigned int)__bfloat16_as_ushort(__float2bfloat16_rn(o[0]))
                    | ((unsigned int)__bfloat16_as_ushort(__float2bfloat16_rn(o[1])) << 16);
            }
}

template <int TYPE, bool PTRS>
__device__ __forceinline__ void mg_down(float* __restrict__ out, const unsigned short* __restrict__ act, const unsigned char* __restrict__ downW,
                                        long long expertStride, long long rowBytes, const int4* __restrict__ tiles, int N, int K,
                                        const unsigned long long* __restrict__ ptrs)
{
    __shared__ __align__(16) unsigned short As[MG_BM * MG_LD];
    __shared__ __align__(16) unsigned short Bd[MG_BN * MG_LD];
    const int4 tile = tiles[blockIdx.y];
    const int n0 = blockIdx.x * MG_BN;
    const unsigned char* dw = PTRS ? reinterpret_cast<const unsigned char*>(ptrs[3 * tile.x + 2]) : downW + (size_t)tile.x * expertStride;
    float acc[2][4][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            #pragma unroll
            for (int c = 0; c < 4; ++c) acc[i][j][c] = 0.0f;

    uint4 rows[MG_ROW_LOADS];
    MgRaw rd;
    bool live;
    mg_fetch_rows(rows, act, tile.y, tile.z, K, 0);
    mg_fetch_weights<TYPE>(rd, live, dw, rowBytes, n0, N, 0);
    for (int k0 = 0; k0 < K; k0 += MG_BK) {
        mg_store_rows(As, rows);
        mg_store_weights<TYPE>(Bd, rd, live, k0);
        __syncthreads();
        if (k0 + MG_BK < K) {
            mg_fetch_rows(rows, act, tile.y, tile.z, K, k0 + MG_BK);
            mg_fetch_weights<TYPE>(rd, live, dw, rowBytes, n0, N, k0 + MG_BK);
        }
        mg_step<false>(As, Bd, nullptr, acc, nullptr);
        __syncthreads();
    }

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3, wm = warp >> 1, wn = warp & 1;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            #pragma unroll
            for (int hr = 0; hr < 2; ++hr) {
                const int r = wm * 32 + mi * 16 + g + hr * 8;
                if (r >= tile.z) continue;
                const int col = n0 + wn * 32 + ni * 8 + 2 * t;
                *reinterpret_cast<float2*>(out + (size_t)(tile.y + r) * N + col) = make_float2(acc[mi][ni][hr * 2], acc[mi][ni][hr * 2 + 1]);
            }
}

#define MG_KERNELS(SUFFIX, TYPE)                                                                                                         \
    extern "C" __global__ void __launch_bounds__(MG_THREADS) moe_grouped_gateup_##SUFFIX(                                              \
        unsigned short* __restrict__ act, const unsigned short* __restrict__ x, const unsigned char* __restrict__ gateW,                 \
        const unsigned char* __restrict__ upW, long long expertStride, long long rowBytes, const int4* __restrict__ tiles, int N, int K, \
        int gelu)                                                                                                                       \
    {                                                                                                                                   \
        mg_gateup<TYPE, false>(act, x, gateW, upW, expertStride, rowBytes, tiles, N, K, gelu, nullptr);                                \
    }                                                                                                                                   \
    extern "C" __global__ void __launch_bounds__(MG_THREADS) moe_grouped_down_##SUFFIX(                                                \
        float* __restrict__ out, const unsigned short* __restrict__ act, const unsigned char* __restrict__ downW, long long expertStride, \
        long long rowBytes, const int4* __restrict__ tiles, int N, int K)                                                               \
    {                                                                                                                                   \
        mg_down<TYPE, false>(out, act, downW, expertStride, rowBytes, tiles, N, K, nullptr);                                           \
    }                                                                                                                                   \
    extern "C" __global__ void __launch_bounds__(MG_THREADS) moe_grouped_gateup_ptr_##SUFFIX(                                          \
        unsigned short* __restrict__ act, const unsigned short* __restrict__ x, const unsigned long long* __restrict__ ptrs,            \
        long long rowBytes, const int4* __restrict__ tiles, int N, int K, int gelu)                                                     \
    {                                                                                                                                   \
        mg_gateup<TYPE, true>(act, x, nullptr, nullptr, 0, rowBytes, tiles, N, K, gelu, ptrs);                                         \
    }                                                                                                                                   \
    extern "C" __global__ void __launch_bounds__(MG_THREADS) moe_grouped_down_ptr_##SUFFIX(                                            \
        float* __restrict__ out, const unsigned short* __restrict__ act, const unsigned long long* __restrict__ ptrs, long long rowBytes, \
        const int4* __restrict__ tiles, int N, int K)                                                                                   \
    {                                                                                                                                   \
        mg_down<TYPE, true>(out, act, nullptr, 0, rowBytes, tiles, N, K, ptrs);                                                        \
    }

MG_KERNELS(q4k, MG_Q4K)
MG_KERNELS(q5k, MG_Q5K)
MG_KERNELS(q6k, MG_Q6K)
MG_KERNELS(q8_0, MG_Q8_0)
