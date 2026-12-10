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

// The 32 values k0..k0+31 (k0 a multiple of 32) of one quantized row, as ggml's dequantize_row_* computes them in F32.
template <int TYPE>
__device__ __forceinline__ void mg_dequant32(const unsigned char* __restrict__ row, int k0, float* v)
{
    if (TYPE == MG_Q4K || TYPE == MG_Q5K) {
        const int blockBytes = TYPE == MG_Q4K ? 144 : 176;
        const unsigned char* b = row + (size_t)(k0 >> 8) * blockBytes;
        const int s = (k0 >> 5) & 7;
        const float d = mg_half(b), dmin = mg_half(b + 2);
        int sc, mn;
        mg_scale_min_k4(s, b + 4, &sc, &mn);
        const float d1 = d * sc, m1 = dmin * mn;
        const int shift = (s & 1) * 4;
        if (TYPE == MG_Q4K) {
            const unsigned char* q = b + 16 + (s >> 1) * 32;
            #pragma unroll
            for (int l = 0; l < 32; ++l) v[l] = d1 * ((q[l] >> shift) & 0xF) - m1;
        } else {
            const unsigned char* qh = b + 16;
            const unsigned char* q = b + 48 + (s >> 1) * 32;
            const int hbit = 1 << s;
            #pragma unroll
            for (int l = 0; l < 32; ++l) v[l] = d1 * (((q[l] >> shift) & 0xF) + ((qh[l] & hbit) ? 16 : 0)) - m1;
        }
    } else if (TYPE == MG_Q6K) {
        const unsigned char* b = row + (size_t)(k0 >> 8) * 210;
        const int s = (k0 >> 5) & 7, h = s >> 2, quarter = s & 3;
        const unsigned char* ql = b + 64 * h + (quarter & 1) * 32;
        const unsigned char* qh = b + 128 + 32 * h;
        const signed char* sc = (const signed char*)(b + 192) + 8 * h + 2 * quarter;
        const float d = mg_half(b + 208);
        const int shiftL = (quarter >> 1) * 4, shiftH = quarter * 2;
        #pragma unroll
        for (int l = 0; l < 32; ++l) {
            const int q = ((ql[l] >> shiftL) & 0xF) | (((qh[l] >> shiftH) & 3) << 4);
            v[l] = d * sc[l >> 4] * (q - 32);
        }
    } else {
        const unsigned char* b = row + (size_t)(k0 >> 5) * 34;
        const float d = mg_half(b);
        const signed char* q = (const signed char*)(b + 2);
        #pragma unroll
        for (int l = 0; l < 32; ++l) v[l] = d * q[l];
    }
}

// Dequantizes this thread's 32 values of the weight tile (row n0 + tid / 2, values k0 + (tid & 1) * 32 ..) into dst as BF16.
template <int TYPE>
__device__ __forceinline__ void mg_load_weights(unsigned short* __restrict__ dst, const unsigned char* __restrict__ w, long long rowBytes,
                                                int n0, int N, int k0)
{
    const int n = threadIdx.x >> 1, half = threadIdx.x & 1;
    float v[32];
    if (n0 + n < N) {
        mg_dequant32<TYPE>(w + (size_t)(n0 + n) * rowBytes, k0 + half * 32, v);
    } else {
        #pragma unroll
        for (int l = 0; l < 32; ++l) v[l] = 0.0f;
    }
    unsigned int* out = reinterpret_cast<unsigned int*>(dst + n * MG_LD + half * 32);
    #pragma unroll
    for (int l = 0; l < 16; ++l) {
        out[l] = (unsigned int)__bfloat16_as_ushort(__float2bfloat16_rn(v[2 * l]))
               | ((unsigned int)__bfloat16_as_ushort(__float2bfloat16_rn(v[2 * l + 1])) << 16);
    }
}

// The tile's activation rows k0..k0+MG_BK into As; rows past the tile are zero.
__device__ __forceinline__ void mg_load_rows(unsigned short* __restrict__ As, const unsigned short* __restrict__ x, int first, int count,
                                             int K, int k0)
{
    #pragma unroll
    for (int i = 0; i < (MG_BM * MG_BK / 8) / MG_THREADS; ++i) {
        const int c = threadIdx.x + i * MG_THREADS, r = c >> 3, cc = c & 7;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (r < count) v = *reinterpret_cast<const uint4*>(x + (size_t)(first + r) * K + k0 + cc * 8);
        *reinterpret_cast<uint4*>(As + r * MG_LD + cc * 8) = v;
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

template <int TYPE>
__device__ __forceinline__ void mg_gateup(unsigned short* __restrict__ act, const unsigned short* __restrict__ x,
                                          const unsigned char* __restrict__ gateW, const unsigned char* __restrict__ upW,
                                          long long expertStride, long long rowBytes, const int4* __restrict__ tiles, int N, int K, int gelu)
{
    __shared__ __align__(16) unsigned short As[MG_BM * MG_LD];
    __shared__ __align__(16) unsigned short Bg[MG_BN * MG_LD];
    __shared__ __align__(16) unsigned short Bu[MG_BN * MG_LD];
    const int4 tile = tiles[blockIdx.y];
    const int n0 = blockIdx.x * MG_BN;
    const unsigned char* gw = gateW + (size_t)tile.x * expertStride;
    const unsigned char* uw = upW + (size_t)tile.x * expertStride;
    float accG[2][4][4], accU[2][4][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            #pragma unroll
            for (int c = 0; c < 4; ++c) { accG[i][j][c] = 0.0f; accU[i][j][c] = 0.0f; }

    for (int k0 = 0; k0 < K; k0 += MG_BK) {
        mg_load_rows(As, x, tile.y, tile.z, K, k0);
        mg_load_weights<TYPE>(Bg, gw, rowBytes, n0, N, k0);
        mg_load_weights<TYPE>(Bu, uw, rowBytes, n0, N, k0);
        __syncthreads();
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

template <int TYPE>
__device__ __forceinline__ void mg_down(float* __restrict__ out, const unsigned short* __restrict__ act, const unsigned char* __restrict__ downW,
                                        long long expertStride, long long rowBytes, const int4* __restrict__ tiles, int N, int K)
{
    __shared__ __align__(16) unsigned short As[MG_BM * MG_LD];
    __shared__ __align__(16) unsigned short Bd[MG_BN * MG_LD];
    const int4 tile = tiles[blockIdx.y];
    const int n0 = blockIdx.x * MG_BN;
    const unsigned char* dw = downW + (size_t)tile.x * expertStride;
    float acc[2][4][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            #pragma unroll
            for (int c = 0; c < 4; ++c) acc[i][j][c] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += MG_BK) {
        mg_load_rows(As, act, tile.y, tile.z, K, k0);
        mg_load_weights<TYPE>(Bd, dw, rowBytes, n0, N, k0);
        __syncthreads();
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
        mg_gateup<TYPE>(act, x, gateW, upW, expertStride, rowBytes, tiles, N, K, gelu);                                                \
    }                                                                                                                                   \
    extern "C" __global__ void __launch_bounds__(MG_THREADS) moe_grouped_down_##SUFFIX(                                                \
        float* __restrict__ out, const unsigned short* __restrict__ act, const unsigned char* __restrict__ downW, long long expertStride, \
        long long rowBytes, const int4* __restrict__ tiles, int N, int K)                                                               \
    {                                                                                                                                   \
        mg_down<TYPE>(out, act, downW, expertStride, rowBytes, tiles, N, K);                                                           \
    }

MG_KERNELS(q4k, MG_Q4K)
MG_KERNELS(q5k, MG_Q5K)
MG_KERNELS(q6k, MG_Q6K)
MG_KERNELS(q8_0, MG_Q8_0)
