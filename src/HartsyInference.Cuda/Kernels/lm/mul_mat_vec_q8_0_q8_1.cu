// Fused Q8_0 × Q8_1 matrix-vector product for LLM decode, using __dp4a int8 dot products.
//
// Same approach as mul_mat_vec_q4k_q8_1: the activation is pre-quantized to int8 (Q8_1, per-32-block
// scale), the weight is already int8 (Q8_0), so each 32-elem block reduces to 8 __dp4a instructions
// across the warp instead of 32 scalar float dequant-multiply chains. Q8_0 is symmetric (no min
// term), so only the activation scale is needed — no int-sum correction:
//
//   dot_b = d_w[b] * xd[b] * Σ q[i]·xq[i]
//
// Layout: one WARP per output row. Each iteration the warp covers 8 consecutive 32-elem blocks:
// lanes are split into 8 groups of 4 (g = lane>>2 → block, li = lane&3 → the block's li-th 8-elem
// chunk, 2 dp4a per lane per block — the 2-dp4a shape amortizes the per-block scale broadcast and
// doubles the independent int work per lane vs a 1-dp4a-per-lane split). A Q8_0 block is 34 bytes
// (2 B fp16 d + 32 B int8), so quant bytes are only 2-byte aligned — 4-byte operands are assembled
// from aligned u16 loads (llama.cpp's get_int_b2 pattern).
//
// weight [N,K] Q8_0 row-major; xq [M,K] int8; xd [M,K/32] F32.
// Launch: blockDim = (32, WARPS_PER_BLOCK); grid = (ceil(N/WARPS_PER_BLOCK), M). Requires K % 32 == 0.

#include <cuda_fp16.h>

#define BLK_ELEMS 32
#define BLK_BYTES 34
#define WARP_SIZE 32

// Per-lane partial dot over block-groups b0Start, b0Start+b0Stride, … (each group = 8 blocks).
__device__ __forceinline__ float q8_0_q8_1_row_partial(
    const unsigned char* __restrict__ wrow,
    const signed char* __restrict__ xqrow,
    const float* __restrict__ xdrow,
    int nblk, int b0Start, int b0Stride, int lane)
{
    const int g = lane >> 2;       // which of 8 blocks this iteration
    const int li = lane & 3;       // which 8-elem chunk within the block

    float acc = 0.0f;
    #pragma unroll 4   // independent loads of several blocks in flight; the adds into acc keep their order
    for (int b0 = b0Start; b0 < nblk; b0 += b0Stride) {
        const int b = b0 + g;
        if (b < nblk) {
            const unsigned char* block = wrow + (size_t)b * BLK_BYTES;
            const float dw = __half2float(*(const __half*)block);
            const unsigned short* q16 = (const unsigned short*)(block + 2);
            const unsigned int w16a = q16[li * 4 + 0];
            const unsigned int w16b = q16[li * 4 + 1];
            const unsigned int w16c = q16[li * 4 + 2];
            const unsigned int w16d = q16[li * 4 + 3];
            const int2 xv = *reinterpret_cast<const int2*>(xqrow + b * BLK_ELEMS + li * 8);
            const int wq0 = (int)(w16a | (w16b << 16));
            const int wq1 = (int)(w16c | (w16d << 16));
            int idot = __dp4a(wq0, xv.x, 0);
            idot = __dp4a(wq1, xv.y, idot);
            acc += dw * xdrow[b] * (float)idot;
        }
    }
    return acc;
}

extern "C" __global__ void mul_mat_vec_q8_0_q8_1(
    float* __restrict__ output,
    const signed char* __restrict__ xq,
    const float* __restrict__ xd,
    const unsigned char* __restrict__ weight,
    const float* __restrict__ bias,     // may be nullptr
    int N, int K, int M)
{
    const int lane = threadIdx.x;                          // 0..31
    const int n = blockIdx.x * blockDim.y + threadIdx.y;   // output row
    const int m = blockIdx.y;                              // batch row
    if (n >= N || m >= M) return;

    const int nblk = K / BLK_ELEMS;
    float acc = q8_0_q8_1_row_partial(
        weight + (size_t)n * nblk * BLK_BYTES,
        xq + (size_t)m * K, xd + (size_t)m * nblk,
        nblk, 0, 8, lane);

    #pragma unroll
    for (int o = WARP_SIZE / 2; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    if (lane == 0) {
        if (bias != nullptr) acc += bias[n];
        output[(size_t)m * N + n] = acc;
    }
}

// Block-per-row K-split (long-K/small-N shapes; see mul_mat_vec_q4k_q8_1.cu's ksplit notes).
extern "C" __global__ void mul_mat_vec_q8_0_q8_1_ksplit(
    float* __restrict__ output,
    const signed char* __restrict__ xq,
    const float* __restrict__ xd,
    const unsigned char* __restrict__ weight,
    const float* __restrict__ bias,     // may be nullptr
    int N, int K, int M)
{
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int n = blockIdx.x;
    const int m = blockIdx.y;
    if (n >= N || m >= M) return;

    const int nblk = K / BLK_ELEMS;
    float acc = q8_0_q8_1_row_partial(
        weight + (size_t)n * nblk * BLK_BYTES,
        xq + (size_t)m * K, xd + (size_t)m * nblk,
        nblk, warp * 8, (int)blockDim.y * 8, lane);

    #pragma unroll
    for (int o = WARP_SIZE / 2; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);

    __shared__ float partial[16];
    if (lane == 0) partial[warp] = acc;
    __syncthreads();
    if (warp == 0 && lane == 0) {
        float sum = 0.0f;
        for (int w = 0; w < (int)blockDim.y; ++w) sum += partial[w];
        if (bias != nullptr) sum += bias[n];
        output[(size_t)m * N + n] = sum;
    }
}

// Multi-row variants: up to Q8_MB activation rows share one pass over the weight. The decode step's CFG pair runs M=2,
// and the single-row kernels above read the whole weight once per row. Each row keeps the single-row kernel's exact
// per-lane sequence and shuffle tree, so every output is bit-identical to a per-row launch of the kernel above.
// Staging the activation rows in shared memory was measured slower: each block would reload K bytes per row for only
// a few warps of weight, so the activation traffic outweighs the saved weight pass.
#define Q8_MB 4

__device__ __forceinline__ void q8_0_q8_1_block_accumulate(
    float (&acc)[Q8_MB], const unsigned char* __restrict__ wrow, const signed char* __restrict__ xq,
    const float* __restrict__ xd, int K, int nblk, int mBase, int M, int b, int li)
{
    const unsigned char* block = wrow + (size_t)b * BLK_BYTES;
    const float dw = __half2float(*(const __half*)block);
    const unsigned short* q16 = (const unsigned short*)(block + 2);
    const unsigned int w16a = q16[li * 4 + 0];
    const unsigned int w16b = q16[li * 4 + 1];
    const unsigned int w16c = q16[li * 4 + 2];
    const unsigned int w16d = q16[li * 4 + 3];
    const int wq0 = (int)(w16a | (w16b << 16));
    const int wq1 = (int)(w16c | (w16d << 16));
    #pragma unroll
    for (int j = 0; j < Q8_MB; ++j) {
        const int m = mBase + j;
        if (m < M) {
            const int2 xv = *reinterpret_cast<const int2*>(xq + (size_t)m * K + b * BLK_ELEMS + li * 8);
            int idot = __dp4a(wq0, xv.x, 0);
            idot = __dp4a(wq1, xv.y, idot);
            acc[j] += dw * xd[(size_t)m * nblk + b] * (float)idot;
        }
    }
}

// The warp-per-row body of the multi-row kernel for block column bx.
__device__ __forceinline__ void q8_0_q8_1_mb_rows(
    float* __restrict__ output,
    const signed char* __restrict__ xq,
    const float* __restrict__ xd,
    const unsigned char* __restrict__ weight,
    const float* __restrict__ bias,
    int N, int K, int M, int bx)
{
    const int lane = threadIdx.x;
    const int n = bx * blockDim.y + threadIdx.y;
    const int mBase = blockIdx.y * Q8_MB;
    if (n >= N) return;
    const int nblk = K / BLK_ELEMS;
    const unsigned char* wrow = weight + (size_t)n * nblk * BLK_BYTES;
    const int g = lane >> 2;
    const int li = lane & 3;
    float acc[Q8_MB];
    #pragma unroll
    for (int j = 0; j < Q8_MB; ++j) acc[j] = 0.0f;
    #pragma unroll 8   // independent weight loads in flight; the adds into acc keep their order
    for (int b0 = 0; b0 < nblk; b0 += 8) {
        const int b = b0 + g;
        if (b < nblk) q8_0_q8_1_block_accumulate(acc, wrow, xq, xd, K, nblk, mBase, M, b, li);
    }
    #pragma unroll
    for (int j = 0; j < Q8_MB; ++j) {
        float a = acc[j];
        #pragma unroll
        for (int o = WARP_SIZE / 2; o > 0; o >>= 1) a += __shfl_down_sync(0xffffffffu, a, o);
        if (lane == 0 && mBase + j < M) {
            if (bias != nullptr) a += bias[n];
            output[(size_t)(mBase + j) * N + n] = a;
        }
    }
}

// One warp per output row; grid = (ceil(N / WARPS_PER_BLOCK), ceil(M / Q8_MB)).
extern "C" __global__ void mul_mat_vec_q8_0_q8_1_mb(
    float* __restrict__ output,
    const signed char* __restrict__ xq,
    const float* __restrict__ xd,
    const unsigned char* __restrict__ weight,
    const float* __restrict__ bias,     // may be nullptr
    int N, int K, int M)
{
    q8_0_q8_1_mb_rows(output, xq, xd, weight, bias, N, K, M, blockIdx.x);
}

// Several weights of the same K against the same activation rows in one launch (a layer's projections of one input): the block
// columns of weight s are [start[s], start[s + 1]), and each row runs the warp-per-row body above, so every output is bit-identical
// to a launch of mul_mat_vec_q8_0_q8_1_mb on that weight alone.
#define Q8_MULTI_MAX 4
struct Q8MultiWeights
{
    unsigned long long output[Q8_MULTI_MAX];
    unsigned long long weight[Q8_MULTI_MAX];
    int rows[Q8_MULTI_MAX];
    int start[Q8_MULTI_MAX + 1];
};

// grid = (start[count], ceil(M / Q8_MB)), block = (32, WARPS_PER_BLOCK).
extern "C" __global__ void mul_mat_vec_q8_0_q8_1_mb_multi(
    const Q8MultiWeights w,
    const signed char* __restrict__ xq,
    const float* __restrict__ xd,
    int count, int K, int M)
{
    // Constant indices only: a dynamic index into the parameter struct would copy it to local memory in every thread.
    const int bx = (int)blockIdx.x;
    unsigned long long out = w.output[0], wt = w.weight[0];
    int rows = w.rows[0], first = 0;
    #pragma unroll
    for (int s = 1; s < Q8_MULTI_MAX; ++s) {
        if (s < count && bx >= w.start[s]) { out = w.output[s]; wt = w.weight[s]; rows = w.rows[s]; first = w.start[s]; }
    }
    q8_0_q8_1_mb_rows((float*)out, xq, xd, (const unsigned char*)wt, nullptr, rows, K, M, bx - first);
}

// Block per output row with a K-split across the block's warps; grid = (N, ceil(M / Q8_MB)).
extern "C" __global__ void mul_mat_vec_q8_0_q8_1_ksplit_mb(
    float* __restrict__ output,
    const signed char* __restrict__ xq,
    const float* __restrict__ xd,
    const unsigned char* __restrict__ weight,
    const float* __restrict__ bias,     // may be nullptr
    int N, int K, int M)
{
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int n = blockIdx.x;
    const int mBase = blockIdx.y * Q8_MB;
    if (n >= N) return;
    const int nblk = K / BLK_ELEMS;
    const unsigned char* wrow = weight + (size_t)n * nblk * BLK_BYTES;
    const int g = lane >> 2;
    const int li = lane & 3;
    float acc[Q8_MB];
    #pragma unroll
    for (int j = 0; j < Q8_MB; ++j) acc[j] = 0.0f;
    #pragma unroll 8
    for (int b0 = warp * 8; b0 < nblk; b0 += (int)blockDim.y * 8) {
        const int b = b0 + g;
        if (b < nblk) q8_0_q8_1_block_accumulate(acc, wrow, xq, xd, K, nblk, mBase, M, b, li);
    }
    // One slot per warp: blockDim.y must be at most 16, the cap GemvKsplitWarps imposes on the launch (CudaKernels.cs).
    __shared__ float partial[Q8_MB][16];
    #pragma unroll
    for (int j = 0; j < Q8_MB; ++j) {
        float a = acc[j];
        #pragma unroll
        for (int o = WARP_SIZE / 2; o > 0; o >>= 1) a += __shfl_down_sync(0xffffffffu, a, o);
        if (lane == 0) partial[j][warp] = a;
    }
    __syncthreads();
    if (warp == 0 && lane == 0) {
        for (int j = 0; j < Q8_MB && mBase + j < M; ++j) {
            float sum = 0.0f;
            for (int w = 0; w < (int)blockDim.y; ++w) sum += partial[j][w];
            if (bias != nullptr) sum += bias[n];
            output[(size_t)(mBase + j) * N + n] = sum;
        }
    }
}
