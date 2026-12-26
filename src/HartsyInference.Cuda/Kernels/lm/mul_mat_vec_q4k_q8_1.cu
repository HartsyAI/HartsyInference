// Fused Q4_K × Q8_1 matrix-vector product for LLM decode, using __dp4a int8 dot products.
//
// This is the llama.cpp mul_mat_vec_q approach: the activation is pre-quantized to int8 (Q8_1,
// per-32-block scale + int-sum), the weight stays Q4_K, and each 32-lane group dots 4-bit weights
// against int8 activations with __dp4a (4 int8 MACs / instruction) — far less ALU per byte than the
// per-element float dequant, so the GEMV approaches memory bandwidth.
//
// Per sub-block j (32 elems, own 6-bit scale sc + min m, super-scale d + super-min dmin):
//   w[i] = d*sc*q[i] - dmin*m ;  x[i] ≈ xscale_j * xq[i]
//   dot_j = xscale_j * ( d*sc * Σ q[i]·xq[i]  -  dmin*m * Σ xq[i] )
//         = xscale_j * ( subScale * dp4a(q,xq) - subMin * xsum_j )
//
// Two entry points share the per-lane body:
//  - mul_mat_vec_q4k_q8_1: one WARP per output row. Each lane owns 32 elements (16 qs bytes, both
//    nibble planes) of a super-block, 8 lanes per super-block; a warp-shuffle reduction sums the row.
//    Weight and xq pointers must be 16-byte aligned (device allocations are 256-aligned).
//  - mul_mat_vec_q4k_q8_1_ksplit: one BLOCK per output row; the warps split the row's super-blocks
//    (stride blockDim.y) and combine through shared memory (deterministic order). Dispatched ONLY for
//    long-K/small-N shapes (ffn_down class, e.g. N=1536 → 1.1 waves of warps at warp-per-row, measured
//    51% of DRAM peak on DeepSeek-1.5B's 8960×1536) — at N ≥ ~2560 warp-per-row measured equal-or-
//    better (the 2026-07-22 round-1 sweep), so the host gates the split tightly.
//
// weight [N,K] Q4_K row-major; xq [M,K] int8; xd/xs [M,K/32] F32.
// Launch (standard): blockDim = (32, WARPS_PER_BLOCK); grid = (ceil(N/WARPS_PER_BLOCK), M).
// Launch (ksplit):   blockDim = (32, KSPLIT_WARPS);    grid = (N, M).

#include "q4k_q8_1_row.cuh"

#define WARP_SIZE 32

extern "C" __global__ void mul_mat_vec_q4k_q8_1(
    float* __restrict__ output,
    const signed char* __restrict__ xq,
    const float* __restrict__ xd,
    const float* __restrict__ xs,
    const unsigned char* __restrict__ weight,
    const float* __restrict__ bias,     // may be nullptr
    int N, int K, int M)
{
    const int lane = threadIdx.x;                          // 0..31
    const int n = blockIdx.x * blockDim.y + threadIdx.y;   // output row
    const int m = blockIdx.y;                              // batch row
    if (n >= N || m >= M) return;

    const int nsb = K / SUPER_ELEMS;
    const int kblocks = K / SUB_ELEMS;
    float acc = q4k_q8_1_row_partial(
        weight + (size_t)n * nsb * SUPER_BYTES,
        xq + (size_t)m * K, xd + (size_t)m * kblocks, xs + (size_t)m * kblocks,
        nsb, 0, 1, lane);

    #pragma unroll
    for (int o = WARP_SIZE / 2; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    if (lane == 0) {
        if (bias != nullptr) acc += bias[n];
        output[(size_t)m * N + n] = acc;
    }
}

extern "C" __global__ void mul_mat_vec_q4k_q8_1_ksplit(
    float* __restrict__ output,
    const signed char* __restrict__ xq,
    const float* __restrict__ xd,
    const float* __restrict__ xs,
    const unsigned char* __restrict__ weight,
    const float* __restrict__ bias,     // may be nullptr
    int N, int K, int M)
{
    const int lane = threadIdx.x;      // 0..31
    const int warp = threadIdx.y;      // all warps on the SAME row
    const int n = blockIdx.x;          // output row
    const int m = blockIdx.y;          // batch row
    if (n >= N || m >= M) return;

    const int nsb = K / SUPER_ELEMS;
    const int kblocks = K / SUB_ELEMS;
    float acc = q4k_q8_1_row_partial(
        weight + (size_t)n * nsb * SUPER_BYTES,
        xq + (size_t)m * K, xd + (size_t)m * kblocks, xs + (size_t)m * kblocks,
        nsb, warp, blockDim.y, lane);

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
