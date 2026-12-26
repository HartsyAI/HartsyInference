// Fused Q6_K × Q8_1 matrix-vector product for LLM decode, using __dp4a int8 dot products.
//
// Q6_K is the lm_head quant type on K-quant models (the single largest GEMV, run every token) and
// half the ffn_down/attn_v layers in Q4_K_M schemes. Same approach as mul_mat_vec_q4k_q8_1: the
// activation is pre-quantized to int8 (Q8_1, per-32-block scale), the 6-bit weights are unpacked
// four-at-a-time into a SIMD int (values 0..63), shifted to signed via per-byte subtract 32
// (__vsub4), and dotted with __dp4a. Q6_K scales are signed per-16-element int8 (symmetric, no min
// term), and a lane's 4 consecutive elements never span a 16-group, so each dp4a result is scaled
// by exactly one (d * sc):
//
//   dot_group = d * sc[g] * Σ (q[i]-32)·xq[i]
//
// Q6_K super-block: 256 elements / 210 bytes:
//   [128 B ql (low 4 bits)] [64 B qh (high 2 bits, 4/byte)] [16 B int8 scales] [2 B fp16 d]
// Element mapping (canonical ggml, half n∈{0,1}, l∈0..31, quadrant q∈0..3 at elem n*128+q*32+l):
//   ql byte = ql[n*64 + (q&1)*32 + l], nibble = (q>>1) ? high : low; qh bits = qh[n*32+l] >> (2q).
//
// Layout: one WARP per output row; 32 lanes = 2 halves × 2 ql-pairs × 8 u16-pair positions.
// Each lane loads its 4 ql bytes ONCE and processes both of their nibble planes (quadrants p and
// p+2, 2 dp4a / lane / super-block) — a plane-per-lane split would load every ql byte twice.
// 210-byte blocks are only 2-byte aligned → u16 assembly loads.
//
// weight [N,K] Q6_K row-major; xq [M,K] int8; xd [M,K/32] F32.
// Launch: blockDim = (32, WARPS_PER_BLOCK); grid = (ceil(N/WARPS_PER_BLOCK), M). Requires K % 256 == 0.

#include "q6k_q8_1_row.cuh"

#define WARP_SIZE 32

extern "C" __global__ void mul_mat_vec_q6k_q8_1(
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

    const int nsb = K / SUPER_ELEMS;
    float acc = q6k_q8_1_row_partial(
        weight + (size_t)n * nsb * SUPER_BYTES,
        xq + (size_t)m * K, xd + (size_t)m * (K / 32),
        nsb, 0, 1, lane);

    #pragma unroll
    for (int o = WARP_SIZE / 2; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    if (lane == 0) {
        if (bias != nullptr) acc += bias[n];
        output[(size_t)m * N + n] = acc;
    }
}

// Block-per-row K-split (long-K/small-N shapes; see mul_mat_vec_q4k_q8_1.cu's ksplit notes).
extern "C" __global__ void mul_mat_vec_q6k_q8_1_ksplit(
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

    const int nsb = K / SUPER_ELEMS;
    float acc = q6k_q8_1_row_partial(
        weight + (size_t)n * nsb * SUPER_BYTES,
        xq + (size_t)m * K, xd + (size_t)m * (K / 32),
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
