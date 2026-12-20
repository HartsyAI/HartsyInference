// Fused Q4_0 × Q8_1 matrix-vector product for LLM decode, using __dp4a int8 dot products.
//
// Q4_0 is the legacy/baseline GGUF quant (older Ollama default tags, e.g. llama3 Q4_0) and the
// int8-activation approach mirrors mul_mat_vec_q8_0_q8_1: activation pre-quantized to Q8_1
// (per-32-block scale), weight nibbles unpacked whole-word and shifted to signed with __vsub4
// (w = d·(q−8), q ∈ [0,15] ⇒ q−8 ∈ [−8,7] fits int8), so no separate min/int-sum term:
//
//   dot_b = d_w[b] * xd[b] * Σ (q[i]−8)·xq[i]
//
// Q4_0 block: 32 elements / 18 bytes: [2 B fp16 d][16 B nibbles]; element i<16 = low nibble of
// qs[i], element i≥16 = high nibble of qs[i−16] (matches Codec_Q4_0 / mul_mat_vec_q4_0_f32).
//
// Layout: one WARP per output row; each iteration covers 8 consecutive blocks (g = lane>>2 →
// block, li = lane&3 → 4 nibble bytes = elements li*4..+3 of BOTH planes, 2 dp4a/lane/block).
// 18-byte blocks are only 2-byte aligned → u16 assembly loads (llama.cpp get_int_b2 pattern).
//
// weight [N,K] Q4_0 row-major; xq [M,K] int8; xd [M,K/32] F32.
// Launch: blockDim = (32, WARPS_PER_BLOCK); grid = (ceil(N/WARPS_PER_BLOCK), M). Requires K % 32 == 0.

#include "q4_0_q8_1_row.cuh"

#define WARP_SIZE 32

extern "C" __global__ void mul_mat_vec_q4_0_q8_1(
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
    float acc = q4_0_q8_1_row_partial(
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
