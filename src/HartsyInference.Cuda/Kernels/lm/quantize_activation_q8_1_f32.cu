// Quantize an F32 activation vector to int8 with a per-32-block scale + int-sum (Q8_1-style),
// so the decode GEMV can dot it against quantized weights via __dp4a (int8) instead of per-element
// float dequant. Producing this once per Linear input lets every output row reuse it.
//
//   x   : [M, K] F32
//   xq  : [M, K] int8            (x[i] ≈ xd[block] * xq[i])
//   xd  : [M, K/32] F32          per-32-block scale = amax/127, floored to the smallest positive float for nonzero blocks
//   xs  : [M, K/32] F32          sum of the block's int8 values (for the Q4_K min term)
//
// Launch: one warp (32 lanes) per 32-block, 8 warps per CUDA block;
// grid = ceil(M*K/32 / 8), blockDim = (32, 8). Warps are independent (no barriers).

#include "fast_quantize_block.cuh"

extern "C" __global__ void quantize_activation_q8_1_f32(
    signed char* __restrict__ xq,
    float* __restrict__ xd,
    float* __restrict__ xs,
    const float* __restrict__ x,
    int nblocks)
{
    const int blk = blockIdx.x * blockDim.y + threadIdx.y;
    if (blk >= nblocks) return;
    const int lane = threadIdx.x;               // 0..31

    const size_t offset = (size_t)blk * 32;
    fast_quantize_block(xq + offset, xd + blk, xs + blk, x[offset + lane], lane);
}
