// Fused MoE decode kernels with Q8_0 routed experts (see moe_fused_body.cuh); the shared expert is Q8_0.
#include "../lm/mul_mat_vec_q8_0_q8_1.cu"

#define FUSED_SUFFIX _q8_0

__device__ __forceinline__ long long fused_row_bytes(int K) { return (long long)(K / BLK_ELEMS) * BLK_BYTES; }

__device__ __forceinline__ float fused_row_partial(const unsigned char* w, const signed char* xq, const float* xd, const float* xs,
                                                   int K, int lane)
{
    return q8_0_q8_1_row_partial(w, xq, xd, K / BLK_ELEMS, 0, 8, lane);   // symmetric format: no int-sum term
}

#include "moe_fused_body.cuh"
