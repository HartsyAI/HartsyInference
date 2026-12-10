// Fused MoE decode kernels with Q6_K routed experts (see moe_fused_body.cuh); the shared expert is Q6_K or Q8_0.
#include "../lm/mul_mat_vec_q6k_q8_1.cu"
#include "../lm/mul_mat_vec_q8_0_q8_1.cu"

#define FUSED_SUFFIX _q6k

__device__ __forceinline__ long long fused_row_bytes(int K) { return (long long)(K / SUPER_ELEMS) * SUPER_BYTES; }

__device__ __forceinline__ float fused_row_partial(const unsigned char* w, const signed char* xq, const float* xd, const float* xs,
                                                   int K, int lane)
{
    return q6k_q8_1_row_partial(w, xq, xd, K / SUPER_ELEMS, 0, 1, lane);   // symmetric format: no int-sum term
}

#include "moe_fused_body.cuh"
