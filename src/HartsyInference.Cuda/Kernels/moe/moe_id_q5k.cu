// Expert-indexed Q5_K x Q8_1 GEMV (see moe_id_body.cuh). Wraps the dp4a row dot of Kernels/lm/mul_mat_vec_q5k_q8_1.cu.
#include "q5k_row.cuh"

#define MOE_ID_SUFFIX _q5k

__device__ __forceinline__ long long moe_id_row_bytes(int K) { return (long long)(K / SUPER_ELEMS) * SUPER_BYTES; }

__device__ __forceinline__ float moe_id_row_partial(const unsigned char* w, const signed char* xq, const float* xd,
                                                    const float* xs, int K, int warp, int warps, int lane)
{
    return q5k_q8_1_row_partial(w, xq, xd, xs, K / SUPER_ELEMS, warp, warps, lane);
}

#include "moe_id_body.cuh"
