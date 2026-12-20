// Expert-indexed Q8_0 x Q8_1 GEMV (see moe_id_body.cuh). Wraps the dp4a row dot of Kernels/lm/q8_0_q8_1_row.cuh.
#include "../lm/q8_0_q8_1_row.cuh"

#define MOE_ID_SUFFIX _q8_0

__device__ __forceinline__ long long moe_id_row_bytes(int K) { return (long long)(K / BLK_ELEMS) * BLK_BYTES; }

__device__ __forceinline__ float moe_id_row_partial(const unsigned char* w, const signed char* xq, const float* xd,
                                                    const float* xs, int K, int warp, int warps, int lane)
{
    return q8_0_q8_1_row_partial(w, xq, xd, K / BLK_ELEMS, warp * 8, warps * 8, lane);   // symmetric format: no int-sum term
}

#include "moe_id_body.cuh"
