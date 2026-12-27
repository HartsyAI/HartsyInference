#include "normalization.cuh"

extern "C" __global__ void ENTRY(layernorm)(Value* out, const Value* input, const Value* weight, const Value* bias,
                                           U32 width, U32 rows, float epsilon)
{
    if (blockIdx.x < rows)
        normalize<false>(out, input, weight, bias, blockIdx.x * width, width, 0, 1, epsilon);
}
