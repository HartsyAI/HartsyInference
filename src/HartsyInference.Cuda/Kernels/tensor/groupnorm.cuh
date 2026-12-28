#include "normalization.cuh"

extern "C" __global__ void ENTRY(groupnorm)(Value* out, const Value* input, const Value* weight, const Value* bias,
                                           U32 batch, U32 channels, U32 spatial, U32 groups, float epsilon)
{
    U32 perGroup = channels / groups;
    U32 first = (blockIdx.x % groups) * perGroup;
    U32 base = ((blockIdx.x / groups) * channels + first) * spatial;
    normalize<WITH_SILU>(out, input, weight, bias, base, perGroup * spatial, first, spatial, epsilon);
}
