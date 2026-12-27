#include "scalar.cuh"

extern "C" __global__ void cast_bf16_to_f32(float* out, const U16* input, U32 count)
{
    U32 i = index1d();
    if (i < count)
        out[widen(i)] = BF16::load(input[widen(i)]);
}

extern "C" __global__ void cast_f32_to_bf16(U16* out, const float* input, U32 count)
{
    U32 i = index1d();
    if (i < count)
        out[widen(i)] = BF16::store(input[widen(i)]);
}
