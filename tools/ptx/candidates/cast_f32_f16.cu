#include "scalar.cuh"

extern "C" __global__ void cast_f32_to_f16(U16* out, const float* input, U32 count)
{
    U32 i = index1d();
    if (i < count)
        out[widen(i)] = F16::store(input[widen(i)]);
}

extern "C" __global__ void cast_f16_to_f32(float* out, const U16* input, U32 count)
{
    U32 i = index1d();
    if (i < count)
        out[widen(i)] = F16::load(input[widen(i)]);
}
