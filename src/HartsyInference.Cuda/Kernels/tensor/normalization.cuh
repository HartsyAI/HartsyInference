#pragma once
#include "reduction.cuh"

typedef Scalar::Value Value;

template<bool WithSilu>
__device__ __forceinline__ void normalize(Value* out, const Value* input, const Value* weight, const Value* bias,
                                          U32 base, U32 count, U32 firstChannel, U32 spatial, float epsilon)
{
    float sum = 0.0f;
    for (U32 i = threadIdx.x; i < count; i += blockDim.x)
        sum += Scalar::load(input[widen(base + i)]);
    float mean = __fdiv_rn(reduce256<false>(sum), float(count));

    float squares = 0.0f;
    for (U32 i = threadIdx.x; i < count; i += blockDim.x)
    {
        float delta = Scalar::load(input[widen(base + i)]) - mean;
        squares = __fmaf_rn(delta, delta, squares);
    }
    float variance = __fdiv_rn(reduce256<false>(squares), float(count));
    float inverse;
    asm("rsqrt.approx.f32 %0, %1;" : "=f"(inverse) : "f"(variance + epsilon));

    for (U32 i = threadIdx.x; i < count; i += blockDim.x)
    {
        U32 channel = firstChannel + i / spatial;
        float scaled = (Scalar::load(input[widen(base + i)]) - mean) * inverse;
        float result = __fmaf_rn(scaled, Scalar::load(weight[widen(channel)]), Scalar::load(bias[widen(channel)]));
        out[widen(base + i)] = Scalar::store(WithSilu ? silu(result) : result);
    }
}
