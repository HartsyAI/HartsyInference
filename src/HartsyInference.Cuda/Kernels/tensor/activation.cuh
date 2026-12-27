#pragma once
#include "scalar.cuh"

__device__ __forceinline__ float expApprox(float x)
{
    float result;
    float arg = x * __uint_as_float(0x3fb8aa3bu);
    asm("ex2.approx.f32 %0, %1;" : "=f"(result) : "f"(arg));
    return result;
}

__device__ __forceinline__ float reciprocal(float x)
{
    float result;
    asm("rcp.approx.f32 %0, %1;" : "=f"(result) : "f"(x));
    return result;
}

__device__ __forceinline__ float silu(float x)
{
    return x * reciprocal(expApprox(-x) + 1.0f);
}

__device__ __forceinline__ float gelu(float x)
{
    float cube = x * x * x;
    // Preserve the fused rounding of the original GELU implementation.
    float corrected = __fmaf_rn(__uint_as_float(0x3d372713u), cube, x);
    float inner = __fmul_rn(__uint_as_float(0x3f4c422au), corrected);
    float tanhValue = __fmaf_rn(2.0f, reciprocal(expApprox(-(2.0f * inner)) + 1.0f), -1.0f);
    return x * (0.5f * (1.0f + tanhValue));
}
