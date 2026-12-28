#pragma once

typedef unsigned short U16;
typedef unsigned int U32;
typedef unsigned long long U64;

__device__ __forceinline__ U32 index1d()
{
    return blockIdx.x * blockDim.x + threadIdx.x;
}

// Widen before scaling to keep the original shift and add address calculation.
__device__ __forceinline__ U64 widen(U32 index)
{
    U64 offset;
    asm("cvt.u64.u32 %0, %1;" : "=l"(offset) : "r"(index));
    return offset;
}

struct F32
{
    typedef float Value;
    static __device__ float load(Value value) { return value; }
    static __device__ Value store(float value) { return value; }
};

struct F16
{
    typedef U16 Value;

    static __device__ float load(Value value)
    {
        float result;
        asm("cvt.f32.f16 %0, %1;" : "=f"(result) : "h"(value));
        return result;
    }

    static __device__ Value store(float value)
    {
        U16 result;
        asm("cvt.rn.f16.f32 %0, %1;" : "=h"(result) : "f"(value));
        return result;
    }
};

struct BF16
{
    typedef U16 Value;

    static __device__ float load(Value value)
    {
        return __uint_as_float(U32(value) << 16);
    }

    static __device__ Value store(float value)
    {
        U32 bits = __float_as_uint(value);
        U32 top = bits >> 16;
        // Keep the sign and payload of a quieted NaN, even for a low-only payload.
        if ((bits & 0x7fffffffu) > 0x7f800000u)
            return U16(top | 0x40u);
        return U16((bits + 0x7fffu + (top & 1u)) >> 16);
    }
};
