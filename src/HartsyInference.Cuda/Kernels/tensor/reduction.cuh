#pragma once
#include "activation.cuh"

// The launcher supplies 256 threads and shared storage for 256 floats.
template<bool Maximum>
__device__ __forceinline__ float reduce256(float value)
{
    extern __shared__ float sdata[];
    U32 lane = threadIdx.x;
    sdata[lane] = value;
    __syncthreads();
    #pragma unroll 1
    for (U32 stride = 128; stride; stride >>= 1)
    {
        if (lane < stride)
        {
            float left = sdata[lane];
            float right = sdata[lane + stride];
            sdata[lane] = Maximum ? fmaxf(left, right) : left + right;
        }
        __syncthreads();
    }

    float result = sdata[0];
    __syncthreads();
    return result;
}
