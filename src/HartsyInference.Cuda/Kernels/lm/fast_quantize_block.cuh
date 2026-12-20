#pragma once

#define FAST_THREADS 256

// Quantizes one aligned 32-block held one value per lane (verbatim math of q8_1_quantize_block).
__device__ __forceinline__ void fast_quantize_block(signed char* __restrict__ xq, float* __restrict__ xd, float* __restrict__ xs,
                                                    float v, unsigned int lane)
{
    float amax = fabsf(v);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float scale = amax / 127.0f;
    const float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
    int q = __float2int_rn(v * inv);
    q = max(-127, min(127, q));
    xq[lane] = (signed char)q;
    int s = q;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane == 0) { xd[0] = scale; xs[0] = (float)s; }
}
