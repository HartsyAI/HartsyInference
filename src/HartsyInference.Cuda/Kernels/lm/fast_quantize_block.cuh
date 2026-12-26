#pragma once

#define FAST_THREADS 256

// Quantize one aligned 32-block held one value per lane. All 32 lanes must participate.
__device__ __forceinline__ void fast_quantize_block(signed char* __restrict__ xq, float* __restrict__ xd, float* __restrict__ xs,
                                                    float v, unsigned int lane)
{
    float amax = fabsf(v);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    float scale = amax / 127.0f;
    // At or below 2^-128 the reciprocal overflows. Keep the usual rounding order for every safe scale.
    float scaled = 0.0f;
    if (scale > __int_as_float(0x00200000)) {
        scaled = v * (1.0f / scale);
    } else if (amax > 0.0f) {
        // Preserve the smallest nonzero blocks even when amax / 127 rounded to zero.
        scale = fmaxf(scale, __int_as_float(1));
        scaled = __fdiv_rn(v, scale);
    }
    int q = __float2int_rn(scaled);
    q = max(-127, min(127, q));
    xq[lane] = (signed char)q;
    int s = q;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane == 0) { xd[0] = scale; xs[0] = (float)s; }
}
