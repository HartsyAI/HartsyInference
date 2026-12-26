#pragma once

// W8A8 and ConvRot share the same row format. A zero multiplier selects direct division
// by the stored scale for tiny rows. Ordinary rows retain the rounding of 127 / peak.
struct RowInt8Scale
{
    float scale;
    float multiplier;
};

__device__ __forceinline__ RowInt8Scale row_int8_scale(float peak)
{
    if (peak == 0.0f) return {1.0f, 1.0f};
    float scale = peak / 127.0f;
    // 127 / peak overflows at and below 127 * 2^-128. The next FP32 peak is safe.
    if (peak <= 127.0f * __int_as_float(0x00200000))
        return {fmaxf(scale, __int_as_float(1)), 0.0f};
    return {scale, 127.0f / peak};
}

__device__ __forceinline__ signed char row_int8_code(float value, RowInt8Scale factors)
{
    float scaled = factors.multiplier == 0.0f ? __fdiv_rn(value, factors.scale) : value * factors.multiplier;
    return (signed char)max(-127, min(127, __float2int_rn(scaled)));
}
