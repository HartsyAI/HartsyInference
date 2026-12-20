// Raw tensor casts. Per-tensor scales belong to the caller. Keep the original module and E4M3 exports.
#include "block_scale.cuh"

// E5M2 uses the high byte of a half. Round once from float, including on either side of a half tie.
__device__ __forceinline__ unsigned char f32_to_e5m2(float value)
{
    unsigned int bits = __float_as_uint(value);
    unsigned int sign = (bits >> 24) & 0x80u;
    unsigned int mag = bits & 0x7FFFFFFFu;
    if (mag > 0x7F800000u) return (unsigned char)(sign | 0x7Eu);
    if (mag >= 0x47700000u) return (unsigned char)(sign | 0x7Cu); // 61440 rounds to infinity
    if (mag < 0x38800000u) // below 2^-14, steps of 2^-16 include the carry into the first normal
        return (unsigned char)(sign | __float2uint_rn(__uint_as_float(mag) * 65536.0f));
    unsigned int rounded = (mag + 0xFFFFFu + ((mag >> 21) & 1u)) >> 21;
    return (unsigned char)(sign | (rounded - ((127u - 15u) << 2)));
}

// Checkpoint tensors interpret 0x7F and 0xFF as +/-480, just like the shared scale decoder.
__device__ __forceinline__ unsigned short e4m3_to_f16(unsigned char code)
{
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(nvfp4_e4m3_decode(code)));
    return h;
}

extern "C" __global__ void cast_f8e4m3_to_f16(
    unsigned short* output, const unsigned char* input, unsigned int count)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) output[i] = e4m3_to_f16(input[i]);
}

extern "C" __global__ void cast_f8e4m3_to_f32(
    float* output, const unsigned char* input, unsigned int count)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) output[i] = nvfp4_e4m3_decode(input[i]);
}

extern "C" __global__ void cast_f16_to_f8e4m3(
    unsigned char* output, const unsigned short* input, unsigned int count)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) output[i] = f32_to_e4m3(h16_to_f32(input[i]));
}

extern "C" __global__ void cast_bf16_to_f8e4m3(
    unsigned char* output, const unsigned short* input, unsigned int count)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) output[i] = f32_to_e4m3(__uint_as_float((unsigned int)input[i] << 16));
}

extern "C" __global__ void cast_f32_to_f8e4m3(
    unsigned char* output, const float* input, unsigned int count)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) output[i] = f32_to_e4m3(input[i]);
}

extern "C" __global__ void cast_f8e5m2_to_f16(
    unsigned short* output, const unsigned char* input, unsigned int count)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) output[i] = (unsigned short)input[i] << 8;
}

extern "C" __global__ void cast_f8e5m2_to_f32(
    float* output, const unsigned char* input, unsigned int count)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) output[i] = h16_to_f32((unsigned short)input[i] << 8);
}

extern "C" __global__ void cast_f16_to_f8e5m2(
    unsigned char* output, const unsigned short* input, unsigned int count)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) output[i] = f32_to_e5m2(h16_to_f32(input[i]));
}

extern "C" __global__ void cast_bf16_to_f8e5m2(
    unsigned char* output, const unsigned short* input, unsigned int count)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) output[i] = f32_to_e5m2(__uint_as_float((unsigned int)input[i] << 16));
}

extern "C" __global__ void cast_f32_to_f8e5m2(
    unsigned char* output, const float* input, unsigned int count)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) output[i] = f32_to_e5m2(input[i]);
}
