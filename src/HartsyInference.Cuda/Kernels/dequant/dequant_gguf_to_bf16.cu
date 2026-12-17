// GGUF block quantization -> BF16 in one pass: Q8_0, Q4_0, Q5_0, Q4_K, Q5_K, Q6_K.
//
// The dequantize-then-cast the engine did for a quantized weight in a BF16 GEMM was two kernels over a half-width intermediate:
// dequant_<type>_to_f16 (one thread per element, a CUDA block per quant block) and moe_cast_f16_to_bf16_inplace. This kernel
// computes the same value and rounds it the same two times, in registers:
//
//     value  = the F32 arithmetic of dequant_<type>_to_f16 (same operations in the same order, written with explicit _rn
//              intrinsics so no multiply-add contraction can differ between the two builds)
//     f16    = __float2half(value)                       (round to nearest even, the F16 the old kernel stored)
//     bf16   = __float2bfloat16_rn(__half2float(f16))    (round to nearest even, what the cast kernel did)
//
// so the output is bit-identical to dequant_<type>_to_f16 followed by moe_cast_f16_to_bf16_inplace, including infinities and NaN.
// Each thread produces eight consecutive elements and stores them as one 16-byte vector: the caller passes a 16-byte aligned
// output and an element count that is a multiple of 8 (the host falls back to the two-kernel route otherwise).
//
// Launch: grid = ceil(groupCount / 256), block = 256; groupCount = elements / 8. Kernel arguments: output, input, groupCount.

#include <cuda_fp16.h>
#include <cuda_bf16.h>

__device__ __forceinline__ unsigned int bf16_pair(float lo, float hi)
{
    const unsigned short a = __bfloat16_as_ushort(__float2bfloat16_rn(__half2float(__float2half(lo))));
    const unsigned short b = __bfloat16_as_ushort(__float2bfloat16_rn(__half2float(__float2half(hi))));
    return (unsigned int)a | ((unsigned int)b << 16);
}

__device__ __forceinline__ void store8(unsigned short* output, unsigned int group, const float v[8])
{
    uint4 packed = make_uint4(bf16_pair(v[0], v[1]), bf16_pair(v[2], v[3]), bf16_pair(v[4], v[5]), bf16_pair(v[6], v[7]));
    reinterpret_cast<uint4*>(output)[group] = packed;
}

// Canonical ggml get_scale_min_k4 (as in dequant_q4_k_to_f16.cu).
__device__ __forceinline__ void get_scale_min_k4(int j, const unsigned char* q, unsigned char* d, unsigned char* m)
{
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
    }
}

// Q8_0: 34 bytes per 32 elements [F16 d][32 int8]; four threads per block.
extern "C" __global__ void dequant_q8_0_to_bf16(unsigned short* __restrict__ output, const unsigned char* __restrict__ input, unsigned int groupCount)
{
    const unsigned int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= groupCount) return;
    const unsigned char* block = input + (size_t)(g >> 2) * 34;
    const float d = __half2float(*(const __half*)block);
    const signed char* qs = (const signed char*)(block + 2) + (g & 3) * 8;
    float v[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) v[k] = __fmul_rn(d, (float)qs[k]);
    store8(output, g, v);
}

// Q4_0: 18 bytes per 32 elements [F16 d][16 bytes, low nibbles are elements 0..15, high nibbles 16..31]; four threads per block.
extern "C" __global__ void dequant_q4_0_to_bf16(unsigned short* __restrict__ output, const unsigned char* __restrict__ input, unsigned int groupCount)
{
    const unsigned int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= groupCount) return;
    const unsigned char* block = input + (size_t)(g >> 2) * 18;
    const float d = __half2float(*(const __half*)block);
    const unsigned int part = g & 3;
    const unsigned char* qs = block + 2 + (part & 1) * 8;
    float v[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int nib = (int)(part < 2 ? (qs[k] & 0x0F) : (qs[k] >> 4)) - 8;
        v[k] = __fmul_rn((float)nib, d);
    }
    store8(output, g, v);
}

// Q5_0: 22 bytes per 32 elements [F16 d][uint32 qh][16 bytes qs]; four threads per block.
extern "C" __global__ void dequant_q5_0_to_bf16(unsigned short* __restrict__ output, const unsigned char* __restrict__ input, unsigned int groupCount)
{
    const unsigned int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= groupCount) return;
    const unsigned char* block = input + (size_t)(g >> 2) * 22;
    const float d = __half2float(*(const __half*)block);
    const unsigned int qh = (unsigned int)block[2] | ((unsigned int)block[3] << 8) | ((unsigned int)block[4] << 16) | ((unsigned int)block[5] << 24);
    const unsigned int part = g & 3;
    const unsigned char* qs = block + 6 + (part & 1) * 8;
    float v[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const unsigned int tid = part * 8 + k;
        const unsigned int nib = part < 2 ? (qs[k] & 0x0F) : (qs[k] >> 4);
        const unsigned int bit = (qh >> tid) & 1u;
        const int q = (int)(nib | (bit << 4)) - 16;
        v[k] = __fmul_rn((float)q, d);
    }
    store8(output, g, v);
}

// Q4_K: 144 bytes per 256 elements [F16 d][F16 dmin][12 bytes scales][128 bytes quants]; 32 threads per super-block (four per 32-element sub-block).
extern "C" __global__ void dequant_q4_k_to_bf16(unsigned short* __restrict__ output, const unsigned char* __restrict__ input, unsigned int groupCount)
{
    const unsigned int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= groupCount) return;
    const unsigned char* block = input + (size_t)(g >> 5) * 144;
    const unsigned int t = g & 31;
    const int j = (int)(t >> 2);
    const int i0 = (int)(t & 3) * 8;
    const float d = __half2float(*(const __half*)block);
    const float dmin = __half2float(*(const __half*)(block + 2));
    unsigned char sc, mm;
    get_scale_min_k4(j, block + 4, &sc, &mm);
    const float subScale = __fmul_rn(d, (float)sc);
    const float subMin = __fmul_rn(dmin, (float)mm);
    const unsigned char* quants = block + 16 + (j / 2) * 32 + i0;
    const int shift = (j % 2 == 0) ? 0 : 4;
    float v[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int q = (quants[k] >> shift) & 0x0F;
        v[k] = __fsub_rn(__fmul_rn(subScale, (float)q), subMin);
    }
    store8(output, g, v);
}

// Q5_K: 176 bytes per 256 elements [F16 d][F16 dmin][12 bytes scales][32 bytes high bits][128 bytes low nibbles]; 32 threads per super-block.
extern "C" __global__ void dequant_q5_k_to_bf16(unsigned short* __restrict__ output, const unsigned char* __restrict__ input, unsigned int groupCount)
{
    const unsigned int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= groupCount) return;
    const unsigned char* block = input + (size_t)(g >> 5) * 176;
    const unsigned int t = g & 31;
    const int j = (int)(t >> 2);
    const int i0 = (int)(t & 3) * 8;
    const float d = __half2float(*(const __half*)block);
    const float dmin = __half2float(*(const __half*)(block + 2));
    unsigned char sc, mm;
    get_scale_min_k4(j, block + 4, &sc, &mm);
    const float subScale = __fmul_rn(d, (float)sc);
    const float subMin = __fmul_rn(dmin, (float)mm);
    const unsigned char* highBits = block + 16 + i0;
    const unsigned char* lowBits = block + 48 + (j / 2) * 32 + i0;
    const int lowShift = (j % 2 == 0) ? 0 : 4;
    float v[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int low = (lowBits[k] >> lowShift) & 0x0F;
        const int high = ((highBits[k] >> j) & 0x01) << 4;
        v[k] = __fsub_rn(__fmul_rn(subScale, (float)(low | high)), subMin);
    }
    store8(output, g, v);
}

// Q6_K: 210 bytes per 256 elements [128 bytes ql][64 bytes qh][16 int8 scales][F16 d]; 32 threads per super-block, each eight consecutive elements of one 32-element group.
extern "C" __global__ void dequant_q6_k_to_bf16(unsigned short* __restrict__ output, const unsigned char* __restrict__ input, unsigned int groupCount)
{
    const unsigned int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= groupCount) return;
    const unsigned char* block = input + (size_t)(g >> 5) * 210;
    const unsigned int t = g & 31;
    const int half = (int)(t >> 4);                 // which 128-element half
    const int e0 = (int)(t & 15) * 8;               // first element within the half
    const int grp = e0 >> 5;                        // 0..3: the stride-32 group, as q1..q4 of dequant_q6_k_to_f16
    const int l0 = e0 & 31;                         // first l within the group
    const int isOffset = l0 / 16;
    const unsigned char* qlH = block + half * 64;
    const unsigned char* qhH = block + 128 + half * 32;
    const signed char* scH = (const signed char*)(block + 192) + half * 8;
    const float d = __half2float(*(const __half*)(block + 208));
    const float scale = __fmul_rn(d, (float)scH[isOffset + 2 * grp]);
    const int qlOffset = (grp & 1) * 32;
    const int qlShift = (grp >> 1) * 4;
    const int qhShift = grp * 2;
    float v[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int l = l0 + k;
        const int lowPart = qlShift == 0 ? (qlH[l + qlOffset] & 0x0F) : (qlH[l + qlOffset] >> 4);
        const int q = (lowPart | (((qhH[l] >> qhShift) & 0x03) << 4)) - 32;
        v[k] = __fmul_rn(scale, (float)q);
    }
    store8(output, g, v);
}
