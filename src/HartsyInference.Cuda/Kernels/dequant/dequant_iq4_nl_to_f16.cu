// Dequantize IQ4_NL → F16 on GPU.
//
// IQ4_NL layout (32 elements per block, 18 bytes, canonical ggml block_iq4_nl): [2 bytes FP16 d][16 bytes nibbles],
// low nibble = element i, high nibble = element i + 16, every nibble an index into kvalues_iq4nl (IQ4_XS's table).
//
// Four warps per CTA, one quant block per warp. A partial final CTA skips the excess warps.

#include <cuda_fp16.h>

#define BLOCK_ELEMS 32
#define BLOCK_BYTES 18

// The signed IQ4_NL codebook, four bytes per register, low byte first.
// A register permutation avoids a divergent constant-memory load for each weight.
__device__ __forceinline__ int iq4_nl_value(unsigned q)
{
    const unsigned lo = __byte_perm(0xbfad9881u, 0xf6eaddcfu, q);
    const unsigned hi = __byte_perm(0x26190d01u, 0x71594535u, q);
    return (signed char)(q < 8 ? lo : hi);
}

extern "C" __global__ void dequant_iq4_nl_to_f16(
    __half* __restrict__ output,
    const unsigned char* __restrict__ input,
    unsigned int blockCount)
{
    const unsigned int b = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (b >= blockCount) return;

    const unsigned char* block = input + (size_t)b * BLOCK_BYTES;
    const float d = __half2float(*(const __half*)block);
    const unsigned int tid = threadIdx.x & 31;
    const unsigned char byte = block[2 + (tid & 15)];
    const int q = (tid < 16) ? (byte & 0xF) : (byte >> 4);
    output[(size_t)b * BLOCK_ELEMS + tid] = __float2half(d * (float)iq4_nl_value(q));
}

// One warp per weight row. Keep the signed codebook in lanes 0..15 so the inner
// loop avoids divergent constant-memory reads. Reuse each decoded value across
// the routed tokens without changing any one token's F32 accumulation order.
template<int Rows, int Unroll>
__device__ __forceinline__ void iq4_nl_rows(
    float* __restrict__ output,
    const float* __restrict__ input,
    const unsigned char* __restrict__ weight,
    const float* __restrict__ bias,
    int N, int K, int M)
{
    const int lane = threadIdx.x;
    const int n = blockIdx.x * blockDim.y + threadIdx.y;
    const int m = blockIdx.y;
    if (n >= N || m + Rows > M) return;

    const int blocks = K / BLOCK_ELEMS;
    const unsigned char* row = weight + (size_t)n * blocks * BLOCK_BYTES;
    const float* x = input + (size_t)m * K;
    const int code = iq4_nl_value(lane & 15);
    const int shift = (lane >> 4) * 4;
    float sum[Rows] = {};
    #pragma unroll Unroll
    for (int b = 0; b < blocks; ++b) {
        const unsigned char* block = row + (size_t)b * BLOCK_BYTES;
        const float scale = __half2float(*(const __half*)block);
        const int index = (block[2 + (lane & 15)] >> shift) & 15;
        const int value = __shfl_sync(0xffffffffu, code, index);
        const float w = scale * (float)value;
        #pragma unroll
        for (int i = 0; i < Rows; ++i)
            sum[i] += w * x[(size_t)i * K + b * BLOCK_ELEMS + lane];
    }
    #pragma unroll
    for (int i = 0; i < Rows; ++i) {
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            sum[i] += __shfl_down_sync(0xffffffffu, sum[i], offset);
        if (lane == 0)
            output[(size_t)(m + i) * N + n] = bias ? sum[i] + bias[n] : sum[i];
    }
}

// Keep a separate entry for decode so the batch's register footprint never limits it.
extern "C" __global__ void mul_mat_vec_iq4_nl_f32(
    float* output, const float* input, const unsigned char* weight, const float* bias, int N, int K, int M)
{
    iq4_nl_rows<1, 4>(output, input, weight, bias, N, K, M);
}

// Launch a single grid.y slice. M is uniform across the grid and each specialization
// keeps exactly M accumulators in registers without a row mask in the inner loop.
extern "C" __global__ void mul_mat_vec_iq4_nl_f32_mb(
    float* output, const float* input, const unsigned char* weight, const float* bias, int N, int K, int M)
{
    switch (M) {
        case 2: iq4_nl_rows<2, 2>(output, input, weight, bias, N, K, M); break;
        case 3: iq4_nl_rows<3, 2>(output, input, weight, bias, N, K, M); break;
        case 4: iq4_nl_rows<4, 2>(output, input, weight, bias, N, K, M); break;
        case 5: iq4_nl_rows<5, 2>(output, input, weight, bias, N, K, M); break;
        case 6: iq4_nl_rows<6, 2>(output, input, weight, bias, N, K, M); break;
        case 7: iq4_nl_rows<7, 2>(output, input, weight, bias, N, K, M); break;
        case 8: iq4_nl_rows<8, 2>(output, input, weight, bias, N, K, M); break;
    }
}
