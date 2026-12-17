// Dequantize ggml NVFP4 (GGUF type 40) → F16 on GPU.
//
// NVFP4 layout (ggml-common.h block_nvfp4): 64 elements per block, 36 bytes/block.
//   [4 bytes UE4M3 scales, one per 16 elements][32 bytes of 4-bit E2M1 codes]
// In each 16-element sub-block s, byte j (0..7) of qs[s*8 ..] holds element j in its low nibble and element j+8 in its high nibble.
// Reconstruction (ggml-quants.c dequantize_row_nvfp4):
//   y = kvalues_fp4[nibble] * ggml_ue4m3_to_fp32(scale)
// where kvalues_fp4 is the E2M1 table doubled to stay integral, and ggml_ue4m3_to_fp32 halves to compensate: zero and 0x7F decode to 0,
// the top bit is ignored.
//
// The product of a 4-bit code (at most 12) and a 3-bit-mantissa scale is exact in F16, so nothing is rounded here. A tensor's own
// output scale (the NVFP4 GGUF ".scale" tensors) is not applied: it rides in the GEMM alpha (Tensor.Fp8ScaleFactor).
//
// Launch: gridDim.x = blockCount, blockDim.x = 64. Each CUDA block handles one NVFP4 block, one thread per element.

#include <cuda_fp16.h>

#define BLOCK_ELEMS 64
#define BLOCK_BYTES 36

__device__ __forceinline__ float nvfp4_ue4m3_to_f32(unsigned int x)
{
    if (x == 0u || x == 0x7Fu) return 0.0f;
    const int exp = (int)((x >> 3) & 0xFu);
    const int man = (int)(x & 0x7u);
    const float raw = (exp == 0) ? ldexpf((float)man, -9) : ldexpf(1.0f + (float)man * 0.125f, exp - 7);
    return raw * 0.5f;
}

__device__ __forceinline__ float nvfp4_code(unsigned int nibble)
{
    // ggml kvalues_fp4: {0, 1, 2, 3, 4, 6, 8, 12} and the same magnitudes negated.
    const float magnitudes[8] = {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f, 8.0f, 12.0f};
    const float m = magnitudes[nibble & 7u];
    return (nibble & 8u) ? -m : m;
}

extern "C" __global__ void dequant_nvfp4_gguf_to_f16(
    __half* __restrict__ output,
    const unsigned char* __restrict__ input,
    unsigned int blockCount)
{
    const unsigned int b = blockIdx.x;
    if (b >= blockCount) return;

    const unsigned char* block = input + (size_t)b * BLOCK_BYTES;
    const unsigned int tid = threadIdx.x;
    if (tid < BLOCK_ELEMS) {
        const unsigned int sub = tid >> 4;
        const unsigned int j = tid & 15u;
        const unsigned char packed = block[4 + sub * 8 + (j & 7u)];
        const unsigned int nibble = (j < 8u) ? (packed & 0x0Fu) : (packed >> 4);
        output[(size_t)b * BLOCK_ELEMS + tid] = __float2half(nvfp4_code(nibble) * nvfp4_ue4m3_to_f32(block[sub]));
    }
}
