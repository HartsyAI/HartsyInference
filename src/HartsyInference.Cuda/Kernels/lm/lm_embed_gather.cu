// Device-indexed embedding gather for half- and bfloat16-stored tables. Same contract as lm_embed_gather_decode_f32
// (lm_f32.cu): the row index comes from a persistent 1-int device buffer, so a captured decode step can chain the
// sampled token into the next embed without a host round trip. The table keeps its stored dtype on the device; the
// widened F32 row is written out.
#include <cuda_fp16.h>
#include <cuda_bf16.h>

extern "C" __global__ void lm_embed_gather_decode_f16(
    float* __restrict__ output,
    const __half* __restrict__ embedTable,
    const int* __restrict__ tokenId,
    unsigned int hidden)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hidden) return;
    output[i] = __half2float(embedTable[(size_t)tokenId[0] * hidden + i]);
}

extern "C" __global__ void lm_embed_gather_decode_bf16(
    float* __restrict__ output,
    const __nv_bfloat16* __restrict__ embedTable,
    const int* __restrict__ tokenId,
    unsigned int hidden)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hidden) return;
    output[i] = __bfloat162float(embedTable[(size_t)tokenId[0] * hidden + i]);
}

// A Q8_0-packed table (blocks of 32: an f16 scale, then 32 int8), read as stored: element i of the row is scale * q, the host
// codec's dequantization, so the row equals the host decode bit for bit.
extern "C" __global__ void lm_embed_gather_decode_q8_0(
    float* __restrict__ output,
    const unsigned char* __restrict__ embedTable,
    const int* __restrict__ tokenId,
    unsigned int hidden)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hidden) return;
    const size_t rowBytes = (size_t)(hidden / 32) * 34;
    const unsigned char* block = embedTable + (size_t)tokenId[0] * rowBytes + (size_t)(i / 32) * 34;
    const float scale = __half2float(*reinterpret_cast<const __half*>(block));
    output[i] = scale * (float)reinterpret_cast<const signed char*>(block + 2)[i % 32];
}
