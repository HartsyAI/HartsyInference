// The fused row-indexed affine and the standalone linear quantizer must produce identical
// E4M3 codes for the same F32 result and static checkpoint scale.
#include "../dequant/block_scale.cuh"

extern "C" __global__ void dit_affine_broadcast_rowindexed_to_fp8_f32(
    unsigned char* __restrict__ outputFp8,
    const float* __restrict__ input,
    const float* __restrict__ scaleTable,
    const float* __restrict__ shiftTable,
    const int* __restrict__ rowIndex,
    const float* __restrict__ inputScale,
    unsigned int dim,
    unsigned long long total)
{
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;

    unsigned int d = (unsigned int)(i % dim);
    unsigned long long row = i / dim;
    size_t tIdx = (size_t)rowIndex[row] * dim + d;

    float v = input[i] * (1.0f + scaleTable[tIdx]);
    if (shiftTable != 0) v += shiftTable[tIdx];
    outputFp8[i] = quantize_activation_e4m3(v, inputScale[0]);
}
