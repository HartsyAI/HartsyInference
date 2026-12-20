// Shared Q4_0 weight helpers for dense and expert-indexed Q8_1 projections.
#pragma once

#include <cuda_fp16.h>

#define BLK_ELEMS 32
#define BLK_BYTES 18

// Per-lane partial dot over block-groups b0Start, b0Start+b0Stride, … (each group = 8 blocks).
__device__ __forceinline__ float q4_0_q8_1_row_partial(
    const unsigned char* __restrict__ wrow,
    const signed char* __restrict__ xqrow,
    const float* __restrict__ xdrow,
    int nblk, int b0Start, int b0Stride, int lane)
{
    const int g = lane >> 2;       // which of 8 blocks this iteration
    const int li = lane & 3;       // which 4-byte nibble chunk within the block

    float acc = 0.0f;
    for (int b0 = b0Start; b0 < nblk; b0 += b0Stride) {
        const int b = b0 + g;
        if (b < nblk) {
            const unsigned char* block = wrow + (size_t)b * BLK_BYTES;
            const float dw = __half2float(*(const __half*)block);
            const unsigned short* q16 = (const unsigned short*)(block + 2);
            const unsigned int qsw = (unsigned int)q16[li * 2 + 0] | ((unsigned int)q16[li * 2 + 1] << 16);
            const int wlo = __vsub4((int)(qsw & 0x0F0F0F0Fu), 0x08080808);
            const int whi = __vsub4((int)((qsw >> 4) & 0x0F0F0F0Fu), 0x08080808);
            const int xvlo = *reinterpret_cast<const int*>(xqrow + b * BLK_ELEMS + li * 4);
            const int xvhi = *reinterpret_cast<const int*>(xqrow + b * BLK_ELEMS + 16 + li * 4);
            int idot = __dp4a(wlo, xvlo, 0);
            idot = __dp4a(whi, xvhi, idot);
            acc += dw * xdrow[b] * (float)idot;
        }
    }
    return acc;
}
