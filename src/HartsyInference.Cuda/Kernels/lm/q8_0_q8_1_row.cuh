// Shared Q8_0 weight row dot for dense and expert-indexed Q8_1 projections.
#pragma once

#include <cuda_fp16.h>

#define BLK_ELEMS 32
#define BLK_BYTES 34

// Per-lane partial dot over block-groups b0Start, b0Start+b0Stride, … (each group = 8 blocks).
__device__ __forceinline__ float q8_0_q8_1_row_partial(
    const unsigned char* __restrict__ wrow,
    const signed char* __restrict__ xqrow,
    const float* __restrict__ xdrow,
    int nblk, int b0Start, int b0Stride, int lane)
{
    const int g = lane >> 2;       // which of 8 blocks this iteration
    const int li = lane & 3;       // which 8-elem chunk within the block

    float acc = 0.0f;
    #pragma unroll 4   // independent loads of several blocks in flight; the adds into acc keep their order
    for (int b0 = b0Start; b0 < nblk; b0 += b0Stride) {
        const int b = b0 + g;
        if (b < nblk) {
            const unsigned char* block = wrow + (size_t)b * BLK_BYTES;
            const float dw = __half2float(*(const __half*)block);
            const unsigned short* q16 = (const unsigned short*)(block + 2);
            const unsigned int w16a = q16[li * 4 + 0];
            const unsigned int w16b = q16[li * 4 + 1];
            const unsigned int w16c = q16[li * 4 + 2];
            const unsigned int w16d = q16[li * 4 + 3];
            const int2 xv = *reinterpret_cast<const int2*>(xqrow + b * BLK_ELEMS + li * 8);
            const int wq0 = (int)(w16a | (w16b << 16));
            const int wq1 = (int)(w16c | (w16d << 16));
            int idot = __dp4a(wq0, xv.x, 0);
            idot = __dp4a(wq1, xv.y, idot);
            acc += dw * xdrow[b] * (float)idot;
        }
    }
    return acc;
}
