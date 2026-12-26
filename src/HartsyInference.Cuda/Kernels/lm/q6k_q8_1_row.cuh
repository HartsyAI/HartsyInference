// Shared Q6K weight helpers for dense and expert-indexed Q8_1 projections.
#pragma once

#include <cuda_fp16.h>

#define SUPER_ELEMS 256
#define SUPER_BYTES 210

__device__ __forceinline__ int load_int_2aligned(const unsigned char* p)
{
    const unsigned short* p16 = (const unsigned short*)p;
    return (int)((unsigned int)p16[0] | ((unsigned int)p16[1] << 16));
}

// Per-lane partial dot over super-blocks sbStart, sbStart+sbStride, … of one output row.
__device__ __forceinline__ float q6k_q8_1_row_partial(
    const unsigned char* __restrict__ wrow,
    const signed char* __restrict__ xqrow,
    const float* __restrict__ xdrow,
    int nsb, int sbStart, int sbStride, int lane)
{
    const int li = lane & 7;               // u16-pair position (4 consecutive bytes)
    const int p = (lane >> 3) & 1;         // ql pair: quadrants p (lo nibble) and p+2 (hi nibble)
    const int h = lane >> 4;               // half-super-block 0..1
    const int qlOff = h * 64 + p * 32 + li * 4;
    const int qhOff = h * 32 + li * 4;
    const int elemOff0 = h * 128 + p * 32 + li * 4;
    const int elemOff1 = elemOff0 + 64;    // quadrant p+2
    const int scOff0 = h * 8 + p * 2 + (li >> 2);
    const int scOff1 = scOff0 + 4;         // (p+2)*2 − p*2

    float acc = 0.0f;
    #pragma unroll 4   // independent loads of several blocks in flight; the adds into acc keep their order
    for (int sb = sbStart; sb < nsb; sb += sbStride) {
        const unsigned char* block = wrow + (size_t)sb * SUPER_BYTES;
        const unsigned char* qh = block + 128;
        const signed char* scales = (const signed char*)(block + 192);
        const float d = __half2float(*(const __half*)(block + 208));
        const signed char* xb = xqrow + sb * SUPER_ELEMS;
        const float* xdb = xdrow + sb * 8;

        // Issue every load up front (same latency-hiding structure the float Q6_K kernel needed —
        // see mul_mat_vec_q6k_f32.cu), then unpack and accumulate.
        const int qlw = load_int_2aligned(block + qlOff);
        const int qhw = load_int_2aligned(qh + qhOff);
        const signed char sc0 = scales[scOff0];
        const signed char sc1 = scales[scOff1];
        const int xv0 = *reinterpret_cast<const int*>(xb + elemOff0);
        const int xv1 = *reinterpret_cast<const int*>(xb + elemOff1);
        const float xs0 = xdb[elemOff0 >> 5];
        const float xs1 = xdb[elemOff1 >> 5];

        const int packed0 = ((unsigned int)qlw & 0x0F0F0F0F)
                          | ((((unsigned int)qhw >> (2 * p)) & 0x03030303) << 4);
        const int packed1 = (((unsigned int)qlw >> 4) & 0x0F0F0F0F)
                          | ((((unsigned int)qhw >> (2 * p + 4)) & 0x03030303) << 4);
        const int q0 = __vsub4(packed0, 0x20202020);   // 0..63 → signed −32..31 per byte
        const int q1 = __vsub4(packed1, 0x20202020);

        const int idot0 = __dp4a(q0, xv0, 0);
        const int idot1 = __dp4a(q1, xv1, 0);
        acc += d * (float)sc0 * xs0 * (float)idot0;
        acc += d * (float)sc1 * xs1 * (float)idot1;
    }
    return acc;
}
