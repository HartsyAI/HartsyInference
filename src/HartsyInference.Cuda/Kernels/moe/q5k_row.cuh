// The per-lane Q5_K x Q8_1 row dot of Kernels/lm/mul_mat_vec_q5k_q8_1.cu as a device function, for the expert-indexed and fused MoE kernels:
// the same lane layout and the same per-super-block order, so a row's sum equals the dense decode GEMV's. Super-blocks sbStart,
// sbStart + sbStride, ... (a warp-split caller passes its warp and warp count).
#include "../lm/mul_mat_vec_q5k_q8_1.cu"

__device__ __forceinline__ float q5k_q8_1_row_partial(
    const unsigned char* __restrict__ wrow,
    const signed char* __restrict__ xqrow,
    const float* __restrict__ xdrow,
    const float* __restrict__ xsrow,
    int nsb, int sbStart, int sbStride, int lane)
{
    const int j = lane >> 2;               // sub-block 0..7
    const int base_i = (lane & 3) << 3;    // 0,8,16,24
    const int nibbleShift = (j & 1) ? 4 : 0;
    const int subByteBase = (j >> 1) * SUB_ELEMS + base_i;
    const int xElemBase = j * SUB_ELEMS + base_i;
    const bool minLane = (lane & 3) == 0;  // one lane per sub-block adds the min term

    float acc = 0.0f;
    for (int sb = sbStart; sb < nsb; sb += sbStride) {
        const unsigned char* block = wrow + (size_t)sb * SUPER_BYTES;
        const unsigned int ddmin = *(const unsigned int*)block;
        const float d = __half2float(__ushort_as_half((unsigned short)(ddmin & 0xFFFFu)));
        const float dmin = __half2float(__ushort_as_half((unsigned short)(ddmin >> 16)));
        const unsigned int* sc32 = (const unsigned int*)(block + 4);
        const unsigned char* highBits = block + 16;
        const unsigned char* qs = block + 48;

        unsigned int sc, mm;
        get_scale_min_k4_words(j, sc32[0], sc32[1], sc32[2], &sc, &mm);
        const float subScale = d * (float)sc;
        const float subMin = dmin * (float)mm;

        const int2 xqp = *reinterpret_cast<const int2*>(xqrow + sb * SUPER_ELEMS + xElemBase);
        const uint2 qpack = *reinterpret_cast<const uint2*>(qs + subByteBase);
        const uint2 hpack = *reinterpret_cast<const uint2*>(highBits + base_i);

        const int wq0 = (int)(((qpack.x >> nibbleShift) & 0x0F0F0F0Fu) | (((hpack.x >> j) & 0x01010101u) << 4));
        const int wq1 = (int)(((qpack.y >> nibbleShift) & 0x0F0F0F0Fu) | (((hpack.y >> j) & 0x01010101u) << 4));

        int idot = __dp4a(wq0, xqp.x, 0);
        idot = __dp4a(wq1, xqp.y, idot);

        const int subBlock = sb * 8 + j;
        const float xscale = xdrow[subBlock];
        acc += xscale * subScale * (float)idot;
        if (minLane) acc -= xscale * subMin * xsrow[subBlock];
    }
    return acc;
}
