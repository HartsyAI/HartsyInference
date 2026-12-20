#pragma once

// Word-based reformulation of ggml's get_scale_min_k4: the 12 packed scale/min bytes are read as
// three aligned u32s (the 144-byte super-block keeps block+4 4-aligned) and the 6-bit fields are
// extracted with shifts — no per-byte global loads on the inner loop's critical path.
__device__ __forceinline__ void get_scale_min_k4_words(
    int j, unsigned int s0, unsigned int s1, unsigned int s2, unsigned int* d, unsigned int* m)
{
    if (j < 4) {
        *d = (s0 >> (8 * j)) & 63u;
        *m = (s1 >> (8 * j)) & 63u;
    } else {
        const int jj = 8 * (j - 4);
        *d = ((s2 >> jj) & 0x0Fu) | (((s0 >> (jj + 6)) & 3u) << 4);
        *m = (((s2 >> jj) >> 4) & 0x0Fu) | (((s1 >> (jj + 6)) & 3u) << 4);
    }
}
