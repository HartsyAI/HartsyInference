#include "scalar.cuh"

__device__ __forceinline__ U32 pair(const U16* input, U32 index)
{
    return U32(input[index]) | (U32(input[index + 1]) << 16);
}

// A single warp computes one full 16x8 tile. The launcher checks alignment and dimensions.
extern "C" __global__ void hgemm_mma_sm80(const U16* a, const U16* b, U16* c, U32 m, U32 n, U32 k, float alpha)
{
    U32 lane;
    asm("mov.u32 %0, %%laneid;" : "=r"(lane));
    U32 group = lane >> 2;
    U32 offset = (lane & 3) * 2;
    U32 row = blockIdx.y * 16 + group;
    U32 column = blockIdx.x * 8;
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;

    #pragma unroll 1
    for (U32 base = 0; base < k; base += 16)
    {
        U32 low = row * k + base + offset;
        U32 high = (row + 8) * k + base + offset;
        U32 weight = (column + group) * k + base + offset;
        asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
            : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
            : "r"(pair(a, low)), "r"(pair(a, high)), "r"(pair(a, low + 8)), "r"(pair(a, high + 8)),
              "r"(pair(b, weight)), "r"(pair(b, weight + 8)));
    }

    U32 top = row * n + column + offset;
    U32 bottom = (row + 8) * n + column + offset;
    c[top] = F16::store(c0 * alpha);
    c[top + 1] = F16::store(c1 * alpha);
    c[bottom] = F16::store(c2 * alpha);
    c[bottom + 1] = F16::store(c3 * alpha);
}
