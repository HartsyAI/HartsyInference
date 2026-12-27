#include "scalar.cuh"

template<bool Packed>
__device__ __forceinline__ U32 pair(const U16* input)
{
    if (Packed)
    {
        U32 value;
        asm("ld.global.b32 %0, [%1];" : "=r"(value) : "l"(input) : "memory");
        return value;
    }
    return U32(input[0]) | (U32(input[1]) << 16);
}

template<bool Packed>
__device__ __forceinline__ void tile(const U16* a, const U16* b, U16* c, U32 n, U32 k, float alpha)
{
    U32 lane;
    asm("mov.u32 %0, %%laneid;" : "=r"(lane));
    U32 group = lane >> 2;
    U32 offset = (lane & 3) * 2;
    U32 row = blockIdx.y * 16 + group;
    U32 column = blockIdx.x * 8;
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;

    // Form each lane's row pointers once. Each iteration advances all three by the same K offset.
    const U16* low = a + (row * k + offset);
    const U16* high = a + ((row + 8) * k + offset);
    const U16* weight = b + ((column + group) * k + offset);
    #pragma unroll 2
    for (U32 base = 0; base < k; base += 16)
    {
        asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
            : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
            : "r"(pair<Packed>(low + base)), "r"(pair<Packed>(high + base)), "r"(pair<Packed>(low + base + 8)), "r"(pair<Packed>(high + base + 8)),
              "r"(pair<Packed>(weight + base)), "r"(pair<Packed>(weight + base + 8)));
    }

    U32 top = row * n + column + offset;
    U32 bottom = (row + 8) * n + column + offset;
    c[top] = F16::store(c0 * alpha);
    c[top + 1] = F16::store(c1 * alpha);
    c[bottom] = F16::store(c2 * alpha);
    c[bottom + 1] = F16::store(c3 * alpha);
}

// One warp per 16x8 tile. K is a multiple of 16 and each lane starts on an even element.
// Slices can start two bytes into an allocation, so only use word loads for aligned bases.
extern "C" __global__ void hgemm_mma_sm80(const U16* a, const U16* b, U16* c, U32 m, U32 n, U32 k, float alpha)
{
    if (((reinterpret_cast<U64>(a) | reinterpret_cast<U64>(b)) & 3) == 0)
        tile<true>(a, b, c, n, k, alpha);
    else
        tile<false>(a, b, c, n, k, alpha);
}
