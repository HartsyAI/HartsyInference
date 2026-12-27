#include "activation.cuh"

typedef Scalar::Value Value;

extern "C" __global__ void ENTRY(elementwise_add)(Value* out, const Value* a, const Value* b, U32 count)
{
    U32 i = index1d();
    if (i < count)
        out[i] = Scalar::store(Scalar::load(a[i]) + Scalar::load(b[i]));
}

extern "C" __global__ void ENTRY(elementwise_mul)(Value* out, const Value* a, const Value* b, U32 count)
{
    U32 i = index1d();
    if (i < count)
        out[i] = Scalar::store(Scalar::load(a[i]) * Scalar::load(b[i]));
}

extern "C" __global__ void ENTRY(elementwise_scale)(Value* out, const Value* input, float scale, U32 count)
{
    U32 i = index1d();
    if (i < count)
        out[i] = Scalar::store(Scalar::load(input[i]) * scale);
}

extern "C" __global__ void ENTRY(elementwise_silu)(Value* out, const Value* input, U32 count)
{
    U32 i = index1d();
    if (i < count)
        out[i] = Scalar::store(silu(Scalar::load(input[i])));
}

extern "C" __global__ void ENTRY(elementwise_gelu)(Value* out, const Value* input, U32 count)
{
    U32 i = index1d();
    if (i < count)
        out[i] = Scalar::store(gelu(Scalar::load(input[i])));
}

extern "C" __global__ void ENTRY(elementwise_clamp)(Value* out, const Value* input, float low, float high, U32 count)
{
    U32 i = index1d();
    if (i < count)
        out[i] = Scalar::store(fminf(fmaxf(Scalar::load(input[i]), low), high));
}
