#include "reduction.cuh"

extern "C" __global__ void ENTRY(softmax)(Scalar::Value* data, U32 width, U32 rows)
{
    if (blockIdx.x >= rows)
        return;

    Scalar::Value* row = data + widen(blockIdx.x * width);
    float localMax = __uint_as_float(0xff800000u);
    for (U32 i = threadIdx.x; i < width; i += blockDim.x)
        localMax = fmaxf(localMax, Scalar::load(row[widen(i)]));
    float maximum = reduce256<true>(localMax);

    float sum = 0.0f;
    for (U32 i = threadIdx.x; i < width; i += blockDim.x)
    {
        float value = expApprox(Scalar::load(row[widen(i)]) - maximum);
        row[widen(i)] = Scalar::store(value);
        // The denominator uses full precision even when the numerator is stored in half.
        sum += value;
    }

    float inverse = reciprocal(reduce256<false>(sum));
    for (U32 i = threadIdx.x; i < width; i += blockDim.x)
        row[widen(i)] = Scalar::store(Scalar::load(row[widen(i)]) * inverse);
}
