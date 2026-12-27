#include "scalar.cuh"

typedef Scalar::Value Value;

extern "C" __global__ void ENTRY(transpose_2d)(Value* out, const Value* input, U32 rows, U32 columns, U32 total)
{
    U32 i = index1d();
    if (i >= total)
        return;

    U32 plane = rows * columns;
    U32 offset = i % plane;
    out[widen(i)] = input[widen((i / plane) * plane + (offset % rows) * columns + offset / rows)];
}

extern "C" __global__ void ENTRY(permute_0213)(Value* out, const Value* input, U32 sequence, U32 heads, U32 depth, U32 total)
{
    U32 i = index1d();
    if (i >= total)
        return;

    U32 vector = i / depth;
    U32 batchHead = vector / sequence;
    U32 token = (batchHead / heads) * sequence + vector % sequence;
    out[widen(i)] = input[widen((token * heads + batchHead % heads) * depth + i % depth)];
}
