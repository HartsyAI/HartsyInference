#include "scalar.cuh"

extern "C" __global__ void ENTRY(broadcast_add)(Scalar::Value* hidden, const Scalar::Value* bias,
                                                U32 channels, U32 spatial, U32 count)
{
    U32 i = index1d();
    if (i >= count)
        return;
    U32 stride = channels * spatial;
    U32 channel = (i / stride) * channels + (i % stride) / spatial;
    hidden[widen(i)] = Scalar::store(Scalar::load(hidden[widen(i)]) + Scalar::load(bias[widen(channel)]));
}
