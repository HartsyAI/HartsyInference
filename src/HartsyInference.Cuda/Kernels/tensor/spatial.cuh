#include "scalar.cuh"

typedef Scalar::Value Value;

extern "C" __global__ void ENTRY(upsample_nearest2d)(Value* out, const Value* input, U32 batch, U32 channels,
                                                     U32 inH, U32 inW, U32 outH, U32 outW, U32 scaleH, U32 scaleW)
{
    U32 i = index1d();
    if (i >= batch * channels * outH * outW)
        return;

    U32 row = i / outW;
    U32 y = (row % outH) / scaleH;
    U32 x = (i % outW) / scaleW;
    out[widen(i)] = input[widen(((row / outH) * inH + y) * inW + x)];
}

extern "C" __global__ void ENTRY(im2col)(Value* col, const Value* input, U32 channels, U32 inH, U32 inW,
                                        U32 kH, U32 kW, U32 padH, U32 padW, U32 strideH, U32 strideW,
                                        U32 outH, U32 outW, U32 channelOffset)
{
    U64 i = U64(blockIdx.x) * blockDim.x + threadIdx.x;
    U32 positions = outH * outW;
    U32 area = kH * kW;
    if (i >= U64(channels * area) * positions)
        return;

    U32 position = U32(i % positions);
    U32 row = U32(i / positions);
    U32 tap = row % area;
    int y = int((position / outW) * strideH + tap / kW - padH);
    int x = int((position % outW) * strideW + tap % kW - padW);
    if (y < 0 || y >= int(inH) || x < 0 || x >= int(inW))
    {
        col[i] = Value(0);
        return;
    }

    U32 plane = channelOffset + row / area;
    col[i] = input[widen((plane * inH + U32(y)) * inW + U32(x))];
}

extern "C" __global__ void ENTRY(col2bias_add)(Value* out, const Value* bias, U32 channels, U32 spatial, U32 total)
{
    U32 i = index1d();
    if (i < total)
        out[widen(i)] = Scalar::store(Scalar::load(out[widen(i)]) + Scalar::load(bias[widen((i / spatial) % channels)]));
}
