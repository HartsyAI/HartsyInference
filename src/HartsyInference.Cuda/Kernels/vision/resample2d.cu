// The bilinear 2D resamplers (IBackend.InterpolateBilinear2D, IBackend.GridSample2D). One thread per output element; the geometry is a
// by-value struct (mirrored field for field by CudaKernels.Resample2d.cs), so a launch captures into a graph. F32.
//
//   interpolate_bilinear2d_f32  out[p, oy, ox] = in[p] at the half-pixel or align-corners source position, edges clamped
//   grid_sample2d_f32           out[p, i] = in[p] at grid[n, i] = (x, y), zeros or border outside, times weights[n, i] when given
//
// Every multiply and add is a separately rounded intrinsic in the host reference's order (IBackend.Resample.cs, GridSampleReference), because a
// contracted multiply-add would differ from it in the last bit.
// Build: ./build.sh (nvrtc through ../build_common.sh).

struct Interpolate2dArgs
{
    unsigned long long total;
    int inH;
    int inW;
    int outH;
    int outW;
    int alignCorners;
    int reserved;
};

struct GridSample2dArgs
{
    unsigned long long total;
    unsigned long long samples;
    int channels;
    int inH;
    int inW;
    int coordinates;   // 0 pixels, 1 align corners, 2 half pixel
    int border;
    int reserved;
};

#define MUL __fmul_rn
#define ADD __fadd_rn
#define SUB(a, b) __fadd_rn((a), -(b))

__device__ __forceinline__ float interpolate_source(int o, int in, int out, int alignCorners)
{
    if (alignCorners) return out == 1 ? 0.0f : __fdiv_rn(MUL((float)o, (float)(in - 1)), (float)(out - 1));
    return SUB(__fdiv_rn(MUL(ADD((float)o, 0.5f), (float)in), (float)out), 0.5f);
}

__device__ __forceinline__ int clamp_index(int i, int size)
{
    return i < 0 ? 0 : (i >= size ? size - 1 : i);
}

extern "C" __global__ void interpolate_bilinear2d_f32(
    float* __restrict__ output,
    const float* __restrict__ input,
    Interpolate2dArgs g)
{
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= g.total) return;
    unsigned long long outPlane = (unsigned long long)g.outH * g.outW;
    unsigned long long plane = i / outPlane;
    unsigned int rest = (unsigned int)(i - plane * outPlane);
    int oy = (int)(rest / (unsigned int)g.outW), ox = (int)(rest % (unsigned int)g.outW);
    float sy = interpolate_source(oy, g.inH, g.outH, g.alignCorners);
    float sx = interpolate_source(ox, g.inW, g.outW, g.alignCorners);
    int y0 = (int)floorf(sy), x0 = (int)floorf(sx);
    float fy = SUB(sy, (float)y0), fx = SUB(sx, (float)x0);
    int y0c = clamp_index(y0, g.inH), y1c = clamp_index(y0 + 1, g.inH);
    int x0c = clamp_index(x0, g.inW), x1c = clamp_index(x0 + 1, g.inW);
    const float* src = input + plane * g.inH * g.inW;
    const float* top = src + (unsigned long long)y0c * g.inW;
    const float* bottom = src + (unsigned long long)y1c * g.inW;
    float gx = SUB(1.0f, fx), gy = SUB(1.0f, fy);
    float v0 = ADD(MUL(top[x0c], gx), MUL(top[x1c], fx));
    float v1 = ADD(MUL(bottom[x0c], gx), MUL(bottom[x1c], fx));
    output[i] = ADD(MUL(v0, gy), MUL(v1, fy));
}

__device__ __forceinline__ float grid_position(float coordinate, int size, int coordinates, int border)
{
    float position = coordinate;
    if (coordinates == 1) position = MUL(MUL(ADD(coordinate, 1.0f), 0.5f), (float)(size - 1));
    else if (coordinates == 2) position = MUL(SUB(MUL(ADD(coordinate, 1.0f), (float)size), 1.0f), 0.5f);
    if (!border) return position;
    float last = (float)(size - 1);
    return position < 0.0f ? 0.0f : (position > last ? last : position);   // NaN stays NaN and samples zero
}

extern "C" __global__ void grid_sample2d_f32(
    float* __restrict__ output,
    const float* __restrict__ input,
    const float* __restrict__ grid,
    const float* __restrict__ weights,
    GridSample2dArgs g)
{
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= g.total) return;
    unsigned long long plane = i / g.samples;
    unsigned long long position = (plane / (unsigned int)g.channels) * g.samples + (i - plane * g.samples);
    float y = grid_position(grid[2 * position + 1], g.inH, g.coordinates, g.border);
    float x = grid_position(grid[2 * position], g.inW, g.coordinates, g.border);
    float v = 0.0f;
    if (y > -1.0f && y < (float)g.inH && x > -1.0f && x < (float)g.inW)
    {
        int y0 = (int)floorf(y), x0 = (int)floorf(x), y1 = y0 + 1, x1 = x0 + 1;
        float ly = SUB(y, (float)y0), lx = SUB(x, (float)x0), hy = SUB(1.0f, ly), hx = SUB(1.0f, lx);
        const float* src = input + plane * g.inH * g.inW;
        if (y0 >= 0 && x0 >= 0) v = ADD(v, MUL(MUL(hy, hx), src[(unsigned long long)y0 * g.inW + x0]));
        if (y0 >= 0 && x1 < g.inW) v = ADD(v, MUL(MUL(hy, lx), src[(unsigned long long)y0 * g.inW + x1]));
        if (y1 < g.inH && x0 >= 0) v = ADD(v, MUL(MUL(ly, hx), src[(unsigned long long)y1 * g.inW + x0]));
        if (y1 < g.inH && x1 < g.inW) v = ADD(v, MUL(MUL(ly, lx), src[(unsigned long long)y1 * g.inW + x1]));
    }
    output[i] = weights == 0 ? v : MUL(v, weights[position]);
}
