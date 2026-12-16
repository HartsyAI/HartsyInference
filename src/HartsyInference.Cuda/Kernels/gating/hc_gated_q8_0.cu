// The gated residual read (IBackend.HcGatedRead) of a few decode rows with Q8_0 down, inject and up projections, as a GGUF stores
// them: hc_gated_down_f32 and hc_gated_up_f32 of hc_gated.cu with each weight decoded in the kernel (scale * q, the value the host
// decode of the block gives) instead of read as F32. Every other operation, and its order, is theirs, so the result is the bits the
// F32 kernels give on the decoded weights (HcGatedQ8ReadGpuTests), from a quarter of the weight bytes.
//
//   hc_gated_dequant_q8_0_f32  the decoded weight as F32, for a read with more rows than these kernels hold (the composed ops).
//
// Q8_0 block: an F16 scale, then 32 int8 values (34 bytes). A row of the projections is whole blocks.
// Build: ./build.sh (nvrtc through ../build_common.sh).

#include <cuda_fp16.h>

#define HC_GATED_MAX_ROWS 8
#define HC_GATED_WARPS 8
#define Q8_0_BLOCK 32
#define Q8_0_BYTES 34

__device__ __forceinline__ float warp_sum(float v)
{
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float sigmoid_f(float x)
{
    return x >= 0.0f ? 1.0f / (1.0f + expf(-x)) : expf(x) / (1.0f + expf(x));
}

// The four weights at element e (a multiple of 4) of a Q8_0 row: one block holds all four.
__device__ __forceinline__ float4 q8_0_load4(const unsigned char* __restrict__ row, int e)
{
    const unsigned char* block = row + (size_t)(e / Q8_0_BLOCK) * Q8_0_BYTES;
    const float scale = __half2float(*reinterpret_cast<const __half*>(block));
    const signed char* q = reinterpret_cast<const signed char*>(block + 2) + (e % Q8_0_BLOCK);
    return make_float4(scale * (float)q[0], scale * (float)q[1], scale * (float)q[2], scale * (float)q[3]);
}

// hc_gated_down_f32 with Q8_0 down [r, n * d] and inject [n, n * d] rows.
extern "C" __global__ void __launch_bounds__(256) hc_gated_down_q8_0(
    const float* __restrict__ x, const float* __restrict__ w, const unsigned char* __restrict__ down,
    const unsigned char* __restrict__ injectW, float* __restrict__ partial, float* __restrict__ ss,
    int T, int n, int d, int r, int rows)
{
    const int D = n * d;
    const size_t rowBytes = (size_t)(D / Q8_0_BLOCK) * Q8_0_BYTES;
    const int pairs = rows * n;
    const int gemvBlocks = (pairs + HC_GATED_WARPS - 1) / HC_GATED_WARPS;
    const int lane = threadIdx.x & 31;
    if ((int)blockIdx.x >= gemvBlocks)
    {
        const int s = blockIdx.x - gemvBlocks;   // (t, g)
        const int t = s / n, g = s - t * n;
        const float* src = x + (size_t)t * D + (size_t)g * d;
        float acc = 0.0f;
        for (int c = threadIdx.x; c < d; c += blockDim.x) acc += src[c] * src[c];
        __shared__ float red[HC_GATED_WARPS];
        acc = warp_sum(acc);
        if (lane == 0) red[threadIdx.x >> 5] = acc;
        __syncthreads();
        if (threadIdx.x < 32)
        {
            float v = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.0f;
            v = warp_sum(v);
            if (threadIdx.x == 0) ss[s] = v;
        }
        return;
    }
    const int pair = blockIdx.x * HC_GATED_WARPS + (threadIdx.x >> 5);
    if (pair >= pairs) return;
    const int j = pair / n, g = pair - j * n;
    const unsigned char* wr = j < r ? down + (size_t)j * rowBytes : injectW + (size_t)(j - r) * rowBytes;
    const float* nr = w + (size_t)g * d;
    float acc[HC_GATED_MAX_ROWS];
#pragma unroll
    for (int t = 0; t < HC_GATED_MAX_ROWS; t++) acc[t] = 0.0f;
#pragma unroll 4
    for (int c = lane * 4; c < d; c += 128)
    {
        const float4 wv = q8_0_load4(wr, g * d + c);
        const float4 nv = *reinterpret_cast<const float4*>(nr + c);
        const float h0 = nv.x * wv.x, h1 = nv.y * wv.y, h2 = nv.z * wv.z, h3 = nv.w * wv.w;
#pragma unroll
        for (int t = 0; t < HC_GATED_MAX_ROWS; t++)
        {
            if (t >= T) break;
            const float4 xv = *reinterpret_cast<const float4*>(x + (size_t)t * D + (size_t)g * d + c);
            acc[t] += xv.x * h0 + xv.y * h1 + xv.z * h2 + xv.w * h3;
        }
    }
#pragma unroll
    for (int t = 0; t < HC_GATED_MAX_ROWS; t++)
    {
        if (t >= T) break;
        const float v = warp_sum(acc[t]);
        if (lane == 0) partial[((size_t)t * rows + j) * n + g] = v;
    }
}

// hc_gated_up_f32 with a Q8_0 up [n * d, r]. Dynamic shared memory: (T * r + T * n) floats.
extern "C" __global__ void __launch_bounds__(256) hc_gated_up_q8_0(
    const float* __restrict__ x, const float* __restrict__ w, const unsigned char* __restrict__ up,
    const float* __restrict__ partial, const float* __restrict__ ss, float* __restrict__ mixed, float* __restrict__ inject,
    int T, int n, int d, int r, int rows, float eps)
{
    extern __shared__ float smem[];
    float* low = smem;              // [T, r]
    float* inv = smem + T * r;      // [T, n]
    const int D = n * d;
    const size_t rowBytes = (size_t)(r / Q8_0_BLOCK) * Q8_0_BYTES;
    const float invN = 1.0f / (float)n;
    for (int i = threadIdx.x; i < T * n; i += blockDim.x) inv[i] = 1.0f / sqrtf(ss[i] / (float)d + eps);
    __syncthreads();
    for (int i = threadIdx.x; i < T * r; i += blockDim.x)
    {
        const int t = i / r, j = i - t * r;
        const float* p = partial + ((size_t)t * rows + j) * n;
        float z = 0.0f;
        for (int g = 0; g < n; g++) z += inv[t * n + g] * p[g];
        z *= invN;
        low[i] = z / (1.0f + expf(-z));
    }
    if (blockIdx.x == 0 && inject != nullptr)
    {
        for (int i = threadIdx.x; i < T * n; i += blockDim.x)
        {
            const int t = i / n, k = i - t * n;
            const float* p = partial + ((size_t)t * rows + r + k) * n;
            float z = 0.0f;
            for (int g = 0; g < n; g++) z += inv[t * n + g] * p[g];
            inject[i] = 2.0f * sigmoid_f(z * invN);
        }
    }
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int warps = gridDim.x * (blockDim.x >> 5);
    for (int c = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5); c < d; c += warps)
    {
        float sum[HC_GATED_MAX_ROWS];
#pragma unroll
        for (int t = 0; t < HC_GATED_MAX_ROWS; t++) sum[t] = 0.0f;
#pragma unroll 4
        for (int g = 0; g < n; g++)
        {
            const int row = g * d + c;
            const unsigned char* ur = up + (size_t)row * rowBytes;
            float dot[HC_GATED_MAX_ROWS];
#pragma unroll
            for (int t = 0; t < HC_GATED_MAX_ROWS; t++) dot[t] = 0.0f;
            for (int k = lane * 4; k < r; k += 128)
            {
                const float4 uv = q8_0_load4(ur, k);
#pragma unroll
                for (int t = 0; t < HC_GATED_MAX_ROWS; t++)
                {
                    if (t >= T) break;
                    const float* l = low + t * r + k;
                    dot[t] += uv.x * l[0] + uv.y * l[1] + uv.z * l[2] + uv.w * l[3];
                }
            }
            const float wn = w[row];
#pragma unroll
            for (int t = 0; t < HC_GATED_MAX_ROWS; t++)
            {
                if (t >= T) break;
                const float gate = sigmoid_f(warp_sum(dot[t]));
                const float xn = x[(size_t)t * D + row] * inv[t * n + g] * wn;
                sum[t] += gate * xn;
            }
        }
        if (lane == 0)
        {
#pragma unroll
            for (int t = 0; t < HC_GATED_MAX_ROWS; t++)
            {
                if (t >= T) break;
                mixed[(size_t)t * d + c] = sum[t] * invN;
            }
        }
    }
}

// hc_gated_up_q8_0 with each (column, group) row of up given its own warp: a block holds HC_GATED_UP_COLS columns, its warps take the
// columns' n group rows, and one thread per column and row adds the n gated terms in group order. The values and the order of every sum
// are hc_gated_up_q8_0's, so the bits are too; n times the warps keep more of the up weights in flight on a one-token step.
// Dynamic shared memory: (T * r + T * n + 2 * T * HC_GATED_UP_COLS * n) floats.
#define HC_GATED_UP_COLS 2
extern "C" __global__ void __launch_bounds__(256) hc_gated_up_rows_q8_0(
    const float* __restrict__ x, const float* __restrict__ w, const unsigned char* __restrict__ up,
    const float* __restrict__ partial, const float* __restrict__ ss, float* __restrict__ mixed, float* __restrict__ inject,
    int T, int n, int d, int r, int rows, float eps)
{
    extern __shared__ float smem[];
    float* low = smem;                                  // [T, r]
    float* inv = smem + T * r;                          // [T, n]
    float* gates = inv + T * n;                         // [cols * n, T]
    float* xns = gates + T * HC_GATED_UP_COLS * n;      // [cols * n, T]
    const int D = n * d;
    const size_t rowBytes = (size_t)(r / Q8_0_BLOCK) * Q8_0_BYTES;
    const float invN = 1.0f / (float)n;
    for (int i = threadIdx.x; i < T * n; i += blockDim.x) inv[i] = 1.0f / sqrtf(ss[i] / (float)d + eps);
    __syncthreads();
    for (int i = threadIdx.x; i < T * r; i += blockDim.x)
    {
        const int t = i / r, j = i - t * r;
        const float* p = partial + ((size_t)t * rows + j) * n;
        float z = 0.0f;
        for (int g = 0; g < n; g++) z += inv[t * n + g] * p[g];
        z *= invN;
        low[i] = z / (1.0f + expf(-z));
    }
    if (blockIdx.x == 0 && inject != nullptr)
    {
        for (int i = threadIdx.x; i < T * n; i += blockDim.x)
        {
            const int t = i / n, k = i - t * n;
            const float* p = partial + ((size_t)t * rows + r + k) * n;
            float z = 0.0f;
            for (int g = 0; g < n; g++) z += inv[t * n + g] * p[g];
            inject[i] = 2.0f * sigmoid_f(z * invN);
        }
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, warps = blockDim.x >> 5, c0 = blockIdx.x * HC_GATED_UP_COLS;
    for (int task = threadIdx.x >> 5; task < HC_GATED_UP_COLS * n; task += warps)
    {
        const int cc = task / n, g = task - cc * n, c = c0 + cc;
        if (c >= d) continue;
        const int row = g * d + c;
        const unsigned char* ur = up + (size_t)row * rowBytes;
        float dot[HC_GATED_MAX_ROWS];
#pragma unroll
        for (int t = 0; t < HC_GATED_MAX_ROWS; t++) dot[t] = 0.0f;
        for (int k = lane * 4; k < r; k += 128)
        {
            const float4 uv = q8_0_load4(ur, k);
#pragma unroll
            for (int t = 0; t < HC_GATED_MAX_ROWS; t++)
            {
                if (t >= T) break;
                const float* l = low + t * r + k;
                dot[t] += uv.x * l[0] + uv.y * l[1] + uv.z * l[2] + uv.w * l[3];
            }
        }
        const float wn = w[row];
#pragma unroll
        for (int t = 0; t < HC_GATED_MAX_ROWS; t++)
        {
            if (t >= T) break;
            const float gate = sigmoid_f(warp_sum(dot[t]));
            if (lane == 0)
            {
                gates[task * T + t] = gate;
                xns[task * T + t] = x[(size_t)t * D + row] * inv[t * n + g] * wn;
            }
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < HC_GATED_UP_COLS * T; i += blockDim.x)
    {
        const int cc = i / T, t = i - cc * T, c = c0 + cc;
        if (c >= d) continue;
        float sum = 0.0f;
        for (int g = 0; g < n; g++) sum += gates[(cc * n + g) * T + t] * xns[(cc * n + g) * T + t];
        mixed[(size_t)t * d + c] = sum * invN;
    }
}

// out[i] = scale * q for the count elements (whole blocks) of a Q8_0 tensor.
extern "C" __global__ void hc_gated_dequant_q8_0_f32(float* __restrict__ out, const unsigned char* __restrict__ src, long long count)
{
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < count; i += (long long)gridDim.x * blockDim.x)
    {
        const unsigned char* block = src + (size_t)(i / Q8_0_BLOCK) * Q8_0_BYTES;
        out[i] = __half2float(*reinterpret_cast<const __half*>(block)) * (float)reinterpret_cast<const signed char*>(block + 2)[i % Q8_0_BLOCK];
    }
}
