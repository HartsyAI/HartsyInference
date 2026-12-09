// The gated residual of a stream of n groups of d values (IBackend.HcGatedRead / HcGatedWrite, Qwen4's GatedResidual),
// for a few decode rows (T <= HC_GATED_MAX_ROWS). Formulas: HcGatedCompose and GatedResidualHost.
//
//   hc_gated_down_f32   blocks [0, ceil(P / 8)): one warp per (projection row j, group g) of P = rows * n pairs, the group's
//                       partial dot  sum_c x[t, g, c] (1 + w[g, c]) W[j, g, c]  for every row t, where W is the down projection
//                       (j < r) or the inject projection (j >= r). Blocks after those: one per (t, g), the group's sum of squares.
//   hc_gated_up_f32     every block forms inv[t, g] = 1 / sqrt(ss / d + eps) and low[t, j] = silu(sum_g inv P / n) in shared
//                       memory (block 0 also writes inject[t, g] = 2 sigmoid(sum_g' inv P / n)); then one warp per column c:
//                       mixed[t, c] = sum_g sigmoid(up[g d + c] . low[t]) xn[t, g, c] / n.
//   hc_gated_write_f32  out[t, g, c] = res[t, g, c] + inject[t, g] sub[t, c].
//
// The group norm is applied after the down dot (inv is constant over a group), so the first launch needs no norm pass.
// Build: ./build.sh (nvrtc through ../build_common.sh).

#define HC_GATED_MAX_ROWS 8
#define HC_GATED_WARPS 8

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

// x [T, n * d], w (norm) [n * d], down [r, n * d], injectW [n, n * d] or null, partial [T, rows, n], ss [T, n].
// rows = r (+ n with the inject projection). d is a multiple of 4.
extern "C" __global__ void __launch_bounds__(256) hc_gated_down_f32(
    const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ down,
    const float* __restrict__ injectW, float* __restrict__ partial, float* __restrict__ ss,
    int T, int n, int d, int r, int rows)
{
    const int D = n * d;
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
    const float* wr = (j < r ? down + (size_t)j * D : injectW + (size_t)(j - r) * D) + (size_t)g * d;
    const float* nr = w + (size_t)g * d;
    float acc[HC_GATED_MAX_ROWS];
#pragma unroll
    for (int t = 0; t < HC_GATED_MAX_ROWS; t++) acc[t] = 0.0f;
    for (int c = lane * 4; c < d; c += 128)
    {
        const float4 wv = *reinterpret_cast<const float4*>(wr + c);
        const float4 nv = *reinterpret_cast<const float4*>(nr + c);
        const float h0 = (1.0f + nv.x) * wv.x, h1 = (1.0f + nv.y) * wv.y, h2 = (1.0f + nv.z) * wv.z, h3 = (1.0f + nv.w) * wv.w;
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

// up [n * d, r]; mixed [T, d]; inject [T, n] or null (then rows == r). Dynamic shared memory: (T * r + T * n) floats.
// r is a multiple of 4.
extern "C" __global__ void __launch_bounds__(256) hc_gated_up_f32(
    const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ up,
    const float* __restrict__ partial, const float* __restrict__ ss, float* __restrict__ mixed, float* __restrict__ inject,
    int T, int n, int d, int r, int rows, float eps)
{
    extern __shared__ float smem[];
    float* low = smem;              // [T, r]
    float* inv = smem + T * r;      // [T, n]
    const int D = n * d;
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
            const float* ur = up + (size_t)row * r;
            float dot[HC_GATED_MAX_ROWS];
#pragma unroll
            for (int t = 0; t < HC_GATED_MAX_ROWS; t++) dot[t] = 0.0f;
            for (int k = lane * 4; k < r; k += 128)
            {
                const float4 uv = *reinterpret_cast<const float4*>(ur + k);
#pragma unroll
                for (int t = 0; t < HC_GATED_MAX_ROWS; t++)
                {
                    if (t >= T) break;
                    const float* l = low + t * r + k;
                    dot[t] += uv.x * l[0] + uv.y * l[1] + uv.z * l[2] + uv.w * l[3];
                }
            }
            const float wn = 1.0f + w[row];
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

// res, out [T, n, d]; sub [T, d]; inject [T, n]. One thread per output element.
extern "C" __global__ void hc_gated_write_f32(
    float* __restrict__ out, const float* __restrict__ res, const float* __restrict__ sub, const float* __restrict__ inject,
    int T, int n, int d)
{
    const long long total = (long long)T * n * d;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (long long)gridDim.x * blockDim.x)
    {
        const long long tg = i / d;
        const int c = (int)(i - tg * d);
        const long long t = tg / n;
        out[i] = res[i] + inject[tg] * sub[t * d + c];
    }
}
