// The elementwise passes of the gated residual read (IBackend.HcGatedRead, Qwen4's GatedResidual) for many rows (a prefill pass),
// around its two low-rank products, which run as GEMMs; hc_gated.cu covers a few decode rows. Formulas: HcGatedCompose and
// GatedResidualHost.
//
//   hc_rows_norm_f32  xn[t, g, c] = x[t, g, c] / sqrt(mean_c x[t, g, c]^2 + eps) * s[g d + c]: one block per (t, g)
//   hc_rows_mix_f32   mixed[t, c] = sum_g sigmoid(gate[t, g d + c]) xn[t, g, c] / n: one thread per (t, c)
//
// Build: ./build.sh (nvrtc through ../build_common.sh).

__device__ __forceinline__ float hcr_warp_sum(float v)
{
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float hcr_sigmoid(float x)
{
    return x >= 0.0f ? 1.0f / (1.0f + expf(-x)) : expf(x) / (1.0f + expf(x));
}

// x, xn [T, n, d]; s [n * d]. grid = T * n, blockDim.x = 256.
extern "C" __global__ void __launch_bounds__(256) hc_rows_norm_f32(float* __restrict__ xn, const float* __restrict__ x,
    const float* __restrict__ s, int n, int d, float eps)
{
    const int tg = blockIdx.x, g = tg % n;
    const float* src = x + (size_t)tg * d;
    float acc = 0.0f;
    for (int c = threadIdx.x; c < d; c += blockDim.x) acc += src[c] * src[c];
    __shared__ float red[8];
    __shared__ float invShared;
    acc = hcr_warp_sum(acc);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = acc;
    __syncthreads();
    if (threadIdx.x < 32)
    {
        float v = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.0f;
        v = hcr_warp_sum(v);
        if (threadIdx.x == 0) invShared = 1.0f / sqrtf(v / (float)d + eps);
    }
    __syncthreads();
    const float inv = invShared;
    const float* sg = s + (size_t)g * d;
    float* dst = xn + (size_t)tg * d;
    for (int c = threadIdx.x; c < d; c += blockDim.x) dst[c] = src[c] * inv * sg[c];
}

// gate, xn [T, n, d]; mixed [T, d]. One thread per (t, c).
extern "C" __global__ void hc_rows_mix_f32(float* __restrict__ mixed, const float* __restrict__ gate, const float* __restrict__ xn,
    int T, int n, int d)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)T * d) return;
    const long long t = i / d;
    const int c = (int)(i - t * d);
    const float* gr = gate + (size_t)t * n * d + c;
    const float* xr = xn + (size_t)t * n * d + c;
    float sum = 0.0f;
    for (int g = 0; g < n; g++) sum += hcr_sigmoid(gr[(size_t)g * d]) * xr[(size_t)g * d];
    mixed[i] = sum / (float)n;
}
