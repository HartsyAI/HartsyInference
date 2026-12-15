// The Qwen4 n-gram (PLE) layer's gate and dilated conv for one decode token (IBackend.NgramGateConvStep), F32, one launch.
//
//   ngram_gate_conv_step_f32   one block per stream group g (hc groups of d channels): the RMS norms of the stream (query) and of the
//                            key projection with their (1 + w) gains, the group's gate sigmoid(sign(s) * sqrt(max(|s|, 1e-6))) with
//                            s = key . query / sqrt(d), the gated values gv = gate * value, their RMS norm (written into the history
//                            ring at the step's position, read from the device position buffer), then the dilated causal conv over the
//                            ring, SiLU, plus gv, added to the stream in place.
//
// The arithmetic is Qwen4PleLayer's host code (double sums of squares, float products, the conv taps summed oldest first with
// separate multiply and add), with the reductions in a block order instead of the host's sequential one, so the values agree to
// float rounding, not to the bit. The exact mode keeps the host layer.
//
// Build: src/HartsyInference.Cuda/Kernels/lm/build.sh (nvrtc).

#define PLE_THREADS 256

__device__ __forceinline__ double ple_block_sum(double v, double* scratch)
{
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    __syncthreads();
    if (lane == 0) scratch[warp] = v;
    __syncthreads();
    double total = 0.0;
    for (int w = 0; w < (int)(blockDim.x >> 5); w++) total += scratch[w];
    return total;
}

// 1 / sqrt(ss / d + eps) as the host's RmsGroup computes it: in double, then rounded to float.
__device__ __forceinline__ float ple_inv_rms(double ss, int d, float eps)
{
    return (float)(1.0 / sqrt(ss / (double)d + (double)eps));
}

extern "C" __global__ void __launch_bounds__(PLE_THREADS) ngram_gate_conv_step_f32(
    float* __restrict__ stream,          // [n * d], in place: stream += gv + silu(conv)
    const float* __restrict__ key,       // [n * d], the key projection
    const float* __restrict__ value,     // [d], the value projection
    const float* __restrict__ normKey,   // [n * d], w of the (1 + w) gain
    const float* __restrict__ normQuery, // [n * d]
    const float* __restrict__ normConv,  // [n * d]
    const float* __restrict__ taps,      // [kernel, n * d]: the depthwise conv weight, tap-major
    float* __restrict__ ring,            // [ringRows, n * d]: the normalized gated values of recent positions, by position % ringRows
    const int* __restrict__ devicePos,   // {kvLen, qOffset}: the step's position is qOffset
    int d, int kernel, int dilation, int ringRows, float eps)
{
    __shared__ double scratch[PLE_THREADS / 32];
    __shared__ float gateShared;
    const int g = blockIdx.x, D = gridDim.x * d;
    const int pos = devicePos[1];
    const float* x = stream + (size_t)g * d;
    const float* k = key + (size_t)g * d;

    double ssq = 0.0, ssk = 0.0;
    for (int c = threadIdx.x; c < d; c += blockDim.x)
    {
        ssq += (double)x[c] * x[c];
        ssk += (double)k[c] * k[c];
    }
    const float invQ = ple_inv_rms(ple_block_sum(ssq, scratch), d, eps);
    const float invK = ple_inv_rms(ple_block_sum(ssk, scratch), d, eps);

    float dot = 0.0f;
    for (int c = threadIdx.x; c < d; c += blockDim.x)
    {
        const int i = g * d + c;
        const float q = __fmul_rn(__fmul_rn(x[c], invQ), 1.0f + normQuery[i]);
        const float kn = __fmul_rn(__fmul_rn(k[c], invK), 1.0f + normKey[i]);
        dot = __fadd_rn(dot, __fmul_rn(kn, q));
    }
    const float total = (float)ple_block_sum((double)dot, scratch);
    if (threadIdx.x == 0)
    {
        float gate = total / sqrtf((float)d);
        const float mag = sqrtf(fmaxf(fabsf(gate), 1e-6f));
        gate = gate > 0.0f ? mag : gate < 0.0f ? -mag : 0.0f;
        gateShared = 1.0f / (1.0f + expf(-gate));
    }
    __syncthreads();
    const float sig = gateShared;

    double ssg = 0.0;
    for (int c = threadIdx.x; c < d; c += blockDim.x)
    {
        const float gv = __fmul_rn(sig, value[c]);
        ssg += (double)gv * gv;
    }
    const float invG = ple_inv_rms(ple_block_sum(ssg, scratch), d, eps);

    float* slot = ring + (size_t)(pos % ringRows) * D;
    for (int c = threadIdx.x; c < d; c += blockDim.x)
    {
        const int i = g * d + c;
        const float gv = __fmul_rn(sig, value[c]);
        slot[i] = __fmul_rn(__fmul_rn(gv, invG), 1.0f + normConv[i]);
    }
    // Each thread reads back only the channels it wrote, so the conv needs no barrier after the write.
    for (int c = threadIdx.x; c < d; c += blockDim.x)
    {
        const int i = g * d + c;
        float s = 0.0f;
        for (int j = 0; j < kernel; j++)
        {
            const int src = pos - (kernel - 1 - j) * dilation;
            if (src < 0) continue;
            s = __fadd_rn(s, __fmul_rn(taps[(size_t)j * D + i], ring[(size_t)(src % ringRows) * D + i]));
        }
        const float gv = __fmul_rn(sig, value[c]);
        stream[i] = __fadd_rn(stream[i], __fadd_rn(gv, s / (1.0f + expf(-s))));
    }
}
