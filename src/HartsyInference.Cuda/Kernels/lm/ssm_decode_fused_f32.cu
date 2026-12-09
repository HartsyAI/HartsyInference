// The Gated DeltaNet decode step of one token (IBackend.SsmGatedDeltaDecode), F32, in two launches.
//
//   ssm_gdn_decode_f32          one block per value head h: the causal conv + SiLU of the channels it reads (its key head's q and k,
//                               its own v), the per-head L2 norms, the decay and beta gates, the delta-rule update of the head's
//                               [sv, sk] state (one warp per state row, the row's columns across the lanes), and the gated RMS norm
//                               of the head's output. The projection row is read in place: [qk | v | z | beta | alpha].
//   ssm_gdn_history_f32         advances the conv carry by the token (after every block has read the old carry).
//
// The formulas are GatedDeltaNetReference.ConvSplit and DeltaScan for one token. Sums are warp-tree ordered, so values agree
// with the host loops to rounding.
//
// Build: src/HartsyInference.Cuda/Kernels/lm/build.sh (nvrtc).

#define GDN_THREADS 256
#define GDN_MAX_SK 256   // key head dim held in shared memory
#define GDN_MAX_SV 256   // value head dim held in shared memory
#define GDN_MAX_COLS_PER_LANE (GDN_MAX_SK / 32)

__device__ __forceinline__ float gdn_warp_sum(float v)
{
    for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_xor_sync(0xffffffffu, v, offset);
    return v;
}

// Sum of v over the block; every thread gets the result. scratch holds one float per warp.
__device__ __forceinline__ float gdn_block_sum(float v, float* scratch)
{
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
    v = gdn_warp_sum(v);
    __syncthreads();
    if (lane == 0) scratch[warp] = v;
    __syncthreads();
    float total = 0.0f;
    for (int w = 0; w < warps; w++) total += scratch[w];
    return total;
}

__device__ __forceinline__ float gdn_conv(const float* __restrict__ proj, const float* __restrict__ history,
    const float* __restrict__ convW, int c, int convDim, int kernel)
{
    float acc = 0.0f;
    for (int j = 0; j < kernel - 1; j++) acc += convW[(size_t)c * kernel + j] * history[(size_t)j * convDim + c];
    acc += convW[(size_t)c * kernel + kernel - 1] * proj[c];
    return acc / (1.0f + expf(-acc));
}

extern "C" {

__global__ void __launch_bounds__(GDN_THREADS) ssm_gdn_decode_f32(
    float* __restrict__ output,          // [hv * sv]
    float* __restrict__ state,           // [hv, sv, sk]
    const float* __restrict__ proj,      // [2 keyDim + 2 valueDim + 2 hv]: qk | v | z | beta | alpha
    const float* __restrict__ history,   // [kernel-1, convDim], read only here
    const float* __restrict__ convW,     // [convDim, kernel]
    const float* __restrict__ dtBias,    // [hv]
    const float* __restrict__ ssmA,      // [hv], -exp(A_log)
    const float* __restrict__ normW,     // [sv]
    int kHeads, int sk, int hv, int sv, int kernel, float l2Eps, float qScale, float normEps, int sigmoidGate)
{
    __shared__ float q[GDN_MAX_SK], k[GDN_MAX_SK], v[GDN_MAX_SV], o[GDN_MAX_SV], scratch[GDN_THREADS / 32];
    const int h = blockIdx.x, repeat = hv / kHeads, kh = h / repeat;
    const int keyDim = kHeads * sk, valueDim = hv * sv, convDim = 2 * keyDim + valueDim;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, warps = blockDim.x >> 5;

    for (int c = tid; c < sk; c += blockDim.x)
    {
        q[c] = gdn_conv(proj, history, convW, kh * sk + c, convDim, kernel);
        k[c] = gdn_conv(proj, history, convW, keyDim + kh * sk + c, convDim, kernel);
    }
    for (int c = tid; c < sv; c += blockDim.x) v[c] = gdn_conv(proj, history, convW, 2 * keyDim + h * sv + c, convDim, kernel);
    __syncthreads();
    float qq = 0.0f, kk = 0.0f;
    for (int c = tid; c < sk; c += blockDim.x)
    {
        qq += q[c] * q[c];
        kk += k[c] * k[c];
    }
    const float qInv = 1.0f / sqrtf(gdn_block_sum(qq, scratch) + l2Eps);
    const float kInv = 1.0f / sqrtf(gdn_block_sum(kk, scratch) + l2Eps);
    __syncthreads();
    for (int c = tid; c < sk; c += blockDim.x)
    {
        q[c] = q[c] * qInv * qScale;
        k[c] = k[c] * kInv;
    }

    const float av = proj[2 * keyDim + 2 * valueDim + hv + h] + dtBias[h];
    const float softplus = av > 20.0f ? av : logf(1.0f + expf(av));
    const float gExp = expf(softplus * ssmA[h]);
    const float b = 1.0f / (1.0f + expf(-proj[2 * keyDim + 2 * valueDim + h]));
    __syncthreads();

    // One warp per state row; lane l holds columns l, l + 32, ...
    float* hs = state + (size_t)h * sv * sk;
    for (int row = warp; row < sv; row += warps)
    {
        float* rb = hs + (size_t)row * sk;
        float s[GDN_MAX_COLS_PER_LANE];
        float dotK = 0.0f;
#pragma unroll
        for (int i = 0; i < GDN_MAX_COLS_PER_LANE; i++)
        {
            const int col = lane + 32 * i;
            s[i] = col < sk ? rb[col] * gExp : 0.0f;
            if (col < sk) dotK += s[i] * k[col];
        }
        dotK = gdn_warp_sum(dotK);
        const float delta = (v[row] - dotK) * b;
        float dotQ = 0.0f;
#pragma unroll
        for (int i = 0; i < GDN_MAX_COLS_PER_LANE; i++)
        {
            const int col = lane + 32 * i;
            if (col < sk)
            {
                s[i] += k[col] * delta;
                rb[col] = s[i];
                dotQ += s[i] * q[col];
            }
        }
        dotQ = gdn_warp_sum(dotQ);
        if (lane == 0) o[row] = dotQ;
    }
    __syncthreads();

    float oo = 0.0f;
    for (int c = tid; c < sv; c += blockDim.x) oo += o[c] * o[c];
    const float inv = 1.0f / sqrtf(gdn_block_sum(oo, scratch) / sv + normEps);
    const float* z = proj + 2 * keyDim + valueDim + (size_t)h * sv;
    for (int c = tid; c < sv; c += blockDim.x)
    {
        const float zv = z[c];
        const float gate = sigmoidGate ? 1.0f / (1.0f + expf(-zv)) : zv / (1.0f + expf(-zv));
        output[(size_t)h * sv + c] = o[c] * inv * normW[c] * gate;
    }
}

__global__ void ssm_gdn_history_f32(float* __restrict__ history, const float* __restrict__ proj, int convDim, int kernel)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= convDim || kernel <= 1) return;
    for (int r = 0; r < kernel - 2; r++) history[(size_t)r * convDim + c] = history[(size_t)(r + 1) * convDim + c];
    history[(size_t)(kernel - 2) * convDim + c] = proj[c];
}

}
