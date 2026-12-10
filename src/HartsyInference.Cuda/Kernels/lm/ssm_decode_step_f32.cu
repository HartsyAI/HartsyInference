// The Gated DeltaNet step of one token (IBackend.SsmGatedDeltaStep), F32, in two launches instead of the prefill's six.
//
//   ssm_gdn_step_f32        one block per value head h: the causal conv + SiLU of the channels the head reads (its key head's q and
//                           k, its own v), the per-head L2 norms of q and k, the decay and beta gates, the delta-rule update of the
//                           head's [sv, sk] state and the gated RMS norm of its output. The conv input row is read in place from
//                           the qk and v projections (no concatenation).
//   ssm_gdn_history_f32     advances the conv carry by the token, after every block has read the old carry.
//
// Every value is computed with the operations, and in the order, of ssm_prefill_f32.cu for one token (conv_split, l2norm_rows,
// delta_prefill, gated_norm_prefill, conv_history_update): the same per-thread conv sum, the same lane-strided sums reduced by
// the same xor butterfly in one warp, the same per-row state update. The step therefore gives the bits the six prefill launches
// give (Qwen4DeltaStepCudaTests holds it to that).
//
// Build: src/HartsyInference.Cuda/Kernels/lm/build.sh (nvrtc).

#define GDN_THREADS 256
#define GDN_MAX_HEAD 256                       // widest key or value head held in shared memory
#define GDN_MAX_COLS_PER_LANE (GDN_MAX_HEAD / 32)

__device__ __forceinline__ float gdn_warp_sum(float v)
{
    for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_xor_sync(0xffffffffu, v, offset);
    return v;
}

// Channel c of the conv input row [qk | v].
__device__ __forceinline__ float gdn_mixed(const float* __restrict__ qk, const float* __restrict__ v, unsigned int c, unsigned int qkDim)
{
    return c < qkDim ? qk[c] : v[c - qkDim];
}

// The causal conv of channel c over [history ; row] and SiLU (ssm_conv_split_prefill_f32 at s = 0).
__device__ __forceinline__ float gdn_conv(const float* __restrict__ qk, const float* __restrict__ v, const float* __restrict__ history,
    const float* __restrict__ convW, unsigned int c, unsigned int convDim, unsigned int qkDim, unsigned int kernel)
{
    float acc = 0.0f;
    for (unsigned int j = 0; j < kernel; j++)
    {
        float src = j < kernel - 1 ? history[(size_t)j * convDim + c] : gdn_mixed(qk, v, c, qkDim);
        acc += convW[(size_t)c * kernel + j] * src;
    }
    return acc / (1.0f + expf(-acc));
}

// ssm_l2norm_rows_f32 on one row held in shared memory, by one warp.
__device__ __forceinline__ void gdn_l2norm_row(float* r, unsigned int dim, float eps, float postScale, unsigned int lane)
{
    float sumSq = 0.0f;
    for (unsigned int c = lane; c < dim; c += 32u) sumSq += r[c] * r[c];
    float inv = 1.0f / sqrtf(gdn_warp_sum(sumSq) + eps);
    for (unsigned int c = lane; c < dim; c += 32u) r[c] = r[c] * inv * postScale;
}

extern "C" {

__global__ void __launch_bounds__(GDN_THREADS) ssm_gdn_step_f32(
    float* __restrict__ output,          // [hv * sv]
    float* __restrict__ state,           // [hv, sv, sk]
    const float* __restrict__ qk,        // [2 * kHeads * sk]: q then k, before the conv
    const float* __restrict__ v,         // [hv * sv], before the conv
    const float* __restrict__ z,         // [hv * sv]
    const float* __restrict__ alphaRaw,  // [hv]
    const float* __restrict__ betaRaw,   // [hv]
    const float* __restrict__ history,   // [kernel-1, convDim], read only here
    const float* __restrict__ convW,     // [convDim, kernel]
    const float* __restrict__ dtBias,    // [hv]
    const float* __restrict__ ssmA,      // [hv], -exp(A_log)
    const float* __restrict__ normW,     // [sv]
    unsigned int kHeads, unsigned int sk, unsigned int hv, unsigned int sv, unsigned int kernel,
    float l2Eps, float qScale, float normEps, unsigned int sigmoidGate)
{
    __shared__ float qs[GDN_MAX_HEAD], ks[GDN_MAX_HEAD], vs[GDN_MAX_HEAD], os[GDN_MAX_HEAD];
    __shared__ float invShared;
    const unsigned int h = blockIdx.x, repeat = hv / kHeads, kh = h / repeat;
    const unsigned int keyDim = kHeads * sk, qkDim = 2u * keyDim, convDim = qkDim + hv * sv;
    const unsigned int tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5, warps = blockDim.x >> 5;

    for (unsigned int c = tid; c < sk; c += blockDim.x)
    {
        qs[c] = gdn_conv(qk, v, history, convW, kh * sk + c, convDim, qkDim, kernel);
        ks[c] = gdn_conv(qk, v, history, convW, keyDim + kh * sk + c, convDim, qkDim, kernel);
    }
    for (unsigned int c = tid; c < sv; c += blockDim.x) vs[c] = gdn_conv(qk, v, history, convW, qkDim + h * sv + c, convDim, qkDim, kernel);
    __syncthreads();
    if (warp == 0) gdn_l2norm_row(qs, sk, l2Eps, qScale, lane);
    else if (warp == 1) gdn_l2norm_row(ks, sk, l2Eps, 1.0f, lane);
    __syncthreads();

    // ssm_delta_prefill_f32 for one token: one warp per state row, the row's columns strided over the lanes.
    const float bias = dtBias[h], decay = ssmA[h];
    const float av = alphaRaw[h] + bias;
    const float softplus = av > 20.0f ? av : logf(1.0f + expf(av));
    const float gExp = expf(softplus * decay);
    const float beta = 1.0f / (1.0f + expf(-betaRaw[h]));
    for (unsigned int row = warp; row < sv; row += warps)
    {
        float* st = state + ((size_t)h * sv + row) * sk;
        float s[GDN_MAX_COLS_PER_LANE], kr[GDN_MAX_COLS_PER_LANE];
#pragma unroll
        for (int i = 0; i < GDN_MAX_COLS_PER_LANE; i++)
        {
            unsigned int c = lane + 32u * i;
            s[i] = c < sk ? st[c] : 0.0f;
        }
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < GDN_MAX_COLS_PER_LANE; i++)
        {
            unsigned int c = lane + 32u * i;
            kr[i] = c < sk ? ks[c] : 0.0f;
            s[i] *= gExp;
            dot += s[i] * kr[i];
        }
        dot = gdn_warp_sum(dot);
        float delta = (vs[row] - dot) * beta;
        float o = 0.0f;
#pragma unroll
        for (int i = 0; i < GDN_MAX_COLS_PER_LANE; i++)
        {
            unsigned int c = lane + 32u * i;
            s[i] += kr[i] * delta;
            o += c < sk ? s[i] * qs[c] : 0.0f;
        }
        o = gdn_warp_sum(o);
        if (lane == 0) os[row] = o;
#pragma unroll
        for (int i = 0; i < GDN_MAX_COLS_PER_LANE; i++)
        {
            unsigned int c = lane + 32u * i;
            if (c < sk) st[c] = s[i];
        }
    }
    __syncthreads();

    // ssm_gated_norm_prefill_f32 for the head's row.
    if (warp == 0)
    {
        float var = 0.0f;
        for (unsigned int c = lane; c < sv; c += 32u) var += os[c] * os[c];
        float inv = 1.0f / sqrtf(gdn_warp_sum(var) / (float)sv + normEps);
        if (lane == 0) invShared = inv;
    }
    __syncthreads();
    const float inv = invShared;
    const float* zr = z + (size_t)h * sv;
    for (unsigned int c = tid; c < sv; c += blockDim.x)
    {
        float zv = zr[c];
        float gate = sigmoidGate ? (1.0f / (1.0f + expf(-zv))) : (zv / (1.0f + expf(-zv)));
        output[(size_t)h * sv + c] = os[c] * inv * normW[c] * gate;
    }
}

// ssm_conv_history_update_f32 for one token: shift the carry by one row and append the token's conv input row.
__global__ void ssm_gdn_history_f32(float* __restrict__ history, const float* __restrict__ qk, const float* __restrict__ v,
    unsigned int convDim, unsigned int qkDim, unsigned int kernel)
{
    unsigned int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= convDim || kernel <= 1) return;
    for (unsigned int r = 0; r + 1 < kernel - 1; r++) history[(size_t)r * convDim + c] = history[(size_t)(r + 1) * convDim + c];
    history[(size_t)(kernel - 2) * convDim + c] = gdn_mixed(qk, v, c, qkDim);
}

}
