// The Gated DeltaNet step of one token (IBackend.SsmGatedDeltaStep), F32, in two launches instead of the prefill's six.
//
//   ssm_gdn_rows_f32        blocks (h, y) for value head h: the causal conv + SiLU of the channels the head reads (its key head's q
//                           and k, its own v), the per-head L2 norms of q and k, the decay and beta gates, and the delta-rule update
//                           of the state rows block y holds (16 rows: a half-warp each), writing each row's readout to the output.
//                           The conv input row is read in place from the qk and v projections (no concatenation). Splitting a head's
//                           rows over blocks fills the card: one block per head left most of it idle on a one-token step.
//   ssm_gdn_norm_history_f32  blocks 0..hv-1: the gated RMS norm of head h's readout, in place; the blocks after them advance the
//                           conv carry by the token, after every block of the first launch has read the old carry.
//
// Every value is computed with the operations, and in the order, of ssm_prefill_f32.cu for one token (conv_split, l2norm_rows,
// delta_prefill, gated_norm_prefill, conv_history_update): the same per-thread conv sum, the same lane-strided sums reduced by
// the same xor butterflies, and the staged scan's state update (ssm_delta_prefill_f32: a half-warp per state row, the row's dots
// with k and q summed together, the readout o = (S.q) + delta (k.q) with k.q summed by one warp). The step therefore gives the
// bits the six prefill launches give (SsmGatedDeltaStepGpuTests holds it to that). Under numerics.ssmScanStaged=false the
// prefill runs the row-per-warp scan instead, and the backend runs the step as those composed ops.
//
// Build: src/HartsyInference.Cuda/Kernels/lm/build.sh (nvrtc).

#define GDN_THREADS 256
#define GDN_MAX_HEAD 256                       // widest key or value head held in shared memory
#define GDN_MAX_COLS_PER_LANE (GDN_MAX_HEAD / 16)   // a half-warp's lane holds every 16th column of a row

__device__ __forceinline__ float gdn_warp_sum(float v)
{
    for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_xor_sync(0xffffffffu, v, offset);
    return v;
}

// The sum over each half-warp's 16 lanes (ssm_prefill_f32.cu half_warp_sum). Every lane of the warp must take part.
__device__ __forceinline__ float gdn_half_warp_sum(float v)
{
    for (int offset = 8; offset > 0; offset >>= 1) v += __shfl_xor_sync(0xffffffffu, v, offset);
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

__global__ void __launch_bounds__(GDN_THREADS) ssm_gdn_rows_f32(
    float* __restrict__ output,          // [hv * sv]: each row's readout, normed by ssm_gdn_norm_history_f32
    float* __restrict__ state,           // [hv, sv, sk]
    const float* __restrict__ qk,        // [2 * kHeads * sk]: q then k, before the conv
    const float* __restrict__ v,         // [hv * sv], before the conv
    const float* __restrict__ alphaRaw,  // [hv]
    const float* __restrict__ betaRaw,   // [hv]
    const float* __restrict__ history,   // [kernel-1, convDim], read only here
    const float* __restrict__ convW,     // [convDim, kernel]
    const float* __restrict__ dtBias,    // [hv]
    const float* __restrict__ ssmA,      // [hv], -exp(A_log)
    unsigned int kHeads, unsigned int sk, unsigned int hv, unsigned int sv, unsigned int kernel,
    float l2Eps, float qScale)
{
    __shared__ float qs[GDN_MAX_HEAD], ks[GDN_MAX_HEAD], vs[GDN_MAX_HEAD];
    __shared__ float kqShared;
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
    // k.q of the normed rows, summed by one warp as ssm_delta_prefill_f32 sums it per token.
    if (warp == 0)
    {
        float p = 0.0f;
        for (unsigned int c = lane; c < sk; c += 32u) p += ks[c] * qs[c];
        p = gdn_warp_sum(p);
        if (lane == 0) kqShared = p;
    }
    __syncthreads();

    // ssm_delta_prefill_f32 for one token: one half-warp per state row, the row's columns strided over its 16 lanes. Every warp runs
    // the same passes (rows past sv compute on zeros and store nothing), so both halves of a warp reach each butterfly.
    const float bias = dtBias[h], decay = ssmA[h];
    const float av = alphaRaw[h] + bias;
    const float softplus = av > 20.0f ? av : logf(1.0f + expf(av));
    const float gExp = expf(softplus * decay);
    const float beta = 1.0f / (1.0f + expf(-betaRaw[h]));
    const float kq = kqShared;
    const unsigned int sub = lane & 15u, cols = (sk + 15u) >> 4;
    for (unsigned int rowBase = blockIdx.y * 2u * warps; rowBase < sv; rowBase += gridDim.y * 2u * warps)
    {
        const unsigned int row = rowBase + warp * 2u + (lane >> 4);
        const bool live = row < sv;
        float* st = state + ((size_t)h * sv + (live ? row : 0u)) * sk;
        float s[GDN_MAX_COLS_PER_LANE], kc[GDN_MAX_COLS_PER_LANE];
        float pk = 0.0f, pq = 0.0f;
#pragma unroll
        for (int i = 0; i < GDN_MAX_COLS_PER_LANE; i++)
        {
            if (i >= (int)cols) break;
            unsigned int c = sub + 16u * i;
            s[i] = live && c < sk ? st[c] : 0.0f;
            float kv = c < sk ? ks[c] : 0.0f;
            float qv = c < sk ? qs[c] : 0.0f;
            kc[i] = kv;
            s[i] *= gExp;
            pk += s[i] * kv;
            pq += s[i] * qv;
        }
        pk = gdn_half_warp_sum(pk);
        pq = gdn_half_warp_sum(pq);
        const float delta = ((live ? vs[row] : 0.0f) - pk) * beta;
#pragma unroll
        for (int i = 0; i < GDN_MAX_COLS_PER_LANE; i++)
        {
            if (i >= (int)cols) break;
            s[i] += kc[i] * delta;
        }
        if (live && sub == 0) output[(size_t)h * sv + row] = pq + delta * kq;
        if (live)
        {
#pragma unroll
            for (int i = 0; i < GDN_MAX_COLS_PER_LANE; i++)
            {
                unsigned int c = sub + 16u * i;
                if (i < (int)cols && c < sk) st[c] = s[i];
            }
        }
    }
}

// Blocks 0..hv-1: ssm_gated_norm_prefill_f32 for head h's readout row, in place (each thread reads its elements before it writes them).
// The blocks after them: ssm_conv_history_update_f32 for one token, a thread per conv channel: shift the carry by one row and append
// the token's conv input row.
__global__ void __launch_bounds__(GDN_THREADS) ssm_gdn_norm_history_f32(
    float* __restrict__ output, const float* __restrict__ z, const float* __restrict__ normW, float* __restrict__ history,
    const float* __restrict__ qk, const float* __restrict__ v, unsigned int hv, unsigned int sv, float normEps, unsigned int sigmoidGate,
    unsigned int convDim, unsigned int qkDim, unsigned int kernel)
{
    const unsigned int tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    if (blockIdx.x >= hv)
    {
        unsigned int c = (blockIdx.x - hv) * blockDim.x + tid;
        if (c >= convDim || kernel <= 1) return;
        for (unsigned int r = 0; r + 1 < kernel - 1; r++) history[(size_t)r * convDim + c] = history[(size_t)(r + 1) * convDim + c];
        history[(size_t)(kernel - 2) * convDim + c] = gdn_mixed(qk, v, c, qkDim);
        return;
    }
    __shared__ float invShared;
    const unsigned int h = blockIdx.x;
    float* os = output + (size_t)h * sv;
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
        os[c] = os[c] * inv * normW[c] * gate;
    }
}

}
