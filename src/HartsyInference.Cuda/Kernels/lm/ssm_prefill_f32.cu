// Gated-DeltaNet (Qwen3.5 linear attention) prefill over a whole token sequence, F32.
//
//   ssm_conv_split_prefill_f32      causal depthwise conv over [history ; qkvMixed] + SiLU, split to q/k/v
//   ssm_l2norm_rows_f32             per-head L2 norm (then a post-scale) of q or k, one warp per row
//   ssm_conv_history_update_f32     advances the conv carry to this call's last (kernel-1) pre-conv rows
//   ssm_delta_prefill_f32           the delta-rule recurrence, one half-warp per (state row, value head), sequential
//                                   over tokens: the rows of a head's [sv, sk] state never interact, so every
//                                   row is its own scan and the whole state stays in registers; the block stages
//                                   its tokens in shared memory (ssm_delta_prefill_rowwarp_f32: a warp per row,
//                                   reading global memory every token, under numerics.ssmScanStaged=false)
//   ssm_gated_norm_prefill_f32      rmsnorm(o)·normW·gate(z) per (token, value head), in place; gate is silu(z)
//                                   (Qwen3.5) or sigmoid(z) (Qwen4) by the `sigmoid` argument. The delta scan is
//                                   gate-agnostic; only this final norm differs.
//
// Launch order per layer: conv_split -> l2norm(q) -> l2norm(k) -> history_update -> delta -> gated_norm. The
// history update must follow conv_split, which reads the old carry. Contracts and the host reference:
// IBackend.SsmConvSplitPrefill / SsmDeltaPrefill and GatedDeltaNetReference. Sums are warp-tree ordered, so values
// agree with the sequential host loops to rounding, as the single-token step kernels in lm_f32.cu do.
//
// Build: src/HartsyInference.Cuda/Kernels/lm/build.sh.

#define SSM_MAX_COLS_PER_LANE 8   // sk <= 256

__device__ __forceinline__ float warp_sum(float v)
{
    for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_xor_sync(0xffffffffu, v, offset);
    return v;
}

extern "C" {

__global__ void ssm_conv_split_prefill_f32(
    float* __restrict__ qOut,            // [seq, keyDim]
    float* __restrict__ kOut,            // [seq, keyDim]
    float* __restrict__ vOut,            // [seq, valueDim]
    const float* __restrict__ qkvMixed,  // [seq, convDim]
    const float* __restrict__ history,   // [kernel-1, convDim]
    const float* __restrict__ convW,     // [convDim, kernel]
    unsigned int convDim,
    unsigned int keyDim,
    unsigned int valueDim,
    unsigned int kernel,
    unsigned int seq)
{
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (unsigned long long)seq * convDim) return;
    unsigned int s = (unsigned int)(idx / convDim);
    unsigned int c = (unsigned int)(idx - (unsigned long long)s * convDim);
    float acc = 0.0f;
    for (unsigned int j = 0; j < kernel; j++)
    {
        unsigned int combined = s + j;
        float src = combined < kernel - 1 ? history[(size_t)combined * convDim + c]
                                          : qkvMixed[(size_t)(combined - (kernel - 1)) * convDim + c];
        acc += convW[(size_t)c * kernel + j] * src;
    }
    float act = acc / (1.0f + expf(-acc));
    if (c < keyDim) qOut[(size_t)s * keyDim + c] = act;
    else if (c < 2u * keyDim) kOut[(size_t)s * keyDim + (c - keyDim)] = act;
    else vOut[(size_t)s * valueDim + (c - 2u * keyDim)] = act;
}

// One warp per contiguous row of `dim` values; blockDim.x = 32 * rowsPerBlock.
__global__ void ssm_l2norm_rows_f32(float* __restrict__ x, unsigned int dim, unsigned int rows, float eps, float postScale)
{
    unsigned int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    unsigned int lane = threadIdx.x & 31u;
    if (row >= rows) return;
    float* r = x + (size_t)row * dim;
    float sumSq = 0.0f;
    for (unsigned int c = lane; c < dim; c += 32u) sumSq += r[c] * r[c];
    float inv = 1.0f / sqrtf(warp_sum(sumSq) + eps);
    for (unsigned int c = lane; c < dim; c += 32u) r[c] = r[c] * inv * postScale;
}

// One thread per channel: shift the carry left by this call's rows, then append its last rows.
__global__ void ssm_conv_history_update_f32(float* __restrict__ history, const float* __restrict__ qkvMixed,
    unsigned int convDim, unsigned int kernel, unsigned int seq)
{
    unsigned int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= convDim || kernel <= 1) return;
    unsigned int carry = seq < kernel - 1 ? seq : kernel - 1;
    for (unsigned int r = 0; r + carry < kernel - 1; r++)
        history[(size_t)r * convDim + c] = history[(size_t)(r + carry) * convDim + c];
    for (unsigned int r = 0; r < carry; r++)
        history[(size_t)(kernel - 1 - carry + r) * convDim + c] = qkvMixed[(size_t)(seq - carry + r) * convDim + c];
}

// grid = (ceil(sv / SSM_SCAN_ROWS), hv), blockDim.x = 256, dynamic shared memory ssm_scan_smem_bytes(sk) (host:
// CudaKernels.SsmScanSharedBytes). Each half-warp owns one state row of value head h, its sk columns in registers, sk / 16
// per lane. The block stages SSM_SCAN_CHUNK tokens at a time in shared memory (their k and q, the head's decay, beta and k.q,
// and its rows' v), so a step reads no global memory. Per step the row's two dots with k and q reduce together, and the
// readout is o = (S·q) + delta (k·q), which equals the reference's ((S + k delta)·q) up to rounding.
#define SSM_SCAN_ROWS 16
#define SSM_SCAN_CHUNK 16
#define SSM_SCAN_MAX_COLS 16   // sk <= 256

__device__ __forceinline__ float half_warp_sum(float v)
{
    for (int offset = 8; offset > 0; offset >>= 1) v += __shfl_xor_sync(0xffffffffu, v, offset);
    return v;
}

__global__ void __launch_bounds__(256) ssm_delta_prefill_f32(
    float* __restrict__ output,          // [seq, hv*sv]  pre-norm readout o = S·q
    float* __restrict__ state,           // [hv, sv, sk]
    const float* __restrict__ q,         // [seq, (hv/repeat)*sk]
    const float* __restrict__ k,         // [seq, (hv/repeat)*sk]
    const float* __restrict__ v,         // [seq, hv*sv]
    const float* __restrict__ alphaRaw,  // [seq, hv]
    const float* __restrict__ betaRaw,   // [seq, hv]
    const float* __restrict__ dtBias,    // [hv]
    const float* __restrict__ ssmA,      // [hv]
    unsigned int seq,
    unsigned int hv,
    unsigned int sv,
    unsigned int sk,
    unsigned int repeat)
{
    extern __shared__ float smem[];
    float* ks = smem;                                   // [CHUNK][sk]
    float* qs = ks + SSM_SCAN_CHUNK * sk;               // [CHUNK][sk]
    float* vs = qs + SSM_SCAN_CHUNK * sk;               // [CHUNK][ROWS]
    float* os = vs + SSM_SCAN_CHUNK * SSM_SCAN_ROWS;    // [CHUNK][ROWS]
    float* gs = os + SSM_SCAN_CHUNK * SSM_SCAN_ROWS;    // [CHUNK] decay
    float* bs = gs + SSM_SCAN_CHUNK;                    // [CHUNK] beta
    float* kq = bs + SSM_SCAN_CHUNK;                    // [CHUNK] k.q

    const unsigned int h = blockIdx.y;
    const unsigned int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const unsigned int sub = lane & 15u, local = warp * 2u + (lane >> 4);
    const unsigned int rowBase = blockIdx.x * SSM_SCAN_ROWS, row = rowBase + local;
    const bool live = row < sv;
    const unsigned int kh = h / repeat;
    const unsigned int keyDim = (hv / repeat) * sk;
    const unsigned int valueDim = hv * sv;
    const unsigned int cols = (sk + 15u) >> 4;
    float* st = state + ((size_t)h * sv + (live ? row : 0u)) * sk;
    float s[SSM_SCAN_MAX_COLS];
#pragma unroll
    for (int i = 0; i < SSM_SCAN_MAX_COLS; i++)
    {
        unsigned int c = sub + 16u * i;
        s[i] = live && i < (int)cols && c < sk ? st[c] : 0.0f;
    }
    const float bias = dtBias[h];
    const float decay = ssmA[h];

    for (unsigned int t0 = 0; t0 < seq; t0 += SSM_SCAN_CHUNK)
    {
        const unsigned int count = seq - t0 < SSM_SCAN_CHUNK ? seq - t0 : SSM_SCAN_CHUNK;
        __syncthreads();   // the previous chunk's readouts are written out and its k, q are no longer read
        for (unsigned int i = tid; i < count * sk; i += blockDim.x)
        {
            unsigned int t = i / sk, c = i - t * sk;
            ks[i] = k[(size_t)(t0 + t) * keyDim + (size_t)kh * sk + c];
            qs[i] = q[(size_t)(t0 + t) * keyDim + (size_t)kh * sk + c];
        }
        for (unsigned int i = tid; i < count * SSM_SCAN_ROWS; i += blockDim.x)
        {
            unsigned int t = i / SSM_SCAN_ROWS, r = i - t * SSM_SCAN_ROWS;
            vs[i] = rowBase + r < sv ? v[(size_t)(t0 + t) * valueDim + (size_t)h * sv + rowBase + r] : 0.0f;
        }
        if (tid < count)
        {
            float av = alphaRaw[(size_t)(t0 + tid) * hv + h] + bias;
            float softplus = av > 20.0f ? av : logf(1.0f + expf(av));
            gs[tid] = expf(softplus * decay);
            bs[tid] = 1.0f / (1.0f + expf(-betaRaw[(size_t)(t0 + tid) * hv + h]));
        }
        __syncthreads();
        // k.q per token: one warp per token, before any row needs it.
        for (unsigned int t = warp; t < count; t += blockDim.x >> 5)
        {
            float p = 0.0f;
            for (unsigned int c = lane; c < sk; c += 32u) p += ks[t * sk + c] * qs[t * sk + c];
            p = warp_sum(p);
            if (lane == 0) kq[t] = p;
        }
        __syncthreads();

        for (unsigned int t = 0; t < count; t++)
        {
            const float g = gs[t];
            const float* kr = ks + t * sk;
            const float* qr = qs + t * sk;
            float pk = 0.0f, pq = 0.0f;
            float kc[SSM_SCAN_MAX_COLS];
#pragma unroll
            for (int i = 0; i < SSM_SCAN_MAX_COLS; i++)
            {
                if (i >= (int)cols) break;
                unsigned int c = sub + 16u * i;
                float kv = c < sk ? kr[c] : 0.0f;
                float qv = c < sk ? qr[c] : 0.0f;
                kc[i] = kv;
                s[i] *= g;
                pk += s[i] * kv;
                pq += s[i] * qv;
            }
            pk = half_warp_sum(pk);
            pq = half_warp_sum(pq);
            const float delta = (vs[t * SSM_SCAN_ROWS + local] - pk) * bs[t];
#pragma unroll
            for (int i = 0; i < SSM_SCAN_MAX_COLS; i++)
            {
                if (i >= (int)cols) break;
                s[i] += kc[i] * delta;
            }
            if (sub == 0) os[t * SSM_SCAN_ROWS + local] = pq + delta * kq[t];
        }
        __syncthreads();
        for (unsigned int i = tid; i < count * SSM_SCAN_ROWS; i += blockDim.x)
        {
            unsigned int t = i / SSM_SCAN_ROWS, r = i - t * SSM_SCAN_ROWS;
            if (rowBase + r < sv) output[(size_t)(t0 + t) * valueDim + (size_t)h * sv + rowBase + r] = os[i];
        }
    }
    if (live)
    {
#pragma unroll
        for (int i = 0; i < SSM_SCAN_MAX_COLS; i++)
        {
            unsigned int c = sub + 16u * i;
            if (i < (int)cols && c < sk) st[c] = s[i];
        }
    }
}

// The row-per-warp scan this kernel replaced, kept as the reference form of the recurrence: grid = (ceil(sv / rowsPerBlock), hv),
// blockDim.x = 32 * rowsPerBlock; warp w of block (bx, h) owns state row bx * rowsPerBlock + w of value head h.
__global__ void ssm_delta_prefill_rowwarp_f32(
    float* __restrict__ output,          // [seq, hv*sv]  pre-norm readout o = S·q
    float* __restrict__ state,           // [hv, sv, sk]
    const float* __restrict__ q,         // [seq, (hv/repeat)*sk]
    const float* __restrict__ k,         // [seq, (hv/repeat)*sk]
    const float* __restrict__ v,         // [seq, hv*sv]
    const float* __restrict__ alphaRaw,  // [seq, hv]
    const float* __restrict__ betaRaw,   // [seq, hv]
    const float* __restrict__ dtBias,    // [hv]
    const float* __restrict__ ssmA,      // [hv]
    unsigned int seq,
    unsigned int hv,
    unsigned int sv,
    unsigned int sk,
    unsigned int repeat)
{
    unsigned int h = blockIdx.y;
    unsigned int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    unsigned int lane = threadIdx.x & 31u;
    if (row >= sv) return;
    unsigned int kh = h / repeat;
    unsigned int keyDim = (hv / repeat) * sk;
    unsigned int valueDim = hv * sv;
    float* st = state + ((size_t)h * sv + row) * sk;
    float s[SSM_MAX_COLS_PER_LANE];
#pragma unroll
    for (int i = 0; i < SSM_MAX_COLS_PER_LANE; i++)
    {
        unsigned int c = lane + 32u * i;
        s[i] = c < sk ? st[c] : 0.0f;
    }
    float bias = dtBias[h];
    float decay = ssmA[h];
    for (unsigned int t = 0; t < seq; t++)
    {
        float av = alphaRaw[(size_t)t * hv + h] + bias;
        float softplus = av > 20.0f ? av : logf(1.0f + expf(av));
        float gExp = expf(softplus * decay);
        float beta = 1.0f / (1.0f + expf(-betaRaw[(size_t)t * hv + h]));
        const float* kv = k + (size_t)t * keyDim + (size_t)kh * sk;
        const float* qv = q + (size_t)t * keyDim + (size_t)kh * sk;
        float kr[SSM_MAX_COLS_PER_LANE];
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < SSM_MAX_COLS_PER_LANE; i++)
        {
            unsigned int c = lane + 32u * i;
            kr[i] = c < sk ? __ldg(kv + c) : 0.0f;
            s[i] *= gExp;
            dot += s[i] * kr[i];
        }
        dot = warp_sum(dot);
        float delta = (__ldg(v + (size_t)t * valueDim + (size_t)h * sv + row) - dot) * beta;
        float o = 0.0f;
#pragma unroll
        for (int i = 0; i < SSM_MAX_COLS_PER_LANE; i++)
        {
            unsigned int c = lane + 32u * i;
            s[i] += kr[i] * delta;
            o += c < sk ? s[i] * __ldg(qv + c) : 0.0f;
        }
        o = warp_sum(o);
        if (lane == 0) output[(size_t)t * valueDim + (size_t)h * sv + row] = o;
    }
#pragma unroll
    for (int i = 0; i < SSM_MAX_COLS_PER_LANE; i++)
    {
        unsigned int c = lane + 32u * i;
        if (c < sk) st[c] = s[i];
    }
}

// One warp per (token, value head) row of sv values, in place over `output`. sigmoid == 0: silu(z) (Qwen3.5);
// sigmoid != 0: sigmoid(z) (Qwen4). Each branch keeps its own formula.
__global__ void ssm_gated_norm_prefill_f32(float* __restrict__ output, const float* __restrict__ z,
    const float* __restrict__ normW, unsigned int rows, unsigned int sv, float eps, unsigned int sigmoid)
{
    unsigned int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    unsigned int lane = threadIdx.x & 31u;
    if (row >= rows) return;
    float* o = output + (size_t)row * sv;
    const float* zr = z + (size_t)row * sv;
    float var = 0.0f;
    for (unsigned int c = lane; c < sv; c += 32u) var += o[c] * o[c];
    float inv = 1.0f / sqrtf(warp_sum(var) / (float)sv + eps);
    for (unsigned int c = lane; c < sv; c += 32u)
    {
        float zv = zr[c];
        float gate = sigmoid ? (1.0f / (1.0f + expf(-zv))) : (zv / (1.0f + expf(-zv)));
        o[c] = o[c] * inv * normW[c] * gate;
    }
}

}
