// Fused MoE decode kernels for a small batch (a few tokens): the routed experts and the shared expert of one layer in two
// launches, with the expert ids read from device memory (no host read between the router and the output, graph-capturable).
//
//   moe_fused_gateup   act[r] = act(gate . x) * (up . x) for every routed (token, slot) row and every token's shared-expert row,
//                      plus each token's shared-gate logit (sharedGateW . x, F32). The token's activation is quantized to Q8_1 in
//                      shared memory with the arithmetic of quantize_activation_q8_1_f32, so every dot equals the indexed path's.
//   moe_fused_down     out[t] = sigmoid(gateLogit[t]) * (sharedDown . actShared[t]) + sum_j w[t, j] * (down[ids[t, j]] . act[t, j]),
//                      in that order (moe_combine_slots_f32's), each act row quantized to Q8_1 in shared memory.
//
// A translation unit defines, before including this file:
//   FUSED_SUFFIX                              kernel-name suffix of the routed experts' format (_q4k, _q6k, _q8_0)
//   fused_row_bytes(K)                        bytes of one routed weight row of K elements
//   fused_row_partial(w, xq, xd, xs, K, lane) per-lane partial dot of one routed weight row against one Q8_1 row (one warp per row)
// and optionally FUSED_HAS_PAIR with fused_row_partial_pair(wg, wu, xq, xd, xs, K, lane, &g, &u).
// The Q8_0 row dot (mul_mat_vec_q8_0_q8_1.cu) must be included as well: the shared expert is the routed format (sharedFmt 0) or Q8_0 (1).
//
// Weights: by default expert e's rows sit at base + e * expertStride (a resident stack). With rowPtrs set (an expert cache whose experts
// are separate allocations), row r reads its gate/up/down rows from rowPtrs[r], rowPtrs[rows + r] and rowPtrs[2 * rows + r]; a 0 entry
// skips that (token, slot) pair, which then adds nothing (its expert runs elsewhere).
//
// Layout: routed act rows r = token * topk + slot (N wide), then one shared row per token (Ns wide) at act + tokens * topk * N.
// Launch gateup: grid (ceil(max(N, Ns) / warps), tokens * (topk + hasShared)), block (32, warps), dynamic smem fused_q8_bytes(K).
// Launch down:   grid (ceil(H / warps), tokens), block (32, warps), dynamic smem fused_q8_bytes(topk * N + Ns).

#define FUSED_CAT2(a, b) a##b
#define FUSED_CAT(a, b) FUSED_CAT2(a, b)
#define FUSED_NAME(base) FUSED_CAT(base, FUSED_SUFFIX)

#ifndef FUSED_COMMON_DEFINED
#define FUSED_COMMON_DEFINED

__device__ __forceinline__ float fused_warp_sum(float v)
{
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ long long fused_q8_0_row_bytes(int K) { return (long long)(K / 32) * 34; }

// Quantizes len values (a multiple of 32) to Q8_1 in shared memory, one warp per 32-block, exactly as quantize_activation_q8_1_f32.
__device__ __forceinline__ void fused_quantize_q8_1(const float* __restrict__ x, int len, signed char* xq, float* xd, float* xs)
{
    const int lane = threadIdx.x;
    const int blocks = len / 32;
    for (int blk = threadIdx.y; blk < blocks; blk += blockDim.y) {
        const float v = x[(size_t)blk * 32 + lane];
        float amax = fabsf(v);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float scale = amax / 127.0f;
        const float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
        int q = __float2int_rn(v * inv);
        q = max(-127, min(127, q));
        xq[blk * 32 + lane] = (signed char)q;
        int s = q;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane == 0) { xd[blk] = scale; xs[blk] = (float)s; }
    }
}

__device__ __forceinline__ float fused_act(float g, int gelu)
{
    if (gelu) {
        const float c = 0.7978845608028654f;   // sqrt(2/pi)
        return 0.5f * g * (1.0f + tanhf(c * (g + 0.044715f * g * g * g)));
    }
    return g / (1.0f + expf(-g));
}

#endif

// One routed or shared weight row against a Q8_1 row: the routed format, or Q8_0 when q8 is set.
__device__ __forceinline__ float FUSED_NAME(fused_dot)(const unsigned char* w, const signed char* xq, const float* xd, const float* xs,
                                                       int K, int q8, int lane)
{
    return q8 ? q8_0_q8_1_row_partial(w, xq, xd, K / 32, 0, 8, lane) : fused_row_partial(w, xq, xd, xs, K, lane);
}

extern "C" __global__ void FUSED_NAME(moe_fused_gateup)(
    float* __restrict__ act,
    float* __restrict__ gateLogit,
    const float* __restrict__ x,
    const unsigned char* __restrict__ gateW,
    const unsigned char* __restrict__ upW,
    const int* __restrict__ ids,
    long long expertStride,
    const unsigned long long* __restrict__ rowPtrs,
    const unsigned char* __restrict__ sharedGateW,
    const unsigned char* __restrict__ sharedUpW,
    const float* __restrict__ sharedGateScoreW,
    int sharedFmt, int N, int Ns, int K, int topk, int tokens, int numExperts, int gelu,
    const signed char* __restrict__ xqIn, const float* __restrict__ xdIn, const float* __restrict__ xsIn)
{
    extern __shared__ __align__(16) unsigned char smem[];
    const int lane = threadIdx.x;
    const int row = blockIdx.y;
    const int routedRows = tokens * topk;
    const bool shared = row >= routedRows;
    const int token = shared ? row - routedRows : row / topk;
    const float* xr = x + (size_t)token * K;

    // The activation quantized once for the call (xqIn: the quantize_activation_q8_1_f32 rows, the same bytes), else here per block.
    const signed char* xq;
    const float* xd;
    const float* xs;
    if (xqIn != nullptr) {
        xq = xqIn + (size_t)token * K;
        xd = xdIn + (size_t)token * (K / 32);
        xs = xsIn + (size_t)token * (K / 32);
    } else {
        signed char* q = (signed char*)smem;
        float* d = (float*)(smem + ((K + 15) & ~15));
        float* m = d + K / 32;
        fused_quantize_q8_1(xr, K, q, d, m);
        __syncthreads();
        xq = q; xd = d; xs = m;
    }

    // The shared-gate logit, once per token, in F32 from the unquantized activation.
    if (shared && sharedGateScoreW != nullptr && blockIdx.x == 0 && threadIdx.y == 0) {
        float acc = 0.0f;
        for (int i = lane; i < K; i += 32) acc += sharedGateScoreW[i] * xr[i];
        acc = fused_warp_sum(acc);
        if (lane == 0) gateLogit[token] = acc;
    }

    const int n = blockIdx.x * blockDim.y + threadIdx.y;
    const int width = shared ? Ns : N;
    if (n >= width) return;

    float g = 0.0f, u = 0.0f;
    if (shared) {
        const int q8 = sharedFmt;
        const long long off = (long long)n * (q8 ? fused_q8_0_row_bytes(K) : fused_row_bytes(K));
        g = FUSED_NAME(fused_dot)(sharedGateW + off, xq, xd, xs, K, q8, lane);
        u = FUSED_NAME(fused_dot)(sharedUpW + off, xq, xd, xs, K, q8, lane);
    } else {
        const unsigned char* gw = nullptr;
        const unsigned char* uw = nullptr;
        if (rowPtrs != nullptr) {
            gw = (const unsigned char*)rowPtrs[row];
            uw = (const unsigned char*)rowPtrs[routedRows + row];
        } else {
            const int e = ids[row];
            if (e >= 0 && e < numExperts) {
                gw = gateW + (long long)e * expertStride;
                uw = upW + (long long)e * expertStride;
            }
        }
        if (gw != nullptr && uw != nullptr) {
            const long long off = (long long)n * fused_row_bytes(K);
#ifdef FUSED_HAS_PAIR
            fused_row_partial_pair(gw + off, uw + off, xq, xd, xs, K, lane, &g, &u);
#else
            g = fused_row_partial(gw + off, xq, xd, xs, K, lane);
            u = fused_row_partial(uw + off, xq, xd, xs, K, lane);
#endif
        }
    }
    g = fused_warp_sum(g);
    u = fused_warp_sum(u);
    if (lane == 0) {
        float* dst = shared ? act + (size_t)routedRows * N + (size_t)token * Ns : act + (size_t)row * N;
        dst[n] = fused_act(g, gelu) * u;
    }
}

extern "C" __global__ void FUSED_NAME(moe_fused_down)(
    float* __restrict__ out,
    const float* __restrict__ act,
    const float* __restrict__ gateLogit,
    const float* __restrict__ topkWeight,
    const unsigned char* __restrict__ downW,
    const int* __restrict__ ids,
    long long expertStride,
    const unsigned long long* __restrict__ rowPtrs,
    const unsigned char* __restrict__ sharedDownW,
    int sharedFmt, int H, int N, int Ns, int topk, int tokens, int numExperts,
    const signed char* __restrict__ actQ, const float* __restrict__ actD, const float* __restrict__ actS)
{
    extern __shared__ __align__(16) unsigned char smem[];
    const int t = blockIdx.y;
    const bool hasShared = sharedDownW != nullptr;
    const int len = topk * N + (hasShared ? Ns : 0);
    // The token's routed rows (q) and its shared row (sq), Q8_1: from the whole act quantized once for the call (actQ: the same bytes per
    // 32-block), else quantized here per block into one run in that order.
    const signed char* xq;
    const float* xd;
    const float* xs;
    const signed char* sq;
    const float* sd;
    const float* ss;
    if (actQ != nullptr) {
        const size_t r = (size_t)t * topk * N, sh = (size_t)tokens * topk * N + (size_t)t * Ns;
        xq = actQ + r; xd = actD + r / 32; xs = actS + r / 32;
        sq = actQ + sh; sd = actD + sh / 32; ss = actS + sh / 32;
    } else {
        signed char* q = (signed char*)smem;
        float* d = (float*)(smem + ((len + 15) & ~15));
        float* m = d + len / 32;
        fused_quantize_q8_1(act + (size_t)t * topk * N, topk * N, q, d, m);
        if (hasShared)
            fused_quantize_q8_1(act + (size_t)tokens * topk * N + (size_t)t * Ns, Ns, q + topk * N, d + topk * N / 32, m + topk * N / 32);
        __syncthreads();
        xq = q; xd = d; xs = m;
        sq = q + topk * N; sd = d + topk * N / 32; ss = m + topk * N / 32;
    }

    const int lane = threadIdx.x;
    const int h = blockIdx.x * blockDim.y + threadIdx.y;
    if (h >= H) return;

    float acc = 0.0f;
    if (hasShared) {
        const int q8 = sharedFmt;
        const long long off = (long long)h * (q8 ? fused_q8_0_row_bytes(Ns) : fused_row_bytes(Ns));
        float s = fused_warp_sum(FUSED_NAME(fused_dot)(sharedDownW + off, sq, sd, ss, Ns, q8, lane));
        if (gateLogit != nullptr) s *= 1.0f / (1.0f + expf(-gateLogit[t]));
        acc = s;
    }
    for (int j = 0; j < topk; ++j) {
        const int r = t * topk + j;
        const unsigned char* dw = nullptr;
        if (rowPtrs != nullptr) {
            dw = (const unsigned char*)rowPtrs[2 * tokens * topk + r];
        } else {
            const int e = ids[r];
            if (e >= 0 && e < numExperts) dw = downW + (long long)e * expertStride;
        }
        float v = 0.0f;
        if (dw != nullptr) {
            const int o = j * N;
            v = fused_row_partial(dw + (long long)h * fused_row_bytes(N), xq + o, xd + o / 32, xs + o / 32, N, lane);
        }
        v = fused_warp_sum(v);
        acc += topkWeight[t * topk + j] * v;
    }
    if (lane == 0) out[(size_t)t * H + h] = acc;
}
