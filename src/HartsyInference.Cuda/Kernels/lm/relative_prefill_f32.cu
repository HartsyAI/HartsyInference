// One CTA per [row, query head]. Keys and values share [position, 2, kv head, 128] storage.
// The host clips queries and keys and scales the relative queries using the absolute position.
extern "C" __global__ void relative_prefill_f32(
    float* output, const float* queries, const float* kv, const float* relative,
    const float* bias, const float* sinks, const float* gates,
    int prefix, int heads, int kvHeads, int extent, int window, float scale,
    float* scratch, int columns, int itemOffset)
{
    // Longer full attention uses a bounded slice of global memory shared across successive launches.
    extern __shared__ float localScores[];
    float* logits = scratch ? scratch + blockIdx.x * columns : localScores;
    __shared__ float peaks[4];
    __shared__ float denominator;
    const int t = threadIdx.x;
    const int item = itemOffset + blockIdx.x;
    const int head = item % heads;
    const int position = prefix + item / heads;
    const int first = window ? max(0, position + 1 - window) : 0;
    const int count = position - first + 1;
    const int width = kvHeads * 128;
    const float* keys = kv + 2 * width * first + head / (heads / kvHeads) * 128;
    const float* q = queries + item * 128;
    const float* r = relative + item * 16;

    // Match the host's four 8-lane accumulators. Explicit rounding prevents FMA contraction.
    const int lane = t & 7;
    const unsigned mask = 0xffu << (t & 24);
    for (int j = t / 8; j < count; j += 16)
    {
        const float* k = keys + 2 * width * j;
        float a = 0, b = 0, c = 0, d = 0;
        #pragma unroll
        for (int offset = 0; offset < 128; offset += 32)
        {
            const int i = offset + lane;
            a = __fadd_rn(a, __fmul_rn(q[i], k[i]));
            b = __fadd_rn(b, __fmul_rn(q[i + 8], k[i + 8]));
            c = __fadd_rn(c, __fmul_rn(q[i + 16], k[i + 16]));
            d = __fadd_rn(d, __fmul_rn(q[i + 24], k[i + 24]));
        }
        float dot = (a + b) + (c + d);
        #pragma unroll
        for (int delta = 1; delta < 8; delta *= 2)
            dot += __shfl_down_sync(mask, dot, delta, 8);
        if (lane == 0) logits[j] = __fmul_rn(dot, scale);
    }
    __syncthreads();

    float peak = sinks[item];
    for (int j = t; j < count; j += 128)
    {
        const int distance = count - 1 - j;
        float score = logits[j];
        if (distance < extent)
        {
            float shift = 0;
            #pragma unroll
            for (int i = 0; i < 16; ++i)
                shift = __fadd_rn(shift, __fmul_rn(r[i], bias[distance * 16 + i]));
            score += shift;
            logits[j] = score;
        }
        peak = fmaxf(peak, score);
    }
    #pragma unroll
    for (int delta = 16; delta; delta /= 2)
        peak = fmaxf(peak, __shfl_down_sync(0xffffffffu, peak, delta));
    if (!(t & 31)) peaks[t / 32] = peak;
    __syncthreads();
    peak = fmaxf(fmaxf(peaks[0], peaks[1]), fmaxf(peaks[2], peaks[3]));
    for (int j = t; j < count; j += 128) logits[j] = expf(logits[j] - peak);
    __syncthreads();

    // Preserve key order for the sink denominator and every channel of the weighted value sum.
    if (t == 0)
    {
        float total = expf(sinks[item] - peak);
        for (int j = 0; j < count; ++j) total += logits[j];
        denominator = total;
    }
    float result = 0;
    const float* values = keys + width + t;
    #pragma unroll 8
    for (int j = 0; j < count; ++j)
        result = __fadd_rn(result, __fmul_rn(logits[j], values[2 * width * j]));
    __syncthreads();
    const int i = item * 128 + t;
    output[i] = result / denominator / (1.f + expf(-gates[i]));
}
