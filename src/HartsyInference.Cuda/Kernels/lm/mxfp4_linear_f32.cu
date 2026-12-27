// y = x · Wᵀ with W an MXFP4 weight kept packed: E2M1 nibbles (low nibble the even column) and one E8M0 scale per 32 columns, element
// w = E2M1(nibble) · 2^(scale − 127). One block per output row; its threads stride the columns for every input row, then reduce.
// Matches Mxfp4LinearReference.Apply (Core). Sums are tree-ordered, so values agree with the sequential reference to rounding.

#define MXFP4_LINEAR_THREADS 256

// The block stride is a multiple of 32, so every column assigned to this thread has the parity of tid.
__device__ __forceinline__ float mxfp4_step(float acc, float x, unsigned char b, unsigned char scaleByte, unsigned int tid)
{
    unsigned int nib = (tid & 1u) ? (b >> 4) : (b & 0xFu);
    // E2M1 codes 2..7 map directly to the biased exponent and top mantissa bit.
    // The two smaller magnitudes are 0 and 0.5. Insert the sign separately to preserve -0.
    unsigned int mag = nib & 7u;
    unsigned int bits = mag < 2u ? mag * 0x3f000000u : 0x3f000000u + (mag << 22);
    float w = __uint_as_float(bits | ((nib & 8u) << 28));
    float scale = exp2f((float)scaleByte - 127.0f);
    // Nonzero E2M1 magnitudes are 0.5 to 6. Apply the power of two first only when it
    // brings an extreme input toward the normal range, before x * w can overflow or underflow.
    float ax = fabsf(x);
    bool scaleFirst = (ax > 0x1p125f && scale < 1.0f) || (ax < 0x1p-125f && scale > 1.0f);
    float first = scaleFirst ? scale : w;
    float second = scaleFirst ? w : scale;
    return fmaf(x * first, second, acc);
}

extern "C" {

__global__ void mxfp4_linear_f32(
    float* __restrict__ output,            // [n, rows]
    const float* __restrict__ input,       // [n, cols]
    const unsigned char* __restrict__ packed,  // [rows, cols / 2]
    const unsigned char* __restrict__ scales,  // [rows, cols / 32]
    unsigned int n,
    unsigned int rows,
    unsigned int cols)
{
    __shared__ float partial[MXFP4_LINEAR_THREADS];
    unsigned int o = blockIdx.x;
    if (o >= rows) return;
    unsigned int tid = threadIdx.x;
    const unsigned char* packedRow = packed + (size_t)o * (cols / 2u);
    const unsigned char* scaleRow = scales + (size_t)o * (cols / 32u);
    constexpr unsigned int steps = 8;
    constexpr unsigned int tile = steps * MXFP4_LINEAR_THREADS;
    unsigned int full = cols - cols % tile;
    for (unsigned int r = 0; r < n; r++)
    {
        const float* row = input + (size_t)r * cols;
        float acc = 0.0f;
        // Group full tiles so independent loads can overlap without a bounds branch between terms.
        // One accumulator per lane preserves the original column order, including the tail.
        for (unsigned int start = 0; start < full; start += tile)
        {
            const float* x = row + start + tid;
            const unsigned char* bytes = packedRow + start / 2u + tid / 2u;
            const unsigned char* factors = scaleRow + start / 32u + tid / 32u;
            #pragma unroll
            for (unsigned int i = 0; i < steps; i++)
            {
                unsigned int offset = i * MXFP4_LINEAR_THREADS;
                acc = mxfp4_step(acc, x[offset], bytes[offset / 2u], factors[offset / 32u], tid);
            }
        }
        for (unsigned int c = full + tid; c < cols; c += MXFP4_LINEAR_THREADS)
            acc = mxfp4_step(acc, row[c], packedRow[c / 2u], scaleRow[c / 32u], tid);
        partial[tid] = acc;
        __syncthreads();
        for (unsigned int s = MXFP4_LINEAR_THREADS / 2; s > 32; s >>= 1)
        {
            if (tid < s) partial[tid] += partial[tid + s];
            __syncthreads();
        }
        // Continue the same reduction tree in warp zero. The final block barrier protects
        // its shared reads from threads starting the next input row.
        if (tid < 32)
        {
            float sum = partial[tid] + partial[tid + 32];
            for (int offset = 16; offset > 0; offset >>= 1)
                sum += __shfl_down_sync(0xffffffffu, sum, offset);
            if (tid == 0) output[(size_t)r * rows + o] = sum;
        }
        __syncthreads();
    }
}

}  // extern "C"
