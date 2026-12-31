// ConvRot activation rotation for ComfyUI's int8_tensorwise + convrot weights (comfy-kitchen
// tensor/int8_utils.py `_rotate_activation`). The quantizer stored W @ H^T, so the consumer owes the
// GEMM an x @ H, applied independently to each contiguous `group`-wide slice of the input dim.
//
// H = kron(h4, ..., h4) / sqrt(group) with h4 = [[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]], so the
// transform factors into log4(group) radix-4 stages and no matrix is ever materialized. Each stage is
// out[t] = (sum - 2*v[3-t]) / 2 over its 4 lanes — the 1/2 per stage accumulates to the 1/sqrt(group)
// normalization. Verified equal to comfy-kitchen's _build_hadamard to the last bit in float64.
//
// One block handles `groupsPerBlock` groups through shared memory; the butterflies of a stage touch
// disjoint slots, so only the stage boundaries need a barrier.

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include "block_scale.cuh"
#include "row_int8.cuh"

#define CONVROT_STAGE(SH, GROUP, QUARTER, WORK)                                        \
    for (unsigned int stride = 1; stride < (GROUP); stride <<= 2)                      \
    {                                                                                  \
        for (unsigned int t = threadIdx.x; t < (WORK); t += blockDim.x)                \
        {                                                                              \
            unsigned int gi = t / (QUARTER);                                           \
            unsigned int u = t - gi * (QUARTER);                                       \
            unsigned int lane = u % stride;                                            \
            unsigned int blk = (u / stride) * (stride << 2);                           \
            float* a = (SH) + gi * (GROUP) + blk + lane;                               \
            float v0 = a[0], v1 = a[stride], v2 = a[2 * stride], v3 = a[3 * stride];   \
            float s = v0 + v1 + v2 + v3;                                               \
            a[0] = 0.5f * (s - 2.0f * v3);                                             \
            a[stride] = 0.5f * (s - 2.0f * v2);                                        \
            a[2 * stride] = 0.5f * (s - 2.0f * v1);                                    \
            a[3 * stride] = 0.5f * (s - 2.0f * v0);                                    \
        }                                                                              \
        __syncthreads();                                                               \
    }

// One block decodes a 256-column rotation group. Expand low nibble first,
// round to the signed INT8 grid, rotate, then apply the full row scale.
extern "C" __global__ void convrot_w4a8_bf16(
    const unsigned char* packed, const unsigned char* relative, const float* channel,
    const float* codebook, __nv_bfloat16* output, unsigned int groupsPerRow)
{
    __shared__ float values[256];
    const unsigned int lane = threadIdx.x;
    const unsigned long long index = (unsigned long long)blockIdx.x * 256 + lane;
    const unsigned int code = (packed[index / 2] >> ((lane & 1) * 4)) & 15;
    const float scaled = codebook[code] * nvfp4_e4m3_decode(relative[index / 16]);
    values[lane] = isnan(scaled) ? 0.0f : fminf(127.0f, fmaxf(-127.0f, rintf(scaled)));
    __syncthreads();
    CONVROT_STAGE(values, 256, 64, 64)
    output[index] = __float2bfloat16_rn(values[lane] * channel[blockIdx.x / groupsPerRow]);
}

extern "C" __global__ void convrot_rotate_f16(
    const __half* __restrict__ x, __half* __restrict__ out,
    unsigned int group, unsigned int groupsPerBlock, unsigned long long totalGroups)
{
    extern __shared__ float sh[];
    unsigned int quarter = group >> 2;
    unsigned long long firstGroup = (unsigned long long)blockIdx.x * groupsPerBlock;
    if (firstGroup >= totalGroups) return;
    unsigned long long remaining = totalGroups - firstGroup;
    unsigned int localGroups = remaining < groupsPerBlock ? (unsigned int)remaining : groupsPerBlock;
    unsigned long long base = firstGroup * group;
    unsigned int total = localGroups * group;

    for (unsigned int i = threadIdx.x; i < total; i += blockDim.x) sh[i] = __half2float(x[base + i]);
    __syncthreads();
    CONVROT_STAGE(sh, group, quarter, localGroups * quarter)
    for (unsigned int i = threadIdx.x; i < total; i += blockDim.x) out[base + i] = __float2half(sh[i]);
}

extern "C" __global__ void convrot_rotate_f32(
    const float* __restrict__ x, float* __restrict__ out,
    unsigned int group, unsigned int groupsPerBlock, unsigned long long totalGroups)
{
    extern __shared__ float sh[];
    unsigned int quarter = group >> 2;
    unsigned long long firstGroup = (unsigned long long)blockIdx.x * groupsPerBlock;
    if (firstGroup >= totalGroups) return;
    unsigned long long remaining = totalGroups - firstGroup;
    unsigned int localGroups = remaining < groupsPerBlock ? (unsigned int)remaining : groupsPerBlock;
    unsigned long long base = firstGroup * group;
    unsigned int total = localGroups * group;

    for (unsigned int i = threadIdx.x; i < total; i += blockDim.x) sh[i] = x[base + i];
    __syncthreads();
    CONVROT_STAGE(sh, group, quarter, localGroups * quarter)
    for (unsigned int i = threadIdx.x; i < total; i += blockDim.x) out[base + i] = sh[i];
}

// Each 256-thread block owns one row. Every lane participates, including lanes
// without input, whose peak is zero. Only thread zero consumes the final peak.
__device__ __forceinline__ float convrot_warp_peak(float value)
{
    for (int delta = 16; delta > 0; delta >>= 1)
        value = fmaxf(value, __shfl_down_sync(0xffffffffu, value, delta));
    return value;
}

__device__ __forceinline__ float convrot_row_peak(float value, float* warpPeaks)
{
    const unsigned int lane = threadIdx.x & 31;
    const unsigned int warp = threadIdx.x >> 5;
    const float peak = convrot_warp_peak(value);
    if (lane == 0) warpPeaks[warp] = peak;
    __syncthreads();
    if (warp != 0) return 0.0f;
    return convrot_warp_peak(lane < 8 ? warpPeaks[lane] : 0.0f);
}

// ── Fused ConvRot + per-row int8 quantization ───────────────────────────────────────────────
// The split version cost 7 bytes per element (read x, write the rotated f16, read it back, write int8);
// staging the row in shared memory instead costs 3 (read x, write int8), because the per-row absmax the
// quantizer needs is computed off the SAME shared copy the quantize pass then reads. One block per row, so
// `group` must divide `cols`. Shared = cols floats + the reduction scratch, which caps the usable `cols`;
// the caller keeps the two-kernel path above for anything wider (see HasFusedConvRotQuant).
//
// Matches convrot_rotate_f16 -> w8a8_quant_rowwise_f16 exactly, INCLUDING the rounding: same radix-4
// stages, same amax/127 scale, same __float2int_rn + clamp to +/-127.
#define CONVROT_QUANT_BODY(LOADEXPR, ROUNDEXPR)                                               \
    extern __shared__ float sh[];                                                             \
    __shared__ float warpPeaks[8];                                                            \
    __shared__ RowInt8Scale rowFactors;                                                       \
    unsigned int row = blockIdx.x;                                                            \
    unsigned int tid = threadIdx.x;                                                           \
    signed char* qr = q + (unsigned long long)row * cols;                                     \
    for (unsigned int i = tid; i < cols; i += blockDim.x) sh[i] = (LOADEXPR);                 \
    __syncthreads();                                                                          \
    unsigned int quarter = group >> 2;                                                        \
    CONVROT_STAGE(sh, group, quarter, (cols / group) * quarter)                               \
    /* The split pair stored the rotated row as f16 before quantizing, so round through f16 here \
       too -- otherwise this kernel is MORE accurate than the path it replaces and silently      \
       changes output. Keeping it bit-identical makes this a pure traffic win. */                \
    for (unsigned int i = tid; i < cols; i += blockDim.x) sh[i] = (ROUNDEXPR);                   \
    __syncthreads();                                                                             \
    float m = 0.0f;                                                                           \
    for (unsigned int i = tid; i < cols; i += blockDim.x)                                     \
    { float a = fabsf(sh[i]); if (a > m) m = a; }                                             \
    const float peak = convrot_row_peak(m, warpPeaks);                                        \
    if (tid == 0)                                                                             \
    {                                                                                         \
        rowFactors = row_int8_scale(peak);                                                    \
        rowScale[row] = rowFactors.scale;                                                     \
    }                                                                                         \
    __syncthreads();                                                                          \
    const RowInt8Scale factors = rowFactors;                                                  \
    for (unsigned int i = tid; i < cols; i += blockDim.x)                                     \
    {                                                                                         \
        qr[i] = row_int8_code(sh[i], factors);                                                \
    }

extern "C" __global__ void convrot_quant_rowwise_f16(
    const __half* __restrict__ x, signed char* __restrict__ q,
    float* __restrict__ rowScale, unsigned int cols, unsigned int group)
{
    const __half* xr = x + (unsigned long long)blockIdx.x * cols;
    CONVROT_QUANT_BODY(__half2float(xr[i]), __half2float(__float2half(sh[i])))
}

// ── …with LTX-2's per-head output gate folded into the load ─────────────────
// The per-head group gate scales an attention output in place — a full read AND write of a [seq, heads*headDim]
// tensor (81.8 MB per call at LTX-2.5's video shape) whose only consumer is the to_out projection, which then
// reads the very same tensor again to quantize it. Applying the gate as this kernel loads deletes that pass
// outright.
//
// Bit-identical to the unfused pair by construction: the separate gate kernel STORED its result as f16, so the
// f16 round-trip is reproduced here, and the multiply keeps that kernel's `(x * 2) * sig` association rather
// than the algebraically equal `x * (2 * sig)`. Logits are f16 and per (row, head), so the block computes its
// row's `heads` sigmoids once into shared instead of once per element. headDim is passed as a shift because it
// is always a power of two here and a runtime integer divide in the inner loop is not.
#define LTX2_MAX_HEADS 128

extern "C" __global__ void convrot_quant_rowwise_gated_f16(
    const __half* __restrict__ x, signed char* __restrict__ q,
    float* __restrict__ rowScale, unsigned int cols, unsigned int group,
    const __half* __restrict__ logits, unsigned int heads, unsigned int headDimShift)
{
    __shared__ float sgate[LTX2_MAX_HEADS];
    for (unsigned int h = threadIdx.x; h < heads; h += blockDim.x)
    {
        float g = __half2float(logits[(unsigned long long)blockIdx.x * heads + h]);
        sgate[h] = (g >= 0.0f) ? (1.0f / (1.0f + expf(-g))) : (expf(g) / (1.0f + expf(g)));
    }
    __syncthreads();
    const __half* xr = x + (unsigned long long)blockIdx.x * cols;
    CONVROT_QUANT_BODY(__half2float(__float2half(__half2float(xr[i]) * 2.0f * sgate[i >> headDimShift])),
                       __half2float(__float2half(sh[i])))
}

extern "C" __global__ void convrot_quant_rowwise_f32(
    const float* __restrict__ x, signed char* __restrict__ q,
    float* __restrict__ rowScale, unsigned int cols, unsigned int group)
{
    const float* xr = x + (unsigned long long)blockIdx.x * cols;
    CONVROT_QUANT_BODY(xr[i], sh[i])
}

// ── Wide rows: stage the row as f16, not f32 ────────────────────────────────
// The body above holds the whole row as floats, which caps `cols` at 8192 (32 KB) and sent LTX-2.5's
// FFN-down activation (cols 16384) back to the 7-bytes/element rotate->quant pair. The rotated value is
// rounded through f16 anyway — that is what makes the fused kernel bit-identical to the pair — so the row
// can be STORED as f16 and only the radix-4 butterflies need float, and they are group-local. So a small
// float tile carries the rotation and the f16 row carries everything after it: 16384 cols costs
// cols*2 + tile*4 = 40 KB, inside the 48 KB no-opt-in ceiling.
//
// `tile` must be a multiple of `group` (the butterflies never cross a group) and the caller sizes shared as
// tile*4 + cols*2. Bit-identical to BOTH narrow paths: same stages, same f16 rounding, same amax/127.
extern "C" __global__ void convrot_quant_rowwise_wide_f16(
    const __half* __restrict__ x, signed char* __restrict__ q,
    float* __restrict__ rowScale, unsigned int cols, unsigned int group, unsigned int tile)
{
    extern __shared__ float smem[];
    float* scratch = smem;
    __half* row = (__half*)(smem + tile);
    __shared__ float warpPeaks[8];
    __shared__ RowInt8Scale rowFactors;
    unsigned int tid = threadIdx.x;
    const __half* xr = x + (unsigned long long)blockIdx.x * cols;
    signed char* qr = q + (unsigned long long)blockIdx.x * cols;
    unsigned int quarter = group >> 2;
    float m = 0.0f;
    for (unsigned int base = 0; base < cols; base += tile)
    {
        unsigned int n = (cols - base) < tile ? (cols - base) : tile;
        for (unsigned int i = tid; i < n; i += blockDim.x) scratch[i] = __half2float(xr[base + i]);
        __syncthreads();
        CONVROT_STAGE(scratch, group, quarter, (n / group) * quarter)
        for (unsigned int i = tid; i < n; i += blockDim.x)
        {
            __half h = __float2half(scratch[i]);
            row[base + i] = h;
            float a = fabsf(__half2float(h));
            if (a > m) m = a;
        }
        __syncthreads();
    }
    const float peak = convrot_row_peak(m, warpPeaks);
    if (tid == 0)
    {
        rowFactors = row_int8_scale(peak);
        rowScale[blockIdx.x] = rowFactors.scale;
    }
    __syncthreads();
    const RowInt8Scale factors = rowFactors;
    for (unsigned int i = tid; i < cols; i += blockDim.x)
    {
        qr[i] = row_int8_code(__half2float(row[i]), factors);
    }
}
