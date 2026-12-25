// groupnorm: per-(batch, group) GroupNorm with scale + bias.
//   y = (x - mean) * rsqrt(var + eps) * weight[c] + bias[c]
//
// One workgroup per (batch * group). Mean / variance accumulated in fp32 with
// subgroupAdd + cross-subgroup shared-memory reduction. Inputs in NCHW layout.
//
// Bindings: 0=x (in), 1=weight (per-channel, fp32), 2=bias (per-channel, fp32), 3=y (out)
#version 460
#extension GL_GOOGLE_include_directive : require
#extension GL_KHR_shader_subgroup_basic      : require
#extension GL_KHR_shader_subgroup_arithmetic : require

#ifndef USE_FP16
#define USE_FP16 0
#endif

#if USE_FP16 == 1
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_16bit_storage : require
#define DTYPE float16_t
#define TO_F32(x) float(x)
#define FROM_F32(x) float16_t(x)
#else
#define DTYPE float
#define TO_F32(x) (x)
#define FROM_F32(x) (x)
#endif

layout(local_size_x_id = 0) in;

layout(set = 0, binding = 0) readonly  buffer X_ { DTYPE x[]; };
layout(set = 0, binding = 1) readonly  buffer W_ { float weight[]; };
layout(set = 0, binding = 2) readonly  buffer B_ { float bias[]; };
layout(set = 0, binding = 3) writeonly buffer Y_ { DTYPE y[]; };

layout(push_constant) uniform Push {
    uint N;        // batch
    uint C;        // total channels
    uint H;        // spatial height
    uint W;        // spatial width
    uint groups;   // number of GN groups
    float eps;
} pc;

#include "norm_moments.glsl"

void main() {
    uint nGroup    = gl_WorkGroupID.x;
    uint b         = nGroup / pc.groups;
    uint g         = nGroup % pc.groups;
    uint cPerGroup = pc.C / pc.groups;
    uint groupSize = cPerGroup * pc.H * pc.W;
    uint baseOff   = (b * pc.C + g * cPerGroup) * pc.H * pc.W;

    float origin = normOrigin(baseOff, groupSize);
    for (uint i = gl_LocalInvocationIndex; i < groupSize; i += gl_WorkGroupSize.x) {
        uint cIdx = (i / (pc.H * pc.W)) + g * cPerGroup;
        float v = normalizeValue(TO_F32(x[baseOff + i]), origin);
        v = v * weight[cIdx] + bias[cIdx];
        y[baseOff + i] = FROM_F32(v);
    }
}
