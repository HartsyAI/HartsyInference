#include "scalar.cuh"

typedef F32 Scalar;
#define ENTRY(op) op##_silu_f32
#define WITH_SILU true
#include "groupnorm.cuh"
