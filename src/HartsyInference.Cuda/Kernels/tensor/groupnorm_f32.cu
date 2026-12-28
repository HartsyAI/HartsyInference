#include "scalar.cuh"

typedef F32 Scalar;
#define ENTRY(op) op##_f32
#define WITH_SILU false
#include "groupnorm.cuh"
