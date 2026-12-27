#include "scalar.cuh"

typedef F16 Scalar;
#define ENTRY(op) op##_silu_f16
#define WITH_SILU true
#include "groupnorm.cuh"
