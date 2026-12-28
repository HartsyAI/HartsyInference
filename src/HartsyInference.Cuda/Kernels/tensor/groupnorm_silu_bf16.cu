#include "scalar.cuh"

typedef BF16 Scalar;
#define ENTRY(op) op##_silu_bf16
#define WITH_SILU true
#include "groupnorm.cuh"
