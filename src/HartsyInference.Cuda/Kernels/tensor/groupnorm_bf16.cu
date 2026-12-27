#include "scalar.cuh"

typedef BF16 Scalar;
#define ENTRY(op) op##_bf16
#define WITH_SILU false
#include "groupnorm.cuh"
