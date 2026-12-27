#include "scalar.cuh"

typedef F16 Scalar;
#define ENTRY(op) op##_f16
#define WITH_SILU false
#include "groupnorm.cuh"
