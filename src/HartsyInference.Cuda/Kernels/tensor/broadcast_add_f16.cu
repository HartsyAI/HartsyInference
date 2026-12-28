#include "scalar.cuh"

typedef F16 Scalar;
#define ENTRY(op) op##_f16
#include "broadcast_add.cuh"
