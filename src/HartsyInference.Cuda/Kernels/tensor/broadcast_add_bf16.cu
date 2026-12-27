#include "scalar.cuh"

typedef BF16 Scalar;
#define ENTRY(op) op##_bf16
#include "broadcast_add.cuh"
