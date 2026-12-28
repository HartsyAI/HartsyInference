#include "scalar.cuh"

typedef F32 Scalar;
#define ENTRY(op) op##_f32
#include "broadcast_add.cuh"
