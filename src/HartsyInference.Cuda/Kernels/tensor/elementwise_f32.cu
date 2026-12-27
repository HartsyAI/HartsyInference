#include "scalar.cuh"

typedef F32 Scalar;
#define ENTRY(op) op##_f32
#include "elementwise.cuh"
