// Shared Q5K weight helpers for dense and expert-indexed Q8_1 projections.
#pragma once

#include <cuda_fp16.h>

#define SUPER_ELEMS 256
#define SUPER_BYTES 176
#define SUB_ELEMS 32

#include "k_scale_min.cuh"
