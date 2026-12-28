#!/usr/bin/env bash
# Keep one forward-compatible module per operation. Only MMA needs Ampere.
set -euo pipefail
THIS_DIR="$(cd "$(dirname "$0")" && pwd)"

KERNELS_SM75=(
    broadcast_add_bf16 broadcast_add_f16 broadcast_add_f32
    cast_bf16_f32 cast_f32_f16
    elementwise_bf16 elementwise_f16 elementwise_f32
    groupnorm_bf16 groupnorm_f16 groupnorm_f32
    groupnorm_silu_bf16 groupnorm_silu_f16 groupnorm_silu_f32
    layernorm_bf16 layernorm_f16 layernorm_f32
    softmax_f16 softmax_f32
    spatial_bf16 spatial_f16 spatial_f32
    transpose_f16 transpose_f32
)
KERNELS_SM80=(hgemm_mma_sm80)
NVCC_BUILT=("${KERNELS_SM75[@]}" "${KERNELS_SM80[@]}")

# shellcheck source=../build_common.sh
. "${THIS_DIR}/../build_common.sh"
build_all "$@"
