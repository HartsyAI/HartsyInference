#!/usr/bin/env bash
# The LLM decode kernels. Kernel lists only — the build itself is ../build_common.sh.
set -euo pipefail
THIS_DIR="$(cd "$(dirname "$0")" && pwd)"

KERNELS=(
    "lm_f32"
    "lm_history_f32"
    "lm_embed_gather"
    "flash_attn_f32"
    "flash_attn_f32_split"
    "relative_prefill_f32"
    "flash_attn_causal_f16"
    "flash_attn_decode_gqa"
    "flash_attn_decode_gqa_paged"
    "flash_attn_decode_lengths"
    "flash_attn_decode_merge"
    "flash_attn_paged_prefill_f16"
    "kv_scatter_f16"
    "lm_sample_topk"
    "lm_norm_q8_fast"
    "lm_decode_fused"
    "mul_mat_vec_q4k_f32"
    "mul_mat_vec_q6k_f32"
    "mul_mat_vec_q8_0_f32"
    "mul_mat_vec_q5_0_f32"
    "mul_mat_vec_q4_0_f32"
    "mul_mat_vec_q5k_f32"
    "mul_mat_vec_q2k_f32"
    "mul_mat_vec_q3k_f32"
    "mul_mat_vec_f16_bf16_f32"
    "lm_attn_mask"
    "lm_topk_f32"
    "quantize_activation_q8_1_f32"
    "mul_mat_vec_q4k_q8_1"
    "mul_mat_vec_q8_0_q8_1"
    "mul_mat_vec_q6k_q8_1"
    "mul_mat_vec_q4_0_q8_1"
    "mul_mat_vec_q5_0_q8_1"
    "mul_mat_vec_q5k_q8_1"
    "mul_mat_vec_q2k_q8_1"
    "mul_mat_vec_q3k_q8_1"
    "ssm_prefill_f32"
    "ssm_decode_step_f32"
    "ngram_step_f32"
    "indexer_step_f32"
    "ssm_channel_decay_prefill_f32"
    "ssm_selective_scan_f32"
    "mxfp4_linear_f32"
)
# m16n8k16 F16 MMA and cp.async: no Turing build. Turing takes the flash_attn_f32 rows.
# MXFP4 and channel-decay ship only an sm_80 baseline pending Turing validation.
SM80_ONLY=("flash_attn_causal_f16" "flash_attn_paged_prefill_f16" "ssm_channel_decay_prefill_f32" "mxfp4_linear_f32")
# Shipped as CUDA 13.0.88 nvcc output, which the decode timings were taken on; nvrtc emits different PTX for these.
NVCC_BUILT=(
    "relative_prefill_f32"
    "lm_f32"
    "flash_attn_causal_f16"
    "flash_attn_decode_gqa"
    "lm_norm_q8_fast"
    "lm_decode_fused"
    "lm_topk_f32"
    "mul_mat_vec_q4k_q8_1"
    "mul_mat_vec_q6k_q8_1"
    "mul_mat_vec_q5_0_q8_1"
    "mul_mat_vec_q2k_q8_1"
    "mul_mat_vec_q3k_q8_1"
)

# shellcheck source=../build_common.sh
. "${THIS_DIR}/../build_common.sh"
build_all "$@"
