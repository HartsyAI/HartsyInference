#!/usr/bin/env bash
# GGUF dequant, W8A8, ConvRot, the fp8 and block-scaled activation quantizers, the int8 mma GEMM, the DeepSeek-V4.1 recipe (MXFP4/FP8 block E8M0) plus NVFP4-ModelOpt and MLX affine BF16 unpack. GGUF dequant and W8A8 keep SM 7.5 (Turing): CUDA 13 dropped Volta, so sm_70 is rejected outright and the floor moved from V100 to the RTX 20xx generation. Kernel lists only — the build itself is ../build_common.sh.
set -euo pipefail
THIS_DIR="$(cd "$(dirname "$0")" && pwd)"

KERNELS_SM75=(
    "cast_f8e4m3_f16"
    "dequant_q8_0_to_f16"
    "dequant_q4_0_to_f16"
    "dequant_q5_0_to_f16"
    "dequant_q2_k_to_f16"
    "dequant_q3_k_to_f16"
    "dequant_q4_k_to_f16"
    "dequant_q5_k_to_f16"
    "dequant_q6_k_to_f16"
    "dequant_gguf_to_bf16"
    "dequant_iq4_xs_to_f16"
    "dequant_iq4_nl_to_f16"
    "dequant_iq2_xxs_to_f16"
    "dequant_iq2_xs_to_f16"
    "dequant_iq2_s_to_f16"
    "dequant_iq3_xxs_to_f16"
    "dequant_iq3_s_to_f16"
    "dequant_iq1_s_to_f16"
    "dequant_iq1_m_to_f16"
    "dequant_nvfp4_to_f16"
    "dequant_nvfp4_gguf_to_f16"
    "dequant_mxfp8_to_f16"
    "dequant_int8_to_bf16"
    "w8a8"
    "convrot"
    "fp8_block_linear"
)
KERNELS_SM80=(
    "fp8_quant"
    "block_quant"
    "int8_mma_gemm"   # cp.async + mma.m16n8k32.s8 are Ampere+
    "dequant_recipe_to_bf16"
)
# Carries arch-conditional device code (the e2m1 cvt on sm_100a/sm_120a); --arch builds its suffixed variant.
RELEASE_ARCH=120a
ARCH_VARIANTS=("block_quant")

# shellcheck source=../build_common.sh
. "${THIS_DIR}/../build_common.sh"
build_all "$@"
