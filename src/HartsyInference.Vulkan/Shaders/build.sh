#!/usr/bin/env bash
# HartsyInference Vulkan / SPIR-V kernel build.
# Compiles every *.comp.glsl in this dir (src/HartsyInference.Vulkan/Shaders) to ../Spirv/*.spv
# using glslangValidator. Each output is also validated via spirv-val.
#
# Per [SPIRV_COMPUTE_SHADERS.md], we target Vulkan 1.3 with GL_KHR_shader_subgroup_*
# and explicit FP16 types.
# Run with --check to compile and validate the packaged set in an empty directory.
#
# Specialized variants are produced via -DUSE_FP16=1 / -DUSE_FP16=0 so a single
# .comp.glsl file emits both <name>_f32.spv and <name>_f16.spv.

set -euo pipefail
cd "$(dirname "$0")"

GLSLANG="${GLSLANG:-glslangValidator}"
SPIRVVAL="${SPIRVVAL:-spirv-val}"
TARGET="${TARGET:-vulkan1.3}"
OUT="${OUT:-../Spirv}"
SRC="."

if ! command -v "$GLSLANG" >/dev/null; then
    echo "error: glslangValidator not found in PATH (set GLSLANG env to override)" >&2
    echo "       on Debian/Ubuntu/Mint: sudo apt install glslang-tools spirv-tools" >&2
    echo "       or install the LunarG Vulkan SDK: https://vulkan.lunarg.com/" >&2
    exit 127
fi

if [[ "${1:-}" == "--check" ]]; then
    if ! command -v "$SPIRVVAL" >/dev/null; then
        echo "error: --check requires spirv-val" >&2
        exit 127
    fi
    OUT=$(mktemp -d)
    trap 'rm -f -- "$OUT"/*.spv; rmdir -- "$OUT"' EXIT
else
    mkdir -p "$OUT"
fi

# Kernels this run could not build. Collected rather than fatal; see compile_one.
FAILED=()

compile_one() {
    # Args: <basename> <define-flags...> -- <output-suffix>
    local base="$1"; shift
    local defs=()
    while [[ "$#" -gt 0 && "$1" != "--" ]]; do defs+=("$1"); shift; done
    shift   # consume --
    local suffix="$1"

    local src="$SRC/${base}.comp.glsl"
    local dst="$OUT/${base}${suffix}.spv"

    if [[ ! -f "$src" ]]; then
        FAILED+=("$base$suffix (missing source)")
        echo "  skip $base${suffix}.spv  (missing $src)"
        return
    fi

    # Not fatal on its own. `set -e` used to abort the whole run on the first kernel a given glslang could
    # not build, and every kernel listed after it was then silently left stale -- the script printed no error
    # naming them and exited as if it had done its job. Ubuntu's packaged glslang cannot build matmul_int8
    # (no GL_EXT_integer_dot_product), which sits partway down the list, so on an ordinary dev box the last
    # five kernels had not been rebuilt by this script in a long time. Failures are collected and reported at
    # the end instead, and the exit status still says the run was incomplete.
    if ! "$GLSLANG" --target-env "$TARGET" -S comp -V --quiet "${defs[@]}" -o "$dst" "$src"; then
        FAILED+=("${base}${suffix}")
        return
    fi

    if command -v "$SPIRVVAL" >/dev/null && ! "$SPIRVVAL" "$dst"; then
        FAILED+=("${base}${suffix} (spirv-val)")
        return
    fi

    local sz
    sz=$(stat -c%s "$dst" 2>/dev/null || stat -f%z "$dst")
    printf "  %s/%-40s  %5d bytes\n" "$OUT" "${base}${suffix}.spv" "$sz"
}

# Kernels with FP32 + FP16 variants
DTYPE_KERNELS=(
    elementwise
    transpose
    permute_0213
    broadcast_add
    groupnorm
    groupnorm_silu
    layernorm
    qkv_split_norm
    qkv_split_norm_head_major
    prelu
    rmsnorm
    softmax
    im2col
    col2bias_add
    upsample_nearest2d
    matmul_tiled
    mask_add
    maxpool2d
    depthwise_conv2d
    conv1d
    conv_transpose1d
    snake
    slice_last_dim
    kv_cache_append
    sdpa_flash
    gated_residual_last_dim
    accumulate_strided
    rotary
    norm_modulate_flat
    glu
    group_scale
    slice_rows
    fp8_absmax
    quant_e4m3
)

SINGLE_KERNELS=(
    chw_f32_to_hwc_u8
    affine_mix
    quant_int8_rowwise
    rounded_ops_probe
    int8_attn_quant_rows
    int8_attn_key_mean
    int8_attn_value_scales
    int8_attn_quant_values
    int8_attn_query_mean_dot
    fma_rn_probe
    exp2_fixed_probe
    int8_attn_u8_tile
    int8_attn_u8_drain
    dequant_recipe_bf16
    gated_residual_row_indexed
    guided_euler
    mxfp4_linear
    chunk_activate
    oklab_clip_gamut
    cast_f32_f16
    cast_f32_f16_sat
    cast_f16_f32
    cast_f8e4m3_f16
    cast_bf16_f32
    cast_f32_bf16
    matmul_coopmat
    matmul_coopmat_partial_m
    matmul_coopmat2
    sdpa_flash_cm2
    matmul_int8
    matmul_fp8_coopmat
    matmul_fp8_coopmat2
    dequant_q4_0
    dequant_q5_0
    dequant_q8_0
    dequant_q2_k
    dequant_q3_k
    dequant_q4_k
    dequant_q5_k
    dequant_q6_k
    dequant_iq4_xs
    embed_gather_decode
    embed_gather_quant_q8_0
    embed_gather_quant_q5_0
    embed_gather_quant_q4_k
    embed_gather_quant_q6_k
    argmax_lastdim
    history_append
    repetition_penalty
    kv_cache_append_dev
    softplus
    moe_route
    moe_build_dispatch
    moe_combine
    moe_combine_slots
    moe_combine_pairs
    moe_gather_rows_f16
    moe_act_mul_f16
    hc_split_sinkhorn
    hc_pre_mix
    hc_post_mix
    sparse_latent_attention
    indexer_scores
    act_quant_dequant
    hadamard
    fp8_block_linear
    sparse_topk
    merge_window_topk
    build_window_indices
    ssm_conv_split_prefill
    ssm_l2norm_rows
    ssm_conv_history_update
    ssm_delta_prefill
    ssm_channel_decay_prefill
    ssm_gated_norm_prefill
    ssm_selective_scan
    conv_transpose2d
)

for k in "${DTYPE_KERNELS[@]}"; do
    compile_one "$k" -DUSE_FP16=0 -- "_f32"
    compile_one "$k" -DUSE_FP16=1 -- "_f16"
done

for k in "${SINGLE_KERNELS[@]}"; do
    compile_one "$k" -- ""
done

# F32-only kernel. The backend asks for it with the _f32 suffix it uses for every dtype variant.
compile_one "adain1d" -- "_f32"
compile_one "norm_modulate_channel" -- "_f32"

# Generic strided copy and pad: one module per word width (IBackend.CopyStrided / Pad; docs/BACKEND_OPS.md).
for k in copy_strided pad_strided; do
    compile_one "$k" -DWIDTH=2 -- "_u16"
    compile_one "$k" -DWIDTH=4 -- "_u32"
    compile_one "$k" -DWIDTH=8 -- "_u64"
done

# gemv_quant: the fused dequantizing decode GEMV, one module per GGUF block format (QTYPE selects the block decoder).
compile_one "gemv_quant" -DQTYPE=0 -- "_q8_0"
compile_one "gemv_quant" -DQTYPE=1 -- "_q4_k"
compile_one "gemv_quant" -DQTYPE=2 -- "_q6_k"
compile_one "gemv_quant" -DQTYPE=3 -- "_q4_0"
compile_one "gemv_quant" -DQTYPE=4 -- "_q5_0"
compile_one "gemv_quant" -DQTYPE=5 -- "_q5_k"
compile_one "gemv_quant" -DQTYPE=6 -- "_f32"

# MoE expert-indexed GEMVs (decode): gate/up with the activation fused, and down. Same QTYPE numbering and the same shared
# per-unit decoder (gemv_quant_unit.glsl); gate/up and down are separate modules because their types may differ in one layer.
for moe_kernel in moe_expert_gate_up moe_expert_down; do
    compile_one "$moe_kernel" -DQTYPE=0 -- "_q8_0"
    compile_one "$moe_kernel" -DQTYPE=1 -- "_q4_k"
    compile_one "$moe_kernel" -DQTYPE=2 -- "_q6_k"
    compile_one "$moe_kernel" -DQTYPE=3 -- "_q4_0"
    compile_one "$moe_kernel" -DQTYPE=4 -- "_q5_0"
    compile_one "$moe_kernel" -DQTYPE=5 -- "_q5_k"
done

# norm_modulate_rows: input and output dtypes are independent (an F32 residual stream feeding an F16 branch), so the
# variants are named <in>[_<out>]: _f32, _f16, and _f32_f16 / _f16_f32 for the mixed pairs.
compile_one "norm_modulate_rows" -DIN_FP16=0 -DOUT_FP16=0 -- "_f32"
compile_one "norm_modulate_rows" -DIN_FP16=1 -DOUT_FP16=1 -- "_f16"
compile_one "norm_modulate_rows" -DIN_FP16=0 -DOUT_FP16=1 -- "_f32_f16"
compile_one "norm_modulate_rows" -DIN_FP16=1 -DOUT_FP16=0 -- "_f16_f32"

# group_scale with F16 gates over an F16 activation (an F16 head gate's logits); the F32-gate build is the DTYPE_KERNELS entry above.
compile_one "group_scale" -DUSE_FP16=1 -DGATE_FP16=1 -- "_f16_f16"

# kv_cache_append with F32 rows into an F16 cache (FixedKvCache appends projection rows as they come out); SRC_F32 changes
# the source binding's type, so it is its own module.
compile_one "kv_cache_append" -DUSE_FP16=1 -DSRC_F32=1 -- "_f32_f16"

# sdpa_flash_cm2 with an F32 additive mask; HAS_MASK adds a binding, so it is its own module.
compile_one "sdpa_flash_cm2" -DHAS_MASK=1 -- "_mask"

# sdpa_flash_cm2 with the causal and sliding-window mask computed in the shader from qOffset and window; CAUSAL adds
# the two push constants and the mask expression, and binds no mask buffer, so it is its own module.
compile_one "sdpa_flash_cm2" -DCAUSAL=1 -- "_causal"

# snake-beta (BigVGAN-v2): USE_BETA gates a #if-compiled binding, not a spec constant, so it
# needs its own SPIR-V module distinct from the vanilla-snake build above.
compile_one "snake" -DUSE_FP16=0 -DUSE_BETA=1 -- "_beta_f32"
compile_one "snake" -DUSE_FP16=1 -DUSE_BETA=1 -- "_beta_f16"

# sdpa_flash with an optional additive mask: HAS_MASK gates a #if-compiled binding (like USE_BETA
# above), so the masked variant needs its own SPIR-V module too.
compile_one "sdpa_flash" -DUSE_FP16=0 -DHAS_MASK=1 -- "_mask_f32"
compile_one "sdpa_flash" -DUSE_FP16=1 -DHAS_MASK=1 -- "_mask_f16"

# embed_gather_decode: TABLE_DTYPE selects the table format (the F32 build is the SINGLE_KERNELS entry above). The F16 and
# BF16 variants read a narrow table as 32-bit words; the output is F32 in every variant.
compile_one "embed_gather_decode" -DTABLE_DTYPE=1 -- "_f16"
compile_one "embed_gather_decode" -DTABLE_DTYPE=2 -- "_bf16"

# sdpa_flash device-position variant (FlashAttentionDev): HAS_DEVICE_POS reads skv/qOffset from a device
# buffer instead of push constants. Mutually exclusive with HAS_MASK (FlashAttentionDev has no mask param).
# F32-only (decode-graph state is F32).
compile_one "sdpa_flash" -DUSE_FP16=0 -DHAS_DEVICE_POS=1 -- "_dev_f32"

# Flash-decoding for one query row (FlashAttention / FlashAttentionDev with query length 1): pass 1 splits the key
# range across workgroups, pass 2 merges the live splits. HAS_DEVICE_POS reads kvLen/qOffset from the device position
# buffer (graph decode) instead of push constants. F32-only; the scalar sdpa_flash path keeps every other shape.
compile_one "sdpa_flash_decode_split" -DHAS_DEVICE_POS=0 -- ""
compile_one "sdpa_flash_decode_split" -DHAS_DEVICE_POS=1 -- "_dev"
compile_one "sdpa_flash_decode_combine" -DHAS_DEVICE_POS=0 -- ""
compile_one "sdpa_flash_decode_combine" -DHAS_DEVICE_POS=1 -- "_dev"
compile_one "sdpa_flash_decode_lengths_split" -- ""
compile_one "sdpa_flash_decode_lengths_combine" -- ""
compile_one "sdpa_decode_merge" -- ""
compile_one "sol_attn_summaries" -- ""
compile_one "sol_attn_key_stats" -- ""
compile_one "sol_attn_pooled" -- ""
compile_one "sol_attn_route" -- ""
compile_one "sol_attn_attend" -- ""
compile_one "sol_attn_coarse_logits" -- ""
compile_one "sol_attn_coarse" -- ""

# 3D block-sparse attention. The means and the attention read F32 or BF16; the attention also writes either.
compile_one "block_sparse_means" -DOPERAND_BF16=0 -- "_f32"
compile_one "block_sparse_means" -DOPERAND_BF16=1 -- "_bf16"
compile_one "block_sparse_select" -- ""
compile_one "block_sparse_attend" -DOPERAND_BF16=0 -DOUTPUT_BF16=0 -- "_f32"
compile_one "block_sparse_attend" -DOPERAND_BF16=0 -DOUTPUT_BF16=1 -- "_f32_to_bf16"
compile_one "block_sparse_attend" -DOPERAND_BF16=1 -DOUTPUT_BF16=0 -- "_bf16_to_f32"
compile_one "block_sparse_attend" -DOPERAND_BF16=1 -DOUTPUT_BF16=1 -- "_bf16"

# sdpa_flash_wide: F32 unmasked FlashAttention with sinks or a soft-cap and head dims up to 1024 (AttentionFlashLowering).
compile_one "sdpa_flash_wide" -- ""

# Query-tiled F32 flash attention (numerics.vkTiledAttention=auto): one module per head-dim bucket (MAX_D 64, 128, 256), and a
# bias build of each. BR query rows, TK key rows and NT threads per workgroup (NT defaults to 64); VulkanBackend.FlashTiled.cs
# mirrors the tile sizes and thread counts.
compile_one "sdpa_flash_tiled" -DMAX_D=64 -DBR=16 -DTK=32 -DHAS_MASK=0 -- "_d64"
compile_one "sdpa_flash_tiled" -DMAX_D=64 -DBR=16 -DTK=32 -DHAS_MASK=1 -- "_d64_bias"
compile_one "sdpa_flash_tiled" -DMAX_D=128 -DBR=32 -DTK=16 -DNT=256 -DHAS_MASK=0 -- "_d128"
compile_one "sdpa_flash_tiled" -DMAX_D=128 -DBR=32 -DTK=16 -DNT=256 -DHAS_MASK=1 -- "_d128_bias"
compile_one "sdpa_flash_tiled" -DMAX_D=256 -DBR=8 -DTK=16 -DLR=4 -DHAS_MASK=0 -- "_d256"
compile_one "sdpa_flash_tiled" -DMAX_D=256 -DBR=8 -DTK=16 -DLR=4 -DHAS_MASK=1 -- "_d256_bias"

if [[ "${#FAILED[@]}" -gt 0 ]]; then
    echo >&2
    echo "error: ${#FAILED[@]} kernel(s) did not build with $GLSLANG:" >&2
    for f in "${FAILED[@]}"; do echo "         $f" >&2; done
    echo "       Every OTHER kernel above was rebuilt; these keep whatever is committed." >&2
    echo "       A glslang that lacks an extension a shader requires is the usual cause — the LunarG SDK" >&2
    echo "       builds all of them where a distribution package may not." >&2
    exit 1
fi

if [[ "${1:-}" == "--check" ]]; then
    # Compare filenames in both directions so a stale artifact cannot mask an omitted variant.
    diff -u <(cd ../Spirv && printf '%s\n' *.spv) <(cd "$OUT" && printf '%s\n' *.spv)
    echo "Rebuilt and validated every packaged shader."
else
    echo "Done. SPIR-V files in $(realpath "$OUT")"
fi
