#!/usr/bin/env bash
# Runs INSIDE the container that build_nvcc_kernels.sh starts: installs the pinned CUDA 13.0.88 toolchain with pip into
# /opt/cuda-tools (a docker volume, so the download happens once), then runs the repo's own attention build.sh.
# Expects the exported source tree at /work (src/HartsyInference.Cuda/...). Output: /work/.../attention/int8_attn_v2*.ptx
set -euo pipefail

TOOLS=/opt/cuda-tools
STAMP="${TOOLS}/.installed-13.0.88"
if [[ ! -f "$STAMP" ]]; then
    echo "[container] installing the pinned CUDA 13.0.88 toolchain with pip (first run only)"
    # --no-deps on purpose: nvvm decides the PTX ISA (13.3 emits .version 9.3, which the fleet driver refuses to JIT), so every
    # piece is pinned and none may float. The runtime, cccl and crt wheels only supply the headers (cuda_fp16.h, mma.h, crt/host_config.h).
    pip install --no-cache-dir --no-deps --target "$TOOLS" \
        "nvidia-cuda-nvcc==13.0.88" "nvidia-nvvm==13.0.88" \
        "nvidia-cuda-runtime==13.0.88" "nvidia-cuda-cccl==13.0.85" "nvidia-cuda-crt==13.0.88"
    touch "$STAMP"
fi

CU13="${TOOLS}/nvidia/cu13"
export HARTSY_NVCC="${CU13}/bin/nvcc"
export CUDA_INC="${CU13}/include"
export PATH="${CU13}/bin:${PATH}"
"$HARTSY_NVCC" --version
# build_common.sh reports a wrong release as UNVERIFIED and still exits 0, so the gate is here.
"$HARTSY_NVCC" --version | grep -qF "release 13.0, V13.0.88" || { echo "ERROR: nvcc is not release 13.0, V13.0.88" >&2; exit 1; }
command -v gcc >/dev/null || { echo "ERROR: no host compiler in the image (nvcc -ptx preprocesses with gcc)" >&2; exit 1; }

KDIR=/work/src/HartsyInference.Cuda/Kernels/attention
cd "$KDIR"
rm -f int8_attn_v2.ptx int8_attn_v2.sm89.ptx
# --arch sm_89 also builds the sm_80 baseline first (build_all), so one call yields both files.
./build.sh --arch sm_89 --no-install int8_attn_v2
for f in int8_attn_v2.ptx int8_attn_v2.sm89.ptx; do
    [[ -s "$f" ]] || { echo "ERROR: $f was not produced (UNVERIFIED above?)" >&2; exit 1; }
done
ls -l int8_attn_v2.ptx int8_attn_v2.sm89.ptx
