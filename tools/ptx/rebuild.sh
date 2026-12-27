#!/usr/bin/env bash
# Linux x86-64. No GPU or preinstalled CUDA toolkit is needed.
set -euo pipefail
stage="${1:?usage: bash tools/ptx/rebuild.sh NEW_STAGE_DIRECTORY}"
here="$(cd "$(dirname "$0")" && pwd)"
tools="$(mktemp -d)"
trap 'rm -rf -- "$tools"' EXIT
python3 -m pip install --no-deps --require-hashes --only-binary=:all: --target "$tools" -r "$here/requirements.txt"
export HARTSY_NVCC="$tools/nvidia/cu13/bin/nvcc"
export CUDA_LIB="$tools/nvidia/cu13/lib"
export CUDA_INC="$tools/nvidia/cu13/include"
python3 "$here/ptx.py" stage "$stage" --rebuild
