#!/usr/bin/env bash
# Rebuild int8_attn_v2 from a committed revision. Compare to an explicit stage when supplied.
# Usage: tools/nvcc-container/build_nvcc_kernels.sh [--ref REV] [--stage /path/to/stage]
set -euo pipefail

REF=HEAD
STAGE=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --ref)     [[ $# -ge 2 ]] || { echo "--ref needs a revision" >&2; exit 2; }; REF="$2"; shift 2 ;;
        --stage)   STAGE="${2:?--stage needs a path}"; shift 2 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

if ! command -v docker >/dev/null 2>&1; then echo "ERROR: Docker is not installed (or not on PATH); this tool builds in a Linux container." >&2; exit 1; fi
if ! docker info >/dev/null 2>&1; then echo "ERROR: the Docker daemon is not running; start Docker Desktop (or the docker service) and retry." >&2; exit 1; fi

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(git -C "$HERE" rev-parse --show-toplevel)"
IMAGE="${NVCC_CONTAINER_IMAGE:-python:3.12}"
VOLUME="${NVCC_CONTAINER_VOLUME:-hartsy-cuda-tools-13.0.88}"

ATT_REL=src/HartsyInference.Cuda/Kernels/attention
FILES=(int8_attn_v2.ptx int8_attn_v2.sm89.ptx)

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
git -C "$REPO" -c core.autocrlf=false archive "$REF" src/HartsyInference.Cuda | tar -x -C "$WORK"
tr -d "\r" < "$HERE/in_container.sh" > "$WORK/in_container.sh"

# MSYS_NO_PATHCONV stops Git Bash on Windows rewriting the container paths; docker needs the mount source as a native path.
MOUNT="$WORK"
if command -v cygpath >/dev/null 2>&1; then MOUNT="$(cygpath -m "$WORK")"; fi
START=$SECONDS
MSYS_NO_PATHCONV=1 docker run --rm -v "${MOUNT}:/work" -v "${VOLUME}:/opt/cuda-tools" "$IMAGE" bash /work/in_container.sh
echo "[host] container build took $((SECONDS - START)) s"

rc=0
for f in "${FILES[@]}"; do
    built="$WORK/$ATT_REL/$f"
    if [[ -z "$STAGE" ]]; then sha256sum "$built"; continue; fi
    shipped="$STAGE/Ptx/$f"
    [[ -f "$shipped" ]] || { echo "Missing $shipped" >&2; exit 1; }
    if cmp -s "$built" "$shipped"; then
        echo "IDENTICAL  $f  $(sha256sum "$built" | cut -d" " -f1)"
    else
        echo "DIFFERENT  $f  built $(sha256sum "$built" | cut -d" " -f1)  shipped $(sha256sum "$shipped" | cut -d" " -f1)"
        diff "$shipped" "$built" | head -20 || true
        rc=1
    fi
done
exit $rc
