#!/usr/bin/env bash
# Rebuilds the nvcc-built attention kernel int8_attn_v2 (sm_80 baseline and the sm_89 variant) in a Linux container with the
# pinned CUDA 13.0.88 toolchain, and compares the result with the PTX committed at the same revision. Needs Docker, no GPU.
#
#   tools/nvcc-container/build_nvcc_kernels.sh                 # build the committed HEAD, report byte-identical or not
#   tools/nvcc-container/build_nvcc_kernels.sh --ref <rev>     # build another committed revision
#   tools/nvcc-container/build_nvcc_kernels.sh --install       # also copy the two built files into Ptx/ (LF endings)
#
# The source is exported from git with core.autocrlf off, not read from the working tree: a Windows checkout has CRLF
# endings, which break the bash scripts and change the bytes the comparison is made against. Exit 0 only when both built
# files equal the committed ones (or, with --install, after copying them); a kernel change must be committed to be built.
# --install with --ref copies that revision's build into the current working tree. A half-filled tool volume after an
# interrupted first run is reset with: docker volume rm hartsy-cuda-tools-13.0.88
set -euo pipefail

REF=HEAD
INSTALL=false
while [[ $# -gt 0 ]]; do
    case "$1" in
        --ref)     [[ $# -ge 2 ]] || { echo "--ref needs a revision" >&2; exit 2; }; REF="$2"; shift 2 ;;
        --install) INSTALL=true; shift ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

if ! command -v docker >/dev/null 2>&1; then echo "ERROR: Docker is not installed (or not on PATH); this tool builds in a Linux container." >&2; exit 1; fi
if ! docker info >/dev/null 2>&1; then echo "ERROR: the Docker daemon is not running; start Docker Desktop (or the docker service) and retry." >&2; exit 1; fi

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(git -C "$HERE" rev-parse --show-toplevel)"
IMAGE="${NVCC_CONTAINER_IMAGE:-python:3.12}"
VOLUME="${NVCC_CONTAINER_VOLUME:-hartsy-cuda-tools-13.0.88}"
PTX_REL=src/HartsyInference.Cuda/Ptx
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
    shipped="$WORK/$PTX_REL/$f"
    if cmp -s "$built" "$shipped"; then
        echo "IDENTICAL  $f  $(sha256sum "$built" | cut -d" " -f1)"
    else
        echo "DIFFERENT  $f  built $(sha256sum "$built" | cut -d" " -f1)  shipped $(sha256sum "$shipped" | cut -d" " -f1)"
        diff "$shipped" "$built" | head -20 || true
        rc=1
    fi
    if $INSTALL; then cp "$built" "$REPO/$PTX_REL/$f"; echo "  installed $PTX_REL/$f"; fi
done
if $INSTALL; then exit 0; fi
exit $rc
