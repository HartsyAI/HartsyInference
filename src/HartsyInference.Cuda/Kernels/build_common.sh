#!/usr/bin/env bash
# The body every Kernels/<domain>/build.sh shares: toolchain resolution, compilation, the PTX ISA check and the
# install step. A domain script declares its kernel lists, sources this file and calls build_all "$@".
#
#   ./build.sh                    # compile + install every kernel in the domain's lists into ../../Ptx
#   ./build.sh --no-install       # compile only (artifacts stay beside the .cu)
#   ./build.sh --arch sm_120a     # also build the domain's ARCH_VARIANTS for that arch, as <kernel>.sm120.ptx
#   ./build.sh --arch sm_89       # a plain arch too: <kernel>.sm89.ptx loads only on compute capability 8.9
#   ./build.sh --floor-only       # only the sm_75 floor variants; the baseline passes are skipped
#
# Lists a domain script may set before build_all:
#   KERNELS        compiled for sm_80, the fleet baseline; PTX is JIT-forward-compatible from there
#   KERNELS_SM75   compiled for sm_75 (GGUF dequant keeps Turing)
#   KERNELS_SM80   compiled for sm_80 (alongside KERNELS_SM75; a domain uses one style or the other)
#   ARCH_VARIANTS  kernels with arch-conditional device code; --arch builds each as a suffixed variant. PtxPath ranks
#                  every file by its .target header: a tuned variant above sm_75 loads only on that exact compute
#                  capability, and the baseline or a sm_75 build serves the rest
#   NVCC_BUILT     kernels whose shipped PTX is CUDA 13.0.88 nvcc output rather than nvrtc output
#   SM80_ONLY      KERNELS entries with no Turing build: they need sm_80 instructions (cp.async, m16n8k16 MMA), or they
#                  compile for sm_75 but are held on the sm_80 build until a Turing run verifies them. Every other KERNELS
#                  entry also ships as {kernel}.sm75.ptx, the floor build a Turing card loads
#   PTXAS_SPILL_CHECK  kernels whose every entry must assemble without a spill (ptxas -v, register counts logged): the
#                  baseline for sm_80, sm_86, sm_89 and sm_120 (the 50-series JITs it), a variant for its own arch
#
# Each kernel has one compiler. nvcc and nvrtc of the same release stamp the same PTX header but still emit different
# PTX (instruction selection, register numbering), so taking whichever is on PATH would rewrite benchmarked kernels.
# NVCC_BUILT kernels use $HARTSY_NVCC, else nvcc on PATH, else ~/.local/cuda-tools-13.0; without the 13.0.88 release
# at ISA 9.0 they are reported UNVERIFIED and left as shipped. Every other kernel uses the committed ../nvrtc_compile
# frontend (needs $CUDA_LIB and the CUDA headers, $CUDA_INC). The emitted PTX must say ".version 9.0": a newer
# toolchain emits 9.3, which the fleet driver refuses to JIT (TROUBLESHOOTING §CUDA/PTX).

set -euo pipefail

PTX_OUT="${THIS_DIR}/../../Ptx"
NVRTC="${THIS_DIR}/../nvrtc_compile"
CUDA_LIB="${CUDA_LIB:-${HOME}/.local/lib/cuda13}"
# The headers must be a COMPLETE set: mma.h (attention) pulls crt/mma.h, which the lib-adjacent include dir
# lacks. Prefer the first candidate that has it, so a partial set degrades to a clear error rather than a stale PTX.
if [[ -z "${CUDA_INC:-}" ]]; then
    for _cand in "${HOME}/.local/cuda-tools/nvidia/cu13/include" "${CUDA_LIB}/include"; do
        if [[ -f "${_cand}/crt/mma.h" ]]; then CUDA_INC="$_cand"; break; fi
    done
    CUDA_INC="${CUDA_INC:-${CUDA_LIB}/include}"
fi
NVCC="${HARTSY_NVCC:-$(command -v nvcc || true)}"
# The pinned pip --target install the workstation keeps, when nothing else names an nvcc.
if [[ -z "$NVCC" && -x "${HOME}/.local/cuda-tools-13.0/nvidia/cu13/bin/nvcc" ]]; then
    NVCC="${HOME}/.local/cuda-tools-13.0/nvidia/cu13/bin/nvcc"
fi
# HARTSY_PTXAS, else the assembler beside that nvcc, else one on PATH; without any, emitted PTX goes unassembled (see compile_one).
PTXAS="${HARTSY_PTXAS:-}"
if [[ -z "$PTXAS" && -n "$NVCC" && -x "$(dirname "$NVCC")/ptxas" ]]; then PTXAS="$(dirname "$NVCC")/ptxas"; fi
[[ -n "$PTXAS" ]] || PTXAS="$(command -v ptxas || true)"
# NVCC_BUILT kernels are this release's output; another nvcc release emits different PTX even at ISA 9.0.
NVCC_RELEASE="release 13.0, V13.0.88"
# A pip-installed nvcc can ship without CCCL, which cuda_fp16.h includes (<nv/target>); borrow the nvrtc header set's.
NVCC_FLAGS=()
if [[ -n "$NVCC" ]]; then
    _nvcc_inc="$(dirname "$NVCC")/../include"
    if [[ ! -e "${_nvcc_inc}/nv/target" && ! -e "${_nvcc_inc}/cccl/nv/target" ]]; then
        for _cand in "${CUDA_INC}/cccl" "${CUDA_INC}"; do
            if [[ -e "${_cand}/nv/target" ]]; then NVCC_FLAGS=("-I${_cand}"); break; fi
        done
    fi
fi

KERNELS=("${KERNELS[@]:-}")
KERNELS_SM75=("${KERNELS_SM75[@]:-}")
KERNELS_SM80=("${KERNELS_SM80[@]:-}")
ARCH_VARIANTS=("${ARCH_VARIANTS[@]:-}")
NVCC_BUILT=("${NVCC_BUILT[@]:-}")
PTXAS_SPILL_CHECK=("${PTXAS_SPILL_CHECK[@]:-}")
SM80_ONLY=("${SM80_ONLY[@]:-}")

# PTX ISA version a file declares in its header, and whether it is at or below the fleet driver's JIT ceiling (9.0).
ptx_version() { head -20 "$1" | sed -n 's/^\.version \([0-9.]*\)$/\1/p' | head -1; }
ptx_isa_ok() { local v; v="$(ptx_version "$1")"; [[ -n "$v" && "$(printf '%s\n' "$v" 9.0 | sort -V | tail -1)" == "9.0" ]]; }

# ptxas_check <ptx> <arch>...: logs each entry's register count and fails on any spill store or load.
ptxas_check() {
    local ptx="$1" arch out
    shift
    if [[ -z "$PTXAS" ]]; then
        echo "ERROR: ${ptx##*/} is in PTXAS_SPILL_CHECK and no ptxas was found; set HARTSY_PTXAS" >&2
        exit 1
    fi
    for arch in "$@"; do
        out="$("$PTXAS" -arch="sm_${arch}" -v "$ptx" -o /dev/null 2>&1)" || { echo "$out" >&2; exit 1; }
        echo "$out" | awk -v a="sm_${arch}" -v q="'" '/Compiling entry function/ { fn = $7; gsub(q, "", fn) }
            /Used [0-9]+ registers/ { for (i = 1; i <= NF; i++) if ($i == "Used") printf "  ptxas %s %s: %s registers\n", a, fn, $(i + 1) }'
        if echo "$out" | grep -qE '[1-9][0-9]* bytes spill (stores|loads)'; then
            echo "ERROR: ${ptx##*/} spills on sm_${arch}:" >&2
            echo "$out" | awk -v q="'" '/Compiling entry function/ { fn = $7; gsub(q, "", fn) }
                /[1-9][0-9]* bytes spill/ { sub(/^ +/, ""); print "  " fn ": " $0 }' >&2
            exit 1
        fi
    done
}

# compile_one <kernel> <arch> [variant]   arch is the bare number nvcc's sm_ and nvrtc's compute_ take (80, 75, 120a,
# 89); an ARCH_VARIANTS build lands as <kernel>.sm<digits>.ptx, the baseline as <kernel>.ptx.
compile_one() {
    local kernel="$1" arch="$2" variant="${3:-}"
    local src="${THIS_DIR}/${kernel}.cu"
    local suffix=""
    if [[ -n "$variant" ]]; then suffix=".sm${arch%[a-z]}"; fi
    local ptx="${THIS_DIR}/${kernel}${suffix}.ptx"
    if [[ ! -f "$src" ]]; then
        echo "missing source: $src" >&2
        exit 1
    fi
    if "$list_only"; then
        local compiler=nvrtc
        if listed "$kernel" "${NVCC_BUILT[@]}" && [[ -z "${FLOOR_NVRTC:-}" ]]; then compiler=nvcc; fi
        printf '%s\t%s\t%s\t%s\n' "${ptx##*/}" "${src##*/}" "$arch" "$compiler"
        return
    fi
    # FLOOR_NVRTC: the Turing floor pass builds new variant files with nvrtc even for an NVCC_BUILT kernel. A variant has no
    # shipped bytes to keep, and the pinned nvcc is not on every box.
    if listed "$kernel" "${NVCC_BUILT[@]}" && [[ -z "${FLOOR_NVRTC:-}" ]]; then
        # Never an nvrtc stand-in, and an UNVERIFIED kernel leaves any earlier intermediate as it was.
        if [[ -z "$NVCC" ]]; then
            echo "UNVERIFIED ${kernel}${suffix}: nvcc-built and no nvcc found; set HARTSY_NVCC to the CUDA 13.0.88 nvcc"
            return 0
        fi
        echo "[$(date +%H:%M:%S)] nvcc -ptx -arch=sm_${arch} ${kernel}.cu"
        local tmp
        tmp="$(mktemp --suffix=.ptx)"   # GNU mktemp; the PTX build runs on Linux
        if ! "$NVCC" -ptx -arch="sm_${arch}" ${NVCC_FLAGS[@]+"${NVCC_FLAGS[@]}"} "$src" -o "$tmp"; then
            rm -f "$tmp"
            exit 1
        fi
        if ! ptx_isa_ok "$tmp" || ! grep -qF "// Cuda compilation tools, ${NVCC_RELEASE}" "$tmp"; then
            echo "UNVERIFIED ${kernel}${suffix}: ${NVCC} emits PTX ISA $(ptx_version "$tmp") from" \
                "\"$(grep -m1 -o 'release [0-9.]*, V[0-9.]*' "$tmp" || true)\"; nvcc-built kernels need CUDA 13.0.88 nvcc and nvvm"
            rm -f "$tmp"
            return 0
        fi
        cat "$tmp" > "$ptx"
        rm -f "$tmp"
        if listed "$kernel" "${PTXAS_SPILL_CHECK[@]}"; then
            if [[ -n "$variant" ]]; then ptxas_check "$ptx" "${arch%[a-z]}"; else ptxas_check "$ptx" 80 86 89 120; fi
        fi
    else
        if [[ ! -x "$NVRTC" ]]; then
            if command -v cc >/dev/null 2>&1; then
                cc -O2 -o "$NVRTC" "${NVRTC}.c" -ldl
            else
                echo "no usable nvrtc helper at $NVRTC and no cc to build it" >&2
                exit 1
            fi
        fi
        echo "[$(date +%H:%M:%S)] nvrtc_compile compute_${arch} ${kernel}.cu"
        # The kernel's own directory is an include path too: NVRTC compiles from a string and resolves
        # #include "x.cuh" only through the paths it is given.
        LD_LIBRARY_PATH="$CUDA_LIB" "$NVRTC" "$src" "$ptx" "compute_${arch}" "$CUDA_INC" "${THIS_DIR}"
        if ! ptx_isa_ok "$ptx"; then
            echo "ERROR: ${kernel}${suffix}.ptx is PTX ISA $(ptx_version "$ptx") (driver JIT ceiling is 9.0) — check toolchain pin." >&2
            exit 1
        fi
    fi
    # nvrtc and nvcc -ptx stop before the assembler, so an operand the target refuses ships and takes the whole backend
    # down at module load — how a 16-bit e2m1 cvt destination made every CC 12.0 card unusable. Assemble when we can.
    if [[ -n "$PTXAS" ]]; then
        if ! ptxas_log="$("$PTXAS" -arch="sm_${arch}" "$ptx" -o /dev/null 2>&1)"; then
            # An older ptxas that cannot name the target or read the ISA says nothing about the source.
            if grep -qE "is not defined for option|Unsupported \.version" <<<"$ptxas_log"; then
                echo "UNASSEMBLED: ${kernel}${suffix}.ptx — $PTXAS cannot assemble sm_${arch} or this PTX ISA; point HARTSY_NVCC at a full CUDA 13.0 toolkit"
            else
                echo "ERROR: ${kernel}${suffix}.ptx does not assemble for sm_${arch}:" >&2
                printf '%s\n' "$ptxas_log" | head -5 >&2
                exit 1
            fi
        fi
    fi
    if $INSTALL; then
        cp "$ptx" "${PTX_OUT}/${kernel}${suffix}.ptx"
        echo "  → ${PTX_OUT}/${kernel}${suffix}.ptx"
    fi
}

# listed <kernel> <entry>...: whether the kernel is one of the (non-empty) entries.
listed() {
    local kernel="$1" entry
    shift
    for entry in "$@"; do [[ -n "$entry" && "$entry" == "$kernel" ]] && return 0; done
    return 1
}

# want <kernel>: true when no kernel names were given on the command line, or when this one is named.
want() {
    [[ ${#ONLY[@]} -eq 0 ]] && return 0
    listed "$1" "${ONLY[@]}"
}

build_all() {
    INSTALL=true
    local ONLY=()
    local extra_arch=""
    local floor_only=false list_only=false
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --list-release)  list_only=true; extra_arch="${RELEASE_ARCH:-}"; shift ;;
            --release)       extra_arch="${RELEASE_ARCH:-}"; shift ;;
            --no-install)    INSTALL=false; shift ;;
            --floor-only)    floor_only=true; shift ;;
            --arch)          extra_arch="${2#sm_}"; shift 2 ;;
            -*) echo "unknown argument: $1" >&2; exit 2 ;;
            *)  ONLY+=("$1"); shift ;;
        esac
    done
    if $INSTALL && ! $list_only; then mkdir -p "$PTX_OUT"; fi
    "$list_only" || [[ -n "$PTXAS" ]] || echo "UNASSEMBLED: no ptxas beside nvcc or on PATH, so nothing emitted here is assembled; point HARTSY_NVCC at a full CUDA 13.0 toolkit"
    # --floor-only rebuilds just the new Turing variants and leaves every shipped baseline untouched. Its baseline bytes
    # come from the release that built them, and a rebuild with another toolchain need not reproduce them.
    if ! $floor_only; then
        for kernel in "${KERNELS[@]}";      do [[ -n "$kernel" ]] && want "$kernel" && compile_one "$kernel" 80; done
    fi
    # The Turing floor: each KERNELS entry that is not SM80_ONLY also ships as {kernel}.sm75.ptx. Every device at or above
    # sm_80 still prefers the baseline (PtxPath ranks 80 above 75), so only a Turing card loads these.
    for kernel in "${KERNELS[@]}"; do
        [[ -n "$kernel" ]] && want "$kernel" && ! listed "$kernel" "${SM80_ONLY[@]}" || continue
        FLOOR_NVRTC=1 compile_one "$kernel" 75 variant
    done
    if ! $floor_only; then
        for kernel in "${KERNELS_SM75[@]}"; do [[ -n "$kernel" ]] && want "$kernel" && compile_one "$kernel" 75; done
        for kernel in "${KERNELS_SM80[@]}"; do [[ -n "$kernel" ]] && want "$kernel" && compile_one "$kernel" 80; done
    fi
    if [[ -n "$extra_arch" ]]; then
        if [[ ! "$extra_arch" =~ ^[0-9]+[a-z]?$ || "$extra_arch" == 80 ]]; then
            echo "ERROR: --arch takes an arch above the sm_80 baseline (sm_89, sm_120a); got sm_${extra_arch}." >&2
            exit 2
        fi
        for kernel in "${ARCH_VARIANTS[@]}"; do [[ -n "$kernel" ]] && want "$kernel" && compile_one "$kernel" "$extra_arch" variant; done
    fi
    if "$list_only" || ! $INSTALL; then return 0; fi
    "${THIS_DIR}/../check_ptx_isa.sh" >/dev/null || { echo "ERROR: a shipped PTX file is not ISA 9.0; run check_ptx_isa.sh" >&2; exit 1; }
    echo "done."
}
