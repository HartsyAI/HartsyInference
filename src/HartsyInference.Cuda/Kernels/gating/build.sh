#!/usr/bin/env bash
# The generic gated linear unit and group gate kernels. Kernel lists only — the build itself is ../build_common.sh.
set -euo pipefail
THIS_DIR="$(cd "$(dirname "$0")" && pwd)"

KERNELS=(
    "glu_gate"
    "hc_gated"
    "hc_gated_q8_0"
)

# shellcheck source=../build_common.sh
. "${THIS_DIR}/../build_common.sh"
build_all "$@"
