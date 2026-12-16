#!/usr/bin/env bash
# Qwen4-35B-A3B (qwen4exp) real-weight campaign on one rented CUDA pod. Plan, gates and pod spec: docs/Checklists/QWEN4_POD_RUNBOOK.md.
#
#   scripts/qwen4_pod_run.sh <stage>
#   scripts/qwen4_pod_run.sh unattended [stage ...]     # a pod's start command: deadline, results to a volume, then the pod is deleted
#
# Stages, in the order `all` runs them:
#   preflight     tools, .NET 10, driver >= 580, GPUs, host RAM, disk, where the model should fit; writes environment.txt
#   localize      with QWEN4_MODELS_SOURCE (a volume filled by `fetch`): copies the model to the models root on local disk; else nothing
#   build         Release net10.0 build of the CLI, the API and both test projects
#   download      the catalog's Q4_K_M shards and mmproj through the CLI's `pull qwen4exp`, then verify (nothing moves when verify passes)
#   verify        (run by download) every file's size and sha256 against the pins below, which must also appear in ModelCatalog.cs
#   ptx-check     the shipped PTX is ISA 9.0
#   gpu-lane      the tiny-model Qwen4 tests on CUDA; none may fail or skip for want of CUDA (or of a second GPU, when two are visible)
#   llama         builds llama.cpp (CUDA) at QWEN4_LLAMA_REF; per prompt a greedy top-20 reference from llama-server, its own
#                 teacher-forced rescoring (the reference's noise floor), the tokenizer cases; llama-bench as the speed baseline.
#                 llama.cpp runs on GPU 0 when the model fits it, else on every visible GPU (its layer split)
#   probe         the engine probe teacher-forced on each reference, cached and recompute; TF32 off once; the engine's own greedy run
#   compare       the gates: engine vs llama.cpp per prompt, cached vs recompute; TF32 and free-greedy rows are reported only
#   tokenizer     the engine's tokenizer against llama.cpp's ids for tokenizer_cases.json
#   chat          the chat fact with the default placement: thinking off (must name Canberra), thinking on, multi-turn with a
#                 system prompt, streamed
#   split         two GPUs: the probe and the chat fact with placement split (the planner must choose Split), and the probe on the
#                 composite key cuda:0+cuda:1 (no planner), gated against the baseline probe (skipped on one GPU)
#   offload       a VRAM ballast leaves QWEN4_BALLAST_FREE_MIB free on GPU 0: the probe with placement offload gated against
#                 resident, the chat fact with the default placement and only GPU 0 visible (must plan Offload); with two GPUs, the
#                 split on cuda:0+cuda:1 with QWEN4_BALLAST_SPLIT_FREE_MIB free on each, which must offload experts
#   cli           the CLI text command: catalog id, model path, thinking with low effort, seeded sampling twice, a long prompt file,
#                 an image question; the split on two GPUs
#   api           the API server: scripts/qwen4_api_check.py (non-streamed, streamed, thinking, effort, concurrency, an image question,
#                 long context, soak), then /admin/memory/free must give the model's memory back
#   collect       summary.txt (every stage, gate and speed line) and a tarball of the run folder without the logits files
# Optional, not in `all`:
#   speed         one GPU: three commits (QWEN4_SPEED_A/B/C) timed on one prompt, B and C teacher-forced on A and compared with it, a stage
#                 table for C and A, then llama-bench on the same card. The steps are the stages speed-A, speed-B, speed-C, speed-profC,
#                 speed-profA and speed-llama; speed/summary.txt holds the numbers. QWEN4_SPEED_TOKENS (160), QWEN4_SPEED_PROFILE_FROM (96)
#   fetch         CPU only (curl, sha256sum): the Q4_K_M files at the pinned revision straight into the models root, then sha256; with
#                 QWEN4_FETCH_Q8=1 the Q8_0 shards too. Run it on a cheap pod with QWEN4_MODELS_DIR on the volume
#   hf-reference  QWEN4_HF=bf16|fp8: the Hugging Face release through the pinned transformers, teacher-forced on the same contexts;
#                 the engine's distance to it is gated against llama.cpp's own distance to it
#   q8            the Q8_0 GGUF: llama.cpp reference and engine probe on it, gated like Q4_K_M, to separate quantization from engine error
# `all` stops at a failed foundation stage (preflight, localize, build, download, ptx-check, gpu-lane, llama); after that it runs every
# stage, records each result in stages.tsv, and exits 1 at the end if any failed. Each stage of `all` is killed, with everything it
# started, after QWEN4_STAGE_TIMEOUT_MIN (120) minutes; status.txt has one line per stage start and result.
#
# `unattended [stage ...]` (default: all) is for a pod's start command. It serves the run folder read-only on QWEN4_STATUS_PORT when
# set, runs the stages, copies the results to QWEN4_RESULTS_DIR/<run id> when set, then deletes the pod through the pod's own key
# (Runpod: RUNPOD_POD_ID, runpodctl). After QWEN4_DEADLINE_MIN (360) minutes it does the same whatever is still running. On a Runpod pod
# it never returns, because a container whose command exits is restarted and would run everything again; it keeps retrying the
# delete instead. QWEN4_DELETE_POD=0 keeps the pod. QWEN4_LINGER_MIN (0) waits that long before the delete, so the status port can be read.
#
# Work stays on local disk: the work root QWEN4_WORK_DIR (default ~/qwen4-work) holds the run folder, the models root, llama.cpp and
# the virtual environment. A Runpod global volume is object storage (no permission bits, no atomic rename, a charge per request), so
# only the model files (`fetch`) and the copied results go there.
#
# Environment: QWEN4_WORK_DIR, QWEN4_RUN_DIR (default <work root>/qwen4-run), QWEN4_MODELS_DIR (default <work root>/Models, the models
# root the CLI pulls into), QWEN4_MODELS_SOURCE, QWEN4_RESULTS_DIR, QWEN4_STATUS_PORT, QWEN4_DEADLINE_MIN (360),
# QWEN4_STAGE_TIMEOUT_MIN (120), QWEN4_DELETE_POD (1), QWEN4_FETCH_Q8, QWEN4_GGUF_PATH (default: shard 1 found under the models root),
# QWEN4_LLAMA_DIR (default <work root>/llama.cpp), QWEN4_LLAMA_REF (git ref, default master; the commit is recorded),
# QWEN4_LLAMA_N_CPU_MOE (layers whose experts llama.cpp keeps on the CPU, needed only when a model is larger than every GPU together),
# QWEN4_TOKENS (32),
# QWEN4_BALLAST_FREE_MIB (20480), QWEN4_BALLAST_SPLIT_FREE_MIB (12288), QWEN4_SOAK (20), QWEN4_SOAK_MAX_GROWTH_MIB (512),
# QWEN4_LONG (8000,32000), QWEN4_VERIFY (sha256 or size; default sha256), QWEN4_HF, QWEN4_HF_DIR, QWEN4_Q8_DIR, QWEN4_API_PORT (5077),
# QWEN4_LLAMA_PORT (8080), and the gates
# QWEN4_GATE_TOP1 (0.95), QWEN4_GATE_KL (0.02), QWEN4_GATE_SELF_KL (0.01), QWEN4_GATE_OFFLOAD_KL (0.02), QWEN4_GATE_HF_RATIO (1.5),
# QWEN4_GATE_HF_SLACK (0.01). Gates are fixed before the run (runbook section 5); changing one afterwards needs a written reason.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SCRIPT="$(realpath "$0")"
PYREF="${REPO_ROOT}/tests/python-reference/qwen4"
GGUF_REPO="ggml-org/Qwen4-35B-A3B-GGUF"
GGUF_REVISION="a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11"
HF_BF16_REPO="Qwen/Qwen4-35B-A3B"
HF_BF16_REVISION="e45bb9529f2e6c3f4c2c91984926a3e1619f296d"
HF_FP8_REPO="Qwen/Qwen4-35B-A3B-FP8"
HF_FP8_REVISION="aeea6b313e3ce2b4df043194bcb0aa3a5a25ec9c"
TRANSFORMERS_PIN="c7dbc44b01662fbf53f9e39bd0ab1902f3e4a20c"

# name size sha256: the catalog's qwen4exp assets (ModelCatalog.cs) and the Q8_0 arm, as the Hub lists them at GGUF_REVISION.
Q4_FILES="Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf 10948032 3541f3a49fa532033534566924d059f408365636fb0bb7e43743e3a1868e972c
Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf 27989660224 5adee87dac6970b651dae0221d822f8ffbe99f3dbd49b9f654c750ae091a0634
Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf 4897230240 70d8ede707bb6c36bdd91c3d728b76378e61a991177cdcc7b65bee70dde5f5e7
mmproj-Qwen4-35B-A3B-Q8_0.gguf 614194208 a9a7a9f782a7865bf7df063814d0c7914d4c726979c397f9bcad7bd8a79cc491"
Q8_FILES="Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf 10948032 b03df4acf9c15005f646f0fe5800e08f6612d8e91542037c5efec740752afe97
Qwen4-35B-A3B-Q8_0-00002-of-00003.gguf 42619392576 3c4409015f3c39342f41797094ba5d0789c4001c8cf5ad0162292f9737146ff7
Qwen4-35B-A3B-Q8_0-00003-of-00003.gguf 6373625248 1711040e2f336c3772a028c25efd184327278ee07461ae4f2e913da883f15a8d"

# The probe prompts, tokenized by llama-server with control tokens parsed. Fixed before the run.
PROMPT_NAMES=(prose chat code multilingual)
declare -A PROMPTS=(
    [prose]="The James Webb Space Telescope is"
    [chat]=$'<|im_start|>user\nExplain in two sentences why the sky is blue.<|im_end|>\n<|im_start|>assistant\n'
    [code]=$'def fibonacci(n):\n    """Return the n-th Fibonacci number."""\n'
    [multilingual]="東京は日本の首都であり、"
)

DEFAULT_ROOT="$(realpath -m "${QWEN4_WORK_DIR:-${HOME:-$PWD}/qwen4-work}")"   # local disk; see the header for why not a volume
RUN_DIR="$(realpath -m "${QWEN4_RUN_DIR:-${DEFAULT_ROOT}/qwen4-run}")"
MODELS_DIR="$(realpath -m "${QWEN4_MODELS_DIR:-${DEFAULT_ROOT}/Models}")"
MODELS_SOURCE="${QWEN4_MODELS_SOURCE:+$(realpath -m "$QWEN4_MODELS_SOURCE")}"
RESULTS_DIR="${QWEN4_RESULTS_DIR:+$(realpath -m "$QWEN4_RESULTS_DIR")}"
QWEN4_SUBDIR="LLM/qwen4exp"   # the catalog's TargetSubdir under the models root
LLAMA_DIR="$(realpath -m "${QWEN4_LLAMA_DIR:-${DEFAULT_ROOT}/llama.cpp}")"
LLAMA_N_CPU_MOE="${QWEN4_LLAMA_N_CPU_MOE:-}"
LLAMA_HEADROOM_MIB=6144   # llama.cpp's KV cache (8192 tokens) and compute buffers beside the weights
STATUS_PORT="${QWEN4_STATUS_PORT:-}"
DEADLINE_MIN="${QWEN4_DEADLINE_MIN:-360}"
STAGE_TIMEOUT_MIN="${QWEN4_STAGE_TIMEOUT_MIN:-120}"
LLAMA_REF="${QWEN4_LLAMA_REF:-master}"
TOKENS="${QWEN4_TOKENS:-32}"
BALLAST_FREE_MIB="${QWEN4_BALLAST_FREE_MIB:-20480}"
BALLAST_SPLIT_FREE_MIB="${QWEN4_BALLAST_SPLIT_FREE_MIB:-12288}"
API_PORT="${QWEN4_API_PORT:-5077}"
LLAMA_PORT="${QWEN4_LLAMA_PORT:-8080}"
GATE_TOP1="${QWEN4_GATE_TOP1:-0.95}"
GATE_KL="${QWEN4_GATE_KL:-0.02}"
GATE_SELF_KL="${QWEN4_GATE_SELF_KL:-0.01}"
GATE_OFFLOAD_KL="${QWEN4_GATE_OFFLOAD_KL:-0.02}"
GATE_HF_RATIO="${QWEN4_GATE_HF_RATIO:-1.5}"
GATE_HF_SLACK="${QWEN4_GATE_HF_SLACK:-0.01}"
SETTINGS="${RUN_DIR}/settings.json"
export QWEN4_RUN_DIR="$RUN_DIR" QWEN4_MODELS_DIR="$MODELS_DIR" QWEN4_LLAMA_DIR="$LLAMA_DIR"

BACKGROUND_PIDS=()

fail() {
    echo "FAILED: $*" >&2
    exit 1
}

require_cmd() {
    local c
    for c in "$@"; do command -v "$c" >/dev/null 2>&1 || fail "$c is not on PATH"; done
}

cleanup() {
    local pid
    for pid in "${BACKGROUND_PIDS[@]}"; do kill "$pid" 2>/dev/null || true; done
    for pid in "${BACKGROUND_PIDS[@]}"; do wait "$pid" 2>/dev/null || true; done
}
trap cleanup EXIT

gpu_count() { nvidia-smi --query-gpu=index --format=csv,noheader | grep -c .; }

gpu_mib() {   # gpu_mib <index|all>: memory of one GPU, or of every visible GPU together, in MiB
    if [[ "$1" == all ]]; then
        nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | awk '{ s += $1 } END { print s + 0 }'
    else
        nvidia-smi -i "$1" --query-gpu=memory.total --format=csv,noheader,nounits
    fi
}

gpu_used_mib() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '{ s += $1 } END { print s + 0 }'; }

manifest_bytes() {   # manifest_bytes <manifest>: the model shards' total size, the mmproj left out
    awk '$1 !~ /^mmproj/ { s += $2 } END { printf "%d\n", s }' <<< "$1"
}

# Where llama.cpp runs a model of <bytes>: GPU 0 alone when it fits there, else every visible GPU (llama.cpp's layer split), else every
# GPU with the experts of QWEN4_LLAMA_N_CPU_MOE layers on the CPU. Sets LLAMA_ENV (environment prefix), LLAMA_ARGS and LLAMA_WHERE.
llama_placement() {   # llama_placement <bytes>
    local need=$(( $1 / 1048576 + LLAMA_HEADROOM_MIB ))
    LLAMA_ENV=() LLAMA_ARGS=()
    if [[ "$(gpu_mib 0)" -ge "$need" ]]; then
        LLAMA_ENV=(CUDA_VISIBLE_DEVICES=0)
        LLAMA_WHERE="GPU 0"
        return 0
    fi
    LLAMA_WHERE="all $(gpu_count) GPUs (layer split)"
    if [[ "$(gpu_mib all)" -ge "$need" ]]; then return 0; fi
    [[ -n "$LLAMA_N_CPU_MOE" ]] || fail "llama.cpp needs about ${need} MiB for this model and the GPUs have $(gpu_mib all) MiB together; \
set QWEN4_LLAMA_N_CPU_MOE to the number of layers whose experts stay on the CPU"
    LLAMA_ARGS=(--n-cpu-moe "$LLAMA_N_CPU_MOE")
    LLAMA_WHERE="${LLAMA_WHERE}, the experts of ${LLAMA_N_CPU_MOE} layers on the CPU"
}

json_get() {   # json_get <file> <python expression over d>
    python3 -c 'import json, sys; d = json.load(open(sys.argv[1], encoding="utf-8")); print(eval(sys.argv[2]))' "$1" "$2"
}

# Samples every GPU's used memory twice a second into <file> until the stage ends.
start_vram() {
    local out="$1"
    (
        while true; do
            nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | sed "s/^/$(date +%s),/"
            sleep 0.5
        done
    ) > "$out" 2>/dev/null &
    BACKGROUND_PIDS+=($!)
}

peak_vram() {   # "gpu0 41234 MiB, gpu1 ..." from a sampler file
    [[ -s "$1" ]] || { echo "no samples"; return; }
    awk -F', *' '{ if ($3 + 0 > peak[$2]) peak[$2] = $3 + 0 } END { s = ""; for (g in peak) s = s sprintf("%sgpu%s %d MiB", (s == "" ? "" : ", "), g, peak[g]); print s }' "$1"
}

stage_dir() {
    mkdir -p "${RUN_DIR}/$1"
    echo "${RUN_DIR}/$1"
}

gguf_path() {
    if [[ -n "${QWEN4_GGUF_PATH:-}" ]]; then realpath -m "$QWEN4_GGUF_PATH"; return; fi
    find "$MODELS_DIR" -name 'Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf' -print -quit 2>/dev/null
}

require_gguf() {
    GGUF="$(gguf_path)"
    [[ -n "$GGUF" && -f "$GGUF" ]] || fail "no Q4_K_M shard 1 under ${MODELS_DIR}; run the download stage or set QWEN4_GGUF_PATH"
}

built_dll() {   # built_dll <project folder> <assembly name>
    local dll="${REPO_ROOT}/$1/bin/Release/net10.0/$2.dll"
    [[ -f "$dll" ]] || fail "$dll is missing; run the build stage"
    echo "$dll"
}

write_settings() {
    mkdir -p "$RUN_DIR"
    python3 -c 'import json, sys; json.dump({"settings": {"paths.modelsRoot": sys.argv[1]}}, open(sys.argv[2], "w"), indent=2)' "$MODELS_DIR" "$SETTINGS"
}

cli() {   # the built CLI, reading the run's settings file (models root)
    dotnet "$(built_dll src/HartsyInference.Cli HartsyInference.Cli)" --settings-file "$SETTINGS" "$@"
}

# Runs Qwen4RealWeightsGpuTests facts once (one model load) and requires each to pass: none skipped, none failed.
#   real_facts <log> <expected count> <filter suffix> [VAR=value ...]
real_facts() {
    local log="$1" expected="$2" filter="$3" status=0
    shift 3
    (cd "$REPO_ROOT" && env HARTSY_REQUIRE_REAL_WEIGHTS=1 QWEN4_GGUF_PATH="$GGUF" QWEN4_TOKENS="$TOKENS" "$@" \
        dotnet test tests/HartsyInference.Engine.Tests -c Release -f net10.0 --no-build \
        --filter "$filter" --logger "console;verbosity=normal") > "$log" 2>&1 || status=$?
    # verbosity=normal prints "Total tests: N", then "Passed: N" and any "Failed:"/"Skipped:" line.
    if grep -qE "^Total tests: ${expected}\$" "$log" && grep -qE "^ +Passed: ${expected}\$" "$log" && ! grep -qE '^ +(Failed|Skipped): ' "$log"; then
        echo "  passed: $(basename "$log")"
        return 0
    fi
    echo "  FAILED (dotnet test exit ${status}): ${log}"
    return 1
}

probe_run() {   # probe_run <output base> [VAR=value ...]: one probe, JSON and logits beside the log
    local base="$1"
    shift
    real_facts "${base}.log" 1 "FullyQualifiedName~Qwen4RealWeightsGpuTests.Probe_RawIds" \
        QWEN4_PROBE_OUT="${base}.json" QWEN4_LOGITS_OUT="${base}.f32" "$@"
}

compare() {   # compare <output base> <reference> <candidate> [compare_probe.py options]; one result line in results.tsv
    local base="$1" ref="$2" cand="$3" status=0
    shift 3
    [[ -f "$ref" && -f "$cand" ]] || { echo "  missing input for $(basename "$base"): ${ref} or ${cand}"; return 1; }
    python3 "${PYREF_COMPARE:-${PYREF}/compare_probe.py}" "$ref" "$cand" "$@" --out "${base}.json" > "${base}.txt" 2>&1 || status=$?
    [[ -f "${base}.json" ]] || { echo "  $(basename "$base"): compare_probe.py wrote nothing; see ${base}.txt"; return 1; }
    local line
    line="$(json_get "${base}.json" '"\t".join(str(x) for x in (d["steps_compared"], d["top1_agreement_excluding_ties"], d["flips"], d["near_ties"], d["mean_kl"], d["max_kl"], d["kl_kind"], d["first_argmax_difference"], "; ".join(d["gate_failures"]) or "ok"))')"
    printf '%s\t%s\n' "$(basename "$base")" "$line" | tee -a "$(dirname "$base")/results.tsv"
    return "$status"
}

placement_of() { json_get "$1" '(d.get("placement") or {}).get("mode")'; }   # the planner's mode; None when the load bypassed it (composite key)
stages_of() { json_get "$1" 'len(d.get("stages") or [])'; }                      # devices the trunk runs on
offload_rows_of() { json_get "$1" 'len(d.get("offload") or [])'; }               # expert offloads attached

# Holds all but <free MiB> of each listed GPU in a separate process until the stage ends, so the planner sees a smaller card.
start_ballast() {   # start_ballast <free MiB> <gpu list, comma-separated> <log>
    python3 -c 'import torch' 2>/dev/null || fail "the ballast needs PyTorch with CUDA (python3 -m pip install torch)"
    python3 - "$1" "$2" > "$3" 2>&1 <<'PY' &
import sys, time
import torch
keep = int(sys.argv[1]) << 20
held = []
for g in (int(x) for x in sys.argv[2].split(",")):
    free, total = torch.cuda.mem_get_info(g)
    take = free - keep
    if take > 0:
        held.append(torch.empty(take, dtype=torch.uint8, device=f"cuda:{g}"))
    print(f"gpu{g}: held {max(take, 0) >> 20} MiB, free now {torch.cuda.mem_get_info(g)[0] >> 20} MiB of {total >> 20}", flush=True)
print("ballast ready", flush=True)
while True:
    time.sleep(3600)
PY
    BACKGROUND_PIDS+=($!)
    local i
    for i in $(seq 1 120); do
        grep -q "ballast ready" "$3" 2>/dev/null && { cat "$3"; return 0; }
        sleep 1
    done
    fail "the ballast did not start; see $3"
}

stop_ballast() {
    local last=$(( ${#BACKGROUND_PIDS[@]} - 1 ))
    [[ "$last" -ge 0 ]] || return 0
    kill "${BACKGROUND_PIDS[$last]}" 2>/dev/null || true
    wait "${BACKGROUND_PIDS[$last]}" 2>/dev/null || true
    unset "BACKGROUND_PIDS[$last]"
    sleep 3
}

wait_http() {   # wait_http <url> <seconds>
    local i
    for i in $(seq 1 "$2"); do
        curl -fsS -o /dev/null "$1" 2>/dev/null && return 0
        sleep 1
    done
    return 1
}

# ---------------------------------------------------------------------------------------------------------------- stages

stage_preflight() {
    require_cmd dotnet git nvidia-smi python3 curl sha256sum stat awk tar find
    mkdir -p "$RUN_DIR"
    dotnet --list-sdks | grep -qE '^10\.' || fail ".NET 10 SDK not found (dotnet --list-sdks)"
    python3 -c 'import numpy' 2>/dev/null || fail "numpy is missing (python3 -m pip install numpy); compare_probe.py needs it for the logits files"
    local driver major count
    driver="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)"
    major="${driver%%.*}"
    [[ "$major" =~ ^[0-9]+$ && "$major" -ge 580 ]] || fail "driver ${driver}: the shipped PTX is ISA 9.0 and needs 580 or newer"
    count="$(gpu_count)"
    [[ "$count" -ge 1 ]] || fail "no GPU visible"
    local apps
    apps="$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader)"
    [[ -z "$apps" ]] || fail "another process holds a GPU: ${apps}"
    {
        echo "date: $(date -u +%FT%TZ)"
        echo "repo commit: $(git -C "$REPO_ROOT" rev-parse HEAD) ($(git -C "$REPO_ROOT" rev-parse --abbrev-ref HEAD)); uncommitted files: $(git -C "$REPO_ROOT" status --short | wc -l)"
        echo "dotnet: $(dotnet --version)"
        echo "python: $(python3 --version 2>&1); numpy $(python3 -c 'import numpy; print(numpy.__version__)')"
        echo "torch: $(python3 -c 'import torch; print(torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())' 2>/dev/null || echo 'not importable (the offload ballast and hf-reference need it)')"
        echo "nvcc: $(nvcc --version 2>/dev/null | tail -1 || echo 'not on PATH (the llama stage needs it)')"
        echo "cmake: $(cmake --version 2>/dev/null | head -1 || echo 'not on PATH (the llama stage needs it)')"
        echo "gpus (${count}):"
        nvidia-smi --query-gpu=index,name,driver_version,memory.total,memory.free,compute_cap,pcie.link.gen.current,pcie.link.width.current --format=csv
        nvidia-smi topo -m 2>/dev/null || true
        echo "cpu: $(nproc) threads, $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | xargs)"
        echo "host memory:"
        free -g
        echo "disk:"
        df -h "$DEFAULT_ROOT" "$RUN_DIR" 2>/dev/null | sort -u
        echo "run folder: ${RUN_DIR}; models root: ${MODELS_DIR}${MODELS_SOURCE:+ (copied from ${MODELS_SOURCE})}; llama.cpp: ${LLAMA_DIR} @ ${LLAMA_REF}"
        echo "results copied to: ${RESULTS_DIR:-nowhere (QWEN4_RESULTS_DIR unset)}"
        local model_mib=$(( $(manifest_bytes "$Q4_FILES") / 1048576 )) expect
        if [[ "$(gpu_mib 0)" -ge $(( model_mib + 4096 )) ]]; then expect="Gpu (one card)"
        elif [[ "$count" -ge 2 && "$(gpu_mib all)" -ge $(( model_mib + 4096 * count )) ]]; then expect="Split (no card holds it alone)"
        else expect="Offload"; fi
        echo "Q4_K_M weights ${model_mib} MiB; GPU 0 has $(gpu_mib 0) MiB, all GPUs $(gpu_mib all) MiB: the default placement should be ${expect}"
        echo "gates: top1>=${GATE_TOP1} kl<=${GATE_KL} self_kl<=${GATE_SELF_KL} offload_kl<=${GATE_OFFLOAD_KL} hf: <=${GATE_HF_RATIO}x llama+${GATE_HF_SLACK}"
    } | tee "${RUN_DIR}/environment.txt"
    local ram_gb
    ram_gb="$(awk '/MemTotal/ { print int($2 / 1048576) }' /proc/meminfo)"
    [[ "$ram_gb" -ge 64 ]] || echo "WARNING: ${ram_gb} GB host RAM; the offload stage keeps the streamed experts in host memory (64 GB or more advised)"
    echo "preflight ok; run folder ${RUN_DIR}"
}

stage_build() {
    require_cmd dotnet
    local dir project
    dir="$(stage_dir build)"
    for project in src/HartsyInference.Cli src/HartsyInference.API tests/HartsyInference.Engine.Tests tests/HartsyInference.LLM.Tests; do
        echo "building ${project}"
        dotnet build "${REPO_ROOT}/${project}" -c Release -f net10.0 -nologo -v q > "${dir}/$(basename "$project").log" 2>&1 \
            || fail "build of ${project} failed; see ${dir}/$(basename "$project").log"
    done
    built_dll src/HartsyInference.Cli HartsyInference.Cli >/dev/null
    built_dll src/HartsyInference.API HartsyInference.API >/dev/null
    echo "build ok"
}

verify_files() {   # verify_files <folder> <manifest variable contents> [sha256|size]
    local folder="$1" manifest="$2" mode="${3:-sha256}" name size sha actual bad=0
    while read -r name size sha; do
        [[ -n "$name" ]] || continue
        grep -q "$sha" "${REPO_ROOT}/src/HartsyInference.Engine/Registry/ModelCatalog.cs" || [[ "$name" == *Q8_0-0* ]] \
            || fail "the pin for ${name} is not in ModelCatalog.cs; the script and the catalog disagree"
        if [[ ! -f "${folder}/${name}" ]]; then echo "missing: ${folder}/${name}"; bad=$((bad + 1)); continue; fi
        actual="$(stat -c %s "${folder}/${name}")"
        if [[ "$actual" != "$size" ]]; then echo "size: ${name} is ${actual}, the pin says ${size}"; bad=$((bad + 1)); continue; fi
        if [[ "$mode" == sha256 ]]; then
            actual="$(sha256sum "${folder}/${name}" | cut -d' ' -f1)"
            if [[ "$actual" != "$sha" ]]; then echo "sha256: ${name} is ${actual}"; bad=$((bad + 1)); continue; fi
        fi
        echo "ok: ${name} (${size} bytes, ${mode})"
    done <<< "$manifest"
    return "$bad"
}

stage_verify() {
    require_gguf
    verify_files "$(dirname "$GGUF")" "$Q4_FILES" "${QWEN4_VERIFY:-sha256}" || fail "the Q4_K_M files do not match their pins"
    echo "verify ok: $(dirname "$GGUF")"
}

stage_download() {
    GGUF="$(gguf_path)"
    if [[ -n "$GGUF" && -f "$GGUF" ]] && verify_files "$(dirname "$GGUF")" "$Q4_FILES" size >/dev/null; then
        echo "already present: $(dirname "$GGUF")"
        stage_verify
        return
    fi
    write_settings
    mkdir -p "$MODELS_DIR"
    df -h "$MODELS_DIR"
    cli pull qwen4exp 2>&1 | tee "${RUN_DIR}/download.log" || fail "pull qwen4exp failed; see ${RUN_DIR}/download.log"
    stage_verify
}

# Writes straight to the final name (no temporary file and rename: a Runpod global volume does not rename atomically). A file of the
# wrong size is downloaded again from the start.
fetch_files() {   # fetch_files <folder> <manifest>
    local folder="$1" manifest="$2" name size sha have
    mkdir -p "$folder"
    while read -r name size sha; do
        [[ -n "$name" ]] || continue
        have="$(stat -c %s "${folder}/${name}" 2>/dev/null || echo 0)"
        if [[ "$have" == "$size" ]]; then echo "present: ${name}"; continue; fi
        if [[ "$have" != 0 ]]; then echo "removing ${name}: ${have} of ${size} bytes"; rm -f "${folder}/${name}"; fi
        echo "downloading ${name} (${size} bytes) from ${GGUF_REPO} @ ${GGUF_REVISION}"
        curl -fL --retry 5 --retry-delay 15 --retry-all-errors --silent --show-error -o "${folder}/${name}" \
            "https://huggingface.co/${GGUF_REPO}/resolve/${GGUF_REVISION}/${name}" || fail "the download of ${name} failed"
    done <<< "$manifest"
}

stage_fetch() {
    require_cmd curl sha256sum stat
    local started
    started="$(date +%s)"
    fetch_files "${MODELS_DIR}/${QWEN4_SUBDIR}" "$Q4_FILES"
    verify_files "${MODELS_DIR}/${QWEN4_SUBDIR}" "$Q4_FILES" sha256 || fail "the Q4_K_M files do not match their pins"
    if [[ "${QWEN4_FETCH_Q8:-0}" == 1 ]]; then
        fetch_files "${MODELS_DIR}/qwen4exp-q8" "$Q8_FILES"
        verify_files "${MODELS_DIR}/qwen4exp-q8" "$Q8_FILES" sha256 || fail "the Q8_0 files do not match their pins"
    fi
    echo "fetch ok in $(( $(date +%s) - started )) s: ${MODELS_DIR}/${QWEN4_SUBDIR}"
}

# Copies the model folders from QWEN4_MODELS_SOURCE to the models root on local disk, so the twenty-odd model loads read local disk and
# not object storage. Sizes are checked here; download's verify checks sha256 next.
stage_localize() {
    if [[ -z "$MODELS_SOURCE" ]]; then echo "localize: QWEN4_MODELS_SOURCE is unset; the models root ${MODELS_DIR} is used as it is"; return 0; fi
    [[ -d "${MODELS_SOURCE}/${QWEN4_SUBDIR}" ]] || fail "no ${QWEN4_SUBDIR} under ${MODELS_SOURCE}; run the fetch stage on the volume first"
    local sub manifest name size sha need=0 avail started
    local -a subs=("$QWEN4_SUBDIR")
    if [[ -d "${MODELS_SOURCE}/qwen4exp-q8" ]]; then subs+=(qwen4exp-q8); fi
    started="$(date +%s)"
    for sub in "${subs[@]}"; do
        if [[ "$sub" == "$QWEN4_SUBDIR" ]]; then manifest="$Q4_FILES"; else manifest="$Q8_FILES"; fi
        while read -r name size sha; do
            if [[ "$(stat -c %s "${MODELS_DIR}/${sub}/${name}" 2>/dev/null || echo 0)" != "$size" ]]; then need=$(( need + size )); fi
        done <<< "$manifest"
    done
    mkdir -p "$MODELS_DIR"
    avail="$(df -B1 --output=avail "$MODELS_DIR" | tail -1)"
    [[ "$avail" -ge $(( need + (10 << 30) )) ]] || fail "localize needs $(( need >> 30 )) GiB plus 10 GiB spare on ${MODELS_DIR}; $(( avail >> 30 )) GiB is free (raise the container disk)"
    for sub in "${subs[@]}"; do
        if [[ "$sub" == "$QWEN4_SUBDIR" ]]; then manifest="$Q4_FILES"; else manifest="$Q8_FILES"; fi
        mkdir -p "${MODELS_DIR}/${sub}"
        while read -r name size sha; do
            if [[ "$(stat -c %s "${MODELS_DIR}/${sub}/${name}" 2>/dev/null || echo 0)" == "$size" ]]; then echo "present: ${sub}/${name}"; continue; fi
            [[ -f "${MODELS_SOURCE}/${sub}/${name}" ]] || fail "${MODELS_SOURCE}/${sub}/${name} is missing; run the fetch stage again"
            echo "copying ${sub}/${name} (${size} bytes)"
            cp "${MODELS_SOURCE}/${sub}/${name}" "${MODELS_DIR}/${sub}/${name}.part" && mv "${MODELS_DIR}/${sub}/${name}.part" "${MODELS_DIR}/${sub}/${name}" \
                || fail "copying ${name} failed"
        done <<< "$manifest"
        verify_files "${MODELS_DIR}/${sub}" "$manifest" size || fail "${sub} does not match its pins after the copy"
    done
    echo "localize ok in $(( $(date +%s) - started )) s: ${MODELS_DIR}"
}

stage_ptx_check() {
    "${REPO_ROOT}/src/HartsyInference.Cuda/Kernels/check_ptx_isa.sh" > "$(stage_dir ptx)/check.log" 2>&1 || fail "a shipped PTX file is not ISA 9.0"
    echo "ptx ok: ISA 9.0 throughout"
}

# Counts a TRX's outcomes; fails on a failed test or a test skipped for want of CUDA (or of a second device when two are visible).
trx_check() {   # trx_check <trx> <gpu count>
    python3 - "$1" "$2" <<'PY'
import sys, xml.etree.ElementTree as ET
ns = {"t": "http://microsoft.com/schemas/VisualStudio/TeamTest/2010"}
root = ET.parse(sys.argv[1]).getroot()
two = int(sys.argv[2]) >= 2
counts, bad = {}, []
for r in root.iterfind(".//t:UnitTestResult", ns):
    outcome = r.get("outcome")
    counts[outcome] = counts.get(outcome, 0) + 1
    text = " ".join((e.text or "") for e in r.iter() if e.tag.endswith(("Message", "StdOut")))
    if outcome == "Failed":
        bad.append(f"failed: {r.get('testName')}")
    elif outcome == "NotExecuted" and ("no usable CUDA" in text or (two and "fewer than" in text and "CUDA" in text)):
        bad.append(f"skipped for want of CUDA: {r.get('testName')}: {text.strip()[:160]}")
print("outcomes:", counts)
for b in bad:
    print("  " + b)
sys.exit(1 if bad or not counts else 0)
PY
}

stage_gpu_lane() {
    require_cmd dotnet nvidia-smi
    local dir count status=0
    dir="$(stage_dir gpu-lane)"
    count="$(gpu_count)"
    (cd "$REPO_ROOT" && dotnet test tests/HartsyInference.LLM.Tests -c Release -f net10.0 --no-build \
        --filter "FullyQualifiedName~Qwen4|FullyQualifiedName~SsmDeltaPrefillGateGpuTests" \
        --logger "trx;LogFileName=${dir}/llm.trx" --logger "console;verbosity=normal") > "${dir}/llm.log" 2>&1 || status=$?
    trx_check "${dir}/llm.trx" "$count" | tee "${dir}/llm.summary" || fail "LLM.Tests Qwen4 lane (exit ${status}); see ${dir}/llm.log"
    status=0
    (cd "$REPO_ROOT" && dotnet test tests/HartsyInference.Engine.Tests -c Release -f net10.0 --no-build \
        --filter "FullyQualifiedName~Qwen4&FullyQualifiedName!~Qwen4RealWeightsGpuTests" \
        --logger "trx;LogFileName=${dir}/engine.trx" --logger "console;verbosity=normal") > "${dir}/engine.log" 2>&1 || status=$?
    trx_check "${dir}/engine.trx" "$count" | tee "${dir}/engine.summary" || fail "Engine.Tests Qwen4 lane (exit ${status}); see ${dir}/engine.log"
    echo "gpu lane ok on ${count} GPU(s)"
}

# Clones llama.cpp, checks out QWEN4_LLAMA_REF and builds the given targets; the logs go to <dir>.
llama_build() {   # llama_build <dir> <target> [target ...]
    local dir="$1"
    shift
    if [[ ! -d "${LLAMA_DIR}/.git" ]]; then git clone https://github.com/ggml-org/llama.cpp "$LLAMA_DIR"; fi
    # The ref as the remote has it now, so a rerun on any branch builds its latest commit; an abbreviated commit id cannot be
    # fetched by name, so it falls back to a full fetch.
    if git -C "$LLAMA_DIR" fetch --quiet origin "$LLAMA_REF" 2>/dev/null; then
        git -C "$LLAMA_DIR" checkout --quiet --detach FETCH_HEAD || fail "checking out llama.cpp '${LLAMA_REF}' failed"
    else
        git -C "$LLAMA_DIR" fetch --quiet origin && git -C "$LLAMA_DIR" checkout --quiet --detach "$LLAMA_REF" \
            || fail "llama.cpp ref '${LLAMA_REF}' could not be fetched or checked out"
    fi
    git -C "$LLAMA_DIR" log -1 --format='%H %cs %s' | tee "${dir}/llama_commit.txt"
    cmake -S "$LLAMA_DIR" -B "${LLAMA_DIR}/build" -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=native \
        -DLLAMA_CURL=OFF > "${dir}/cmake.log" 2>&1 || fail "llama.cpp configure failed; see ${dir}/cmake.log"
    cmake --build "${LLAMA_DIR}/build" -j "$(nproc)" --target "$@" > "${dir}/build.log" 2>&1 \
        || fail "llama.cpp build failed; see ${dir}/build.log"
}

stage_llama() {
    require_cmd git cmake nvcc curl python3
    require_gguf
    local dir
    dir="$(stage_dir llama)"
    llama_build "$dir" llama-server llama-bench
    llama_placement "$(manifest_bytes "$Q4_FILES")"
    llama_references "$GGUF" "$dir" "q4"
    echo "llama-bench (${LLAMA_WHERE}):"
    env "${LLAMA_ENV[@]}" "${LLAMA_DIR}/build/bin/llama-bench" -m "$GGUF" -ngl 999 "${LLAMA_ARGS[@]}" -p 512 -n 128 -o md 2>&1 \
        | tee "${dir}/llama_bench_q4.md"
}

# Starts llama-server where llama_placement put it, writes the greedy reference, the forced self-rescoring and the tokenizer ids, and
# stops it.
llama_references() {   # llama_references <gguf> <dir> <tag>
    local gguf="$1" dir="$2" tag="$3" name server="http://127.0.0.1:${LLAMA_PORT}"
    echo "llama.cpp (${tag}) on ${LLAMA_WHERE}" | tee "${dir}/llama_placement_${tag}.txt"
    env "${LLAMA_ENV[@]}" "${LLAMA_DIR}/build/bin/llama-server" -m "$gguf" -ngl 999 "${LLAMA_ARGS[@]}" -c 8192 -np 1 --host 127.0.0.1 \
        --port "$LLAMA_PORT" > "${dir}/llama_server_${tag}.log" 2>&1 &
    BACKGROUND_PIDS+=($!)
    local pid=$!
    wait_http "${server}/health" 900 || fail "llama-server did not come up; see ${dir}/llama_server_${tag}.log"
    for name in "${PROMPT_NAMES[@]}"; do
        python3 "${PYREF}/llamacpp_reference.py" --server "$server" --text "${PROMPTS[$name]}" --tokens "$TOKENS" \
            --out "${dir}/llama_${tag}_${name}.json" || fail "llama.cpp reference for ${name}"
    done
    # The reference's own floor: one token per request at the greedy run's contexts, against the batched greedy run.
    python3 "${PYREF}/llamacpp_reference.py" --server "$server" --force-from "${dir}/llama_${tag}_prose.json" --tokens "$TOKENS" \
        --out "${dir}/llama_${tag}_prose_forced.json" 2> /dev/null || fail "llama.cpp forced rescoring"
    python3 "${PYREF}/llamacpp_reference.py" --server "$server" --tokenize "${PYREF}/tokenizer_cases.json" \
        --out "${dir}/llama_${tag}_tokenizer.json" || fail "llama.cpp tokenizer ids"
    kill "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
    python3 "${PYREF}/compare_probe.py" "${dir}/llama_${tag}_prose.json" "${dir}/llama_${tag}_prose_forced.json" \
        --out "${dir}/llama_${tag}_floor.json" > "${dir}/llama_${tag}_floor.txt" 2>&1 || true
    echo "llama.cpp references (${tag}) in ${dir}; its batched-vs-single floor: $(json_get "${dir}/llama_${tag}_floor.json" 'd["mean_abs_top1_logprob_delta"]') mean |top-1 logprob delta|"
}

stage_probe() {
    require_gguf
    local dir name failed=0 ref
    dir="$(stage_dir probe)"
    start_vram "${dir}/vram.csv"
    for name in "${PROMPT_NAMES[@]}"; do
        ref="${RUN_DIR}/llama/llama_q4_${name}.json"
        [[ -f "$ref" ]] || fail "no llama.cpp reference ${ref}; run the llama stage"
        probe_run "${dir}/engine_${name}_cached" QWEN4_FORCE_FROM="$ref" QWEN4_DECODE=cached || failed=$((failed + 1))
        probe_run "${dir}/engine_${name}_recompute" QWEN4_FORCE_FROM="$ref" QWEN4_DECODE=recompute || failed=$((failed + 1))
        json_get "$ref" 'd["prompt_ids"]' > "${dir}/ids_${name}.txt"
        probe_run "${dir}/engine_${name}_greedy" QWEN4_IDS_FILE="${dir}/ids_${name}.txt" || failed=$((failed + 1))
    done
    probe_run "${dir}/engine_prose_notf32" QWEN4_FORCE_FROM="${RUN_DIR}/llama/llama_q4_prose.json" \
        HARTSY_GPU_TEST_KNOBS="numerics.noTf32=true;numerics.sdpaNoTf32=true" || failed=$((failed + 1))
    echo "probe peak VRAM: $(peak_vram "${dir}/vram.csv")" | tee "${dir}/peak.txt"
    if [[ -f "${dir}/engine_prose_cached.json" ]]; then
        echo "baseline probe: $(json_get "${dir}/engine_prose_cached.json" '"%.2f tok/s cached decode, prefill %.0f ms for %d tokens, load %.1f s, placement %s" % (d["tokens_per_second"], d["prefill_ms"], d["prompt_tokens"], d["load_ms"] / 1000, (d.get("placement") or {}).get("mode"))')" \
            | tee -a "${dir}/peak.txt"
    fi
    [[ "$failed" -eq 0 ]] || fail "${failed} probe run(s) failed; see ${dir}"
}

stage_compare() {
    local dir name failed=0 p="${RUN_DIR}/probe" l="${RUN_DIR}/llama"
    dir="$(stage_dir compare)"
    : > "${dir}/results.tsv"
    for name in "${PROMPT_NAMES[@]}"; do
        compare "${dir}/vs_llama_${name}" "${l}/llama_q4_${name}.json" "${p}/engine_${name}_cached.json" \
            --cand-logits "${p}/engine_${name}_cached.f32" --min-top1 "$GATE_TOP1" --max-mean-kl "$GATE_KL" || failed=$((failed + 1))
        compare "${dir}/recompute_${name}" "${p}/engine_${name}_cached.json" "${p}/engine_${name}_recompute.json" \
            --ref-logits "${p}/engine_${name}_cached.f32" --cand-logits "${p}/engine_${name}_recompute.f32" --max-mean-kl "$GATE_SELF_KL" \
            || failed=$((failed + 1))
        compare "${dir}/greedy_${name}" "${l}/llama_q4_${name}.json" "${p}/engine_${name}_greedy.json" || true   # reported only
    done
    compare "${dir}/notf32_prose" "${p}/engine_prose_cached.json" "${p}/engine_prose_notf32.json" \
        --ref-logits "${p}/engine_prose_cached.f32" --cand-logits "${p}/engine_prose_notf32.f32" || true   # reported only
    [[ "$failed" -eq 0 ]] || fail "${failed} gated comparison(s) failed; see ${dir}/results.tsv"
    echo "compare ok: every gate held"
}

stage_tokenizer() {
    require_gguf
    local dir
    dir="$(stage_dir tokenizer)"
    real_facts "${dir}/tokenizer.log" 1 "FullyQualifiedName~Qwen4RealWeightsGpuTests.Tokenizer_MatchesReferenceIds" \
        QWEN4_TOKENIZE_REF="${RUN_DIR}/llama/llama_q4_tokenizer.json" QWEN4_TOKENIZE_OUT="${dir}/tokenizer.json" \
        || fail "the engine's tokenizer differs from llama.cpp's; see ${dir}/tokenizer.log"
}

stage_chat() {
    require_gguf
    local dir
    dir="$(stage_dir chat)"
    start_vram "${dir}/vram.csv"
    real_facts "${dir}/chat.log" 1 "FullyQualifiedName~Qwen4RealWeightsGpuTests.Chat_ThroughTextService" \
        QWEN4_CHAT_OUT="${dir}/chat.txt" || fail "the chat fact failed; see ${dir}/chat.log"
    echo "chat peak VRAM: $(peak_vram "${dir}/vram.csv")" | tee "${dir}/peak.txt"
}

stage_split() {
    require_gguf
    local dir name failed=0
    dir="$(stage_dir split)"
    if [[ "$(gpu_count)" -lt 2 ]]; then echo "SKIPPED: one GPU visible" | tee "${dir}/SKIPPED"; return 0; fi
    start_vram "${dir}/vram.csv"
    # Placement "split" on one device goes through the planner, which records the split it chose.
    for name in prose chat; do
        probe_run "${dir}/engine_${name}_split" QWEN4_DEVICE=cuda:0 QWEN4_PLACEMENT=split \
            QWEN4_FORCE_FROM="${RUN_DIR}/llama/llama_q4_${name}.json" || { failed=$((failed + 1)); continue; }
        [[ "$(placement_of "${dir}/engine_${name}_split.json")" == Split ]] || { echo "  ${name}: the planner did not split"; failed=$((failed + 1)); }
        [[ "$(stages_of "${dir}/engine_${name}_split.json")" -ge 2 ]] || { echo "  ${name}: the split runs on one device"; failed=$((failed + 1)); }
        compare "${dir}/split_vs_single_${name}" "${RUN_DIR}/probe/engine_${name}_cached.json" "${dir}/engine_${name}_split.json" \
            --ref-logits "${RUN_DIR}/probe/engine_${name}_cached.f32" --cand-logits "${dir}/engine_${name}_split.f32" \
            --max-mean-kl "$GATE_SELF_KL" || failed=$((failed + 1))
    done
    # A composite device key ("cuda:0+cuda:1") loads the split directly, without the planner, so it has no planner record: check
    # the stages instead.
    if probe_run "${dir}/engine_prose_composite" QWEN4_DEVICE="cuda:0+cuda:1" QWEN4_FORCE_FROM="${RUN_DIR}/llama/llama_q4_prose.json"; then
        [[ "$(stages_of "${dir}/engine_prose_composite.json")" -eq 2 ]] || { echo "  composite key: not split over two devices"; failed=$((failed + 1)); }
        compare "${dir}/composite_vs_single_prose" "${RUN_DIR}/probe/engine_prose_cached.json" "${dir}/engine_prose_composite.json" \
            --ref-logits "${RUN_DIR}/probe/engine_prose_cached.f32" --cand-logits "${dir}/engine_prose_composite.f32" \
            --max-mean-kl "$GATE_SELF_KL" || failed=$((failed + 1))
    else
        failed=$((failed + 1))
    fi
    real_facts "${dir}/chat_split.log" 1 "FullyQualifiedName~Qwen4RealWeightsGpuTests.Chat_ThroughTextService" \
        QWEN4_DEVICE=cuda:0 QWEN4_PLACEMENT=split QWEN4_CHAT_OUT="${dir}/chat_split.txt" || failed=$((failed + 1))
    grep -q "planned: Split" "${dir}/chat_split.txt" 2>/dev/null || { echo "  the chat fact did not run on a planned split"; failed=$((failed + 1)); }
    echo "split peak VRAM: $(peak_vram "${dir}/vram.csv")" | tee "${dir}/peak.txt"
    [[ "$failed" -eq 0 ]] || fail "${failed} split check(s) failed; see ${dir}"
}

stage_offload() {
    require_gguf
    local dir name failed=0
    dir="$(stage_dir offload)"
    start_vram "${dir}/vram.csv"
    start_ballast "$BALLAST_FREE_MIB" 0 "${dir}/ballast_single.log"
    for name in prose chat; do
        probe_run "${dir}/engine_${name}_offload" QWEN4_PLACEMENT=offload QWEN4_FORCE_FROM="${RUN_DIR}/llama/llama_q4_${name}.json" \
            || { failed=$((failed + 1)); continue; }
        [[ "$(placement_of "${dir}/engine_${name}_offload.json")" == Offload ]] || { echo "  ${name}: not placed as Offload"; failed=$((failed + 1)); }
        json_get "${dir}/engine_${name}_offload.json" '"\n".join("  offload: " + o["description"] for o in d.get("offload") or []) or "  no offload rows"'
        compare "${dir}/offload_vs_resident_${name}" "${RUN_DIR}/probe/engine_${name}_cached.json" "${dir}/engine_${name}_offload.json" \
            --ref-logits "${RUN_DIR}/probe/engine_${name}_cached.f32" --cand-logits "${dir}/engine_${name}_offload.f32" \
            --max-mean-kl "$GATE_OFFLOAD_KL" || failed=$((failed + 1))
    done
    # The default placement must find the offload on its own when the card is short. Only GPU 0 is visible to it: with a free second
    # GPU the default prefers a split, which the split stage covers.
    real_facts "${dir}/chat_auto.log" 1 "FullyQualifiedName~Qwen4RealWeightsGpuTests.Chat_ThroughTextService" \
        CUDA_VISIBLE_DEVICES=0 QWEN4_CHAT_OUT="${dir}/chat_auto.txt" || failed=$((failed + 1))
    grep -q "planned: Offload" "${dir}/chat_auto.txt" 2>/dev/null || { echo "  the default placement did not plan Offload under the ballast"; failed=$((failed + 1)); }
    stop_ballast
    if [[ "$(gpu_count)" -ge 2 ]]; then
        # Split + offload: both GPUs together must be short of the model (BALLAST_SPLIT_FREE_MIB each), or the split holds every
        # expert and nothing is offloaded.
        start_ballast "$BALLAST_SPLIT_FREE_MIB" 0,1 "${dir}/ballast_split.log"
        if probe_run "${dir}/engine_prose_split_offload" QWEN4_DEVICE="cuda:0+cuda:1" QWEN4_FORCE_FROM="${RUN_DIR}/llama/llama_q4_prose.json"; then
            [[ "$(stages_of "${dir}/engine_prose_split_offload.json")" -eq 2 ]] || { echo "  split + offload: not split over two devices"; failed=$((failed + 1)); }
            [[ "$(offload_rows_of "${dir}/engine_prose_split_offload.json")" -ge 1 ]] || { echo "  split + offload: no expert offload attached"; failed=$((failed + 1)); }
            json_get "${dir}/engine_prose_split_offload.json" '"\n".join("  split offload: " + o["description"] for o in d.get("offload") or []) or "  no offload rows"'
            compare "${dir}/split_offload_vs_resident_prose" "${RUN_DIR}/probe/engine_prose_cached.json" "${dir}/engine_prose_split_offload.json" \
                --ref-logits "${RUN_DIR}/probe/engine_prose_cached.f32" --cand-logits "${dir}/engine_prose_split_offload.f32" \
                --max-mean-kl "$GATE_OFFLOAD_KL" || failed=$((failed + 1))
        else
            failed=$((failed + 1))
        fi
        stop_ballast
    fi
    echo "offload peak VRAM (ballast included): $(peak_vram "${dir}/vram.csv")" | tee "${dir}/peak.txt"
    [[ "$failed" -eq 0 ]] || fail "${failed} offload check(s) failed; see ${dir}"
}

# One CLI run: cli_case <name> <expect: ok|refuse> <grep pattern or -> [text arguments...]
cli_case() {
    local name="$1" expect="$2" pattern="$3" status=0 started
    shift 3
    started="$(date +%s)"
    cli text "$@" > "${CLI_DIR}/${name}.log" 2>&1 || status=$?
    local secs=$(( $(date +%s) - started )) rate
    rate="$(grep -o 'decode_tok_s [0-9.]*' "${CLI_DIR}/${name}.log" | tail -1 || true)"
    local ok=1
    if [[ "$expect" == ok ]]; then
        [[ "$status" -eq 0 ]] || ok=0
    else
        [[ "$status" -ne 0 ]] || ok=0
    fi
    [[ "$pattern" == - ]] || grep -qiE "$pattern" "${CLI_DIR}/${name}.log" || ok=0
    printf '%s\t%s\texit %s\t%ss\t%s\n' "$name" "$([[ $ok -eq 1 ]] && echo pass || echo FAIL)" "$status" "$secs" "${rate:-}" | tee -a "${CLI_DIR}/results.tsv"
    [[ "$ok" -eq 1 ]]
}

stage_cli() {
    require_gguf
    write_settings
    CLI_DIR="$(stage_dir cli)"
    : > "${CLI_DIR}/results.tsv"
    local failed=0
    cli_case catalog_id ok "canberra" -m qwen4exp --device cuda:0 --no-thinking --max-tokens 48 \
        "What is the capital city of Australia? Answer in one word." || failed=$((failed + 1))
    cli_case model_path ok "decode_tok_s" --model-path "$GGUF" --device cuda:0 --no-thinking --max-tokens 200 \
        "Write a short paragraph about lighthouses." || failed=$((failed + 1))
    cli_case thinking_low ok - -m qwen4exp --device cuda:0 --thinking --reasoning-effort low --max-tokens 512 \
        "Is 91 a prime number? Answer yes or no, then one reason." || failed=$((failed + 1))
    cli_case system_prompt ok - -m qwen4exp --device cuda:0 --no-thinking --system "You answer only in French." --max-tokens 48 \
        "What colour is the sky on a clear day?" || failed=$((failed + 1))
    local i
    for i in 1 2; do
        cli_case "seeded_${i}" ok - -m qwen4exp --device cuda:0 --no-thinking --temperature 0.8 --top-p 0.95 --seed 1234 --max-tokens 64 \
            "Invent a name for a coffee shop and say why in one sentence." || failed=$((failed + 1))
    done
    # Reported, not gated: the same seed should give the same text (the footer's rate differs run to run).
    if diff <(grep -v 'decode_tok_s\|stopped_on\|ttft_ms\|prompt_tok_s' "${CLI_DIR}/seeded_1.log") <(grep -v 'decode_tok_s\|stopped_on\|ttft_ms\|prompt_tok_s' "${CLI_DIR}/seeded_2.log") > /dev/null; then
        echo "seeded sampling: the two runs agree" | tee -a "${CLI_DIR}/results.tsv"
    else
        echo "seeded sampling: the two runs DIFFER (reported, not gated)" | tee -a "${CLI_DIR}/results.tsv"
    fi
    python3 - "${CLI_DIR}/long_prompt.txt" <<'PY'
import sys
filler = " ".join(f"Note {i}: the weather station in district {i} reported light wind and a clear sky." for i in range(530))
open(sys.argv[1], "w", encoding="utf-8").write("Remember this: the secret code word is PELICAN-42.\n\n" + filler +
    "\n\nWhat is the secret code word given at the very start? Reply with the code word only.")
PY
    cli_case long_prompt_file ok "pelican" -m qwen4exp --device cuda:0 --no-thinking --max-tokens 24 --prompt-file "${CLI_DIR}/long_prompt.txt" \
        "ignored" || failed=$((failed + 1))
    python3 -c 'import base64, sys; sys.path.insert(0, sys.argv[2]); import qwen4_api_check as a; open(sys.argv[1], "wb").write(base64.b64decode(a.pixel_png()))' \
        "${CLI_DIR}/pixel.png" "${REPO_ROOT}/scripts"
    # The mmproj sits beside the model (the catalog layout), so the image is answered: the solid grey image is named, a refusal fails.
    cli_case image_answer ok "gr[ae]y" -m qwen4exp --device cuda:0 --no-thinking --image "${CLI_DIR}/pixel.png" --max-tokens 32 \
        "What colour is this image? Answer in one word." || failed=$((failed + 1))
    if [[ "$(gpu_count)" -ge 2 ]]; then
        cli_case split ok "canberra" -m qwen4exp --device "cuda:0+cuda:1" --no-thinking --max-tokens 48 \
            "What is the capital city of Australia? Answer in one word." || failed=$((failed + 1))
    fi
    [[ "$failed" -eq 0 ]] || fail "${failed} CLI case(s) failed; see ${CLI_DIR}/results.tsv"
}

stage_api() {
    require_gguf
    require_cmd curl
    local dir status=0 server="http://127.0.0.1:${API_PORT}"
    dir="$(stage_dir api)"
    start_vram "${dir}/vram.csv"
    ASPNETCORE_URLS="$server" dotnet "$(built_dll src/HartsyInference.API HartsyInference.API)" > "${dir}/server.log" 2>&1 &
    BACKGROUND_PIDS+=($!)
    wait_http "${server}/health" 120 || fail "the API did not come up; see ${dir}/server.log"
    python3 "${REPO_ROOT}/scripts/qwen4_api_check.py" --server "$server" --model "$GGUF" --out "${dir}/api.json" \
        --soak "${QWEN4_SOAK:-20}" --max-growth-mib "${QWEN4_SOAK_MAX_GROWTH_MIB:-512}" --long "${QWEN4_LONG:-8000,32000}" \
        2>&1 | tee "${dir}/api.log" || status=1
    local before after
    curl -fsS "${server}/admin/memory" > "${dir}/memory_before.json" 2>/dev/null || true
    before="$(gpu_used_mib)"   # every GPU: on cards too small for the model the default placement splits it
    curl -fsS -X POST -H 'Content-Type: application/json' -d '{}' "${server}/admin/memory/free" > "${dir}/memory_free.json" 2>&1 \
        || { echo "  /admin/memory/free failed"; status=1; }
    sleep 5
    after="$(gpu_used_mib)"
    echo "memory free: the GPUs used ${before} MiB before, ${after} MiB after" | tee -a "${dir}/api.log"
    # The Q4_K_M weights alone are about 31 GiB on the devices; giving most of that back is the check.
    [[ $(( before - after )) -ge 20000 ]] || { echo "  /admin/memory/free gave back less than 20000 MiB"; status=1; }
    echo "api peak VRAM: $(peak_vram "${dir}/vram.csv")" | tee "${dir}/peak.txt"
    [[ "$status" -eq 0 ]] || fail "API checks failed; see ${dir}/api.log"
}

stage_hf_reference() {
    local kind="${QWEN4_HF:-}" repo revision dir venv hf_dir name failed=0
    case "$kind" in
        bf16) repo="$HF_BF16_REPO"; revision="$HF_BF16_REVISION" ;;
        fp8)  repo="$HF_FP8_REPO";  revision="$HF_FP8_REVISION" ;;
        *) fail "set QWEN4_HF=bf16 (about 114 GB; two 80 GB GPUs) or QWEN4_HF=fp8 (about 60 GB; compute capability 8.9 or newer)" ;;
    esac
    require_cmd hf python3
    # device_map=auto puts what the GPUs cannot hold in host RAM: slow, but it runs, if the host has the room.
    local need_gb gpu_gb host_gb
    if [[ "$kind" == bf16 ]]; then need_gb=120; else need_gb=66; fi
    gpu_gb=$(( $(gpu_mib all) / 1024 ))
    host_gb="$(awk '/MemAvailable/ { print int($2 / 1048576) }' /proc/meminfo)"
    if [[ "$gpu_gb" -lt "$need_gb" ]]; then
        [[ "$host_gb" -ge $(( need_gb - gpu_gb + 32 )) ]] || fail "the ${kind} release needs about ${need_gb} GB; the GPUs have ${gpu_gb} GB and \
${host_gb} GB of host RAM is free, short of the $(( need_gb - gpu_gb + 32 )) GB the rest needs"
        echo "note: about $(( need_gb - gpu_gb )) GB of the ${kind} release will run from host RAM (slow)"
    fi
    dir="$(stage_dir "hf-${kind}")"
    hf_dir="$(realpath -m "${QWEN4_HF_DIR:-${DEFAULT_ROOT}/hf/$(basename "$repo")}")"
    venv="${DEFAULT_ROOT}/venv-qwen4-ref"
    if [[ ! -x "${venv}/bin/python" ]]; then
        python3 -m venv --system-site-packages "$venv"   # reuses the image's CUDA torch
        "${venv}/bin/pip" install --quiet "transformers @ git+https://github.com/huggingface/transformers@${TRANSFORMERS_PIN}" \
            accelerate safetensors numpy || fail "installing the pinned transformers failed"
    fi
    "${venv}/bin/python" -c 'import torch, transformers; print("torch", torch.__version__, "cuda", torch.cuda.is_available(), "transformers", transformers.__version__)' \
        | tee "${dir}/versions.txt"
    hf download "$repo" --revision "$revision" --local-dir "$hf_dir" > "${dir}/download.log" 2>&1 || fail "hf download ${repo}; see ${dir}/download.log"
    for name in "${PROMPT_NAMES[@]}"; do
        "${venv}/bin/python" "${PYREF}/dump_real_reference.py" "$hf_dir" --force-from "${RUN_DIR}/llama/llama_q4_${name}.json" \
            --tokens "$TOKENS" --out "${dir}/hf_${name}.json" --logits-out "${dir}/hf_${name}.f32" > "${dir}/hf_${name}.log" 2>&1 \
            || { echo "  transformers run for ${name} failed; see ${dir}/hf_${name}.log"; failed=$((failed + 1)); continue; }
        # The same metric both ways: KL from each GGUF runtime's top-20 to the full-precision release.
        compare "${dir}/llama_vs_hf_${name}" "${RUN_DIR}/llama/llama_q4_${name}.json" "${dir}/hf_${name}.json" --cand-logits "${dir}/hf_${name}.f32" || true
        compare "${dir}/engine_vs_hf_${name}" "${RUN_DIR}/probe/engine_${name}_cached.json" "${dir}/hf_${name}.json" --cand-logits "${dir}/hf_${name}.f32" || true
        # Reported only, not gated: the engine's full-vocabulary KL to the release (llama.cpp writes no logits file to match it).
        compare "${dir}/engine_full_vs_hf_${name}" "${dir}/hf_${name}.json" "${RUN_DIR}/probe/engine_${name}_cached.json" \
            --ref-logits "${dir}/hf_${name}.f32" --cand-logits "${RUN_DIR}/probe/engine_${name}_cached.f32" || true
        local llama_kl engine_kl
        llama_kl="$(json_get "${dir}/llama_vs_hf_${name}.json" 'd["mean_kl"]' 2>/dev/null || echo None)"
        engine_kl="$(json_get "${dir}/engine_vs_hf_${name}.json" 'd["mean_kl"]' 2>/dev/null || echo None)"
        if [[ "$llama_kl" == None || "$engine_kl" == None ]]; then
            echo "  ${name}: NO DATA: a KL is missing (llama.cpp ${llama_kl}, engine ${engine_kl}); see ${dir}" | tee -a "${dir}/gate.txt"
            failed=$((failed + 1))
        elif python3 -c 'import sys; e, l, r, s = map(float, sys.argv[1:]); sys.exit(0 if e <= r * l + s else 1)' \
            "$engine_kl" "$llama_kl" "$GATE_HF_RATIO" "$GATE_HF_SLACK"; then
            echo "  ${name}: engine KL to HF ${engine_kl} <= ${GATE_HF_RATIO} x llama.cpp's ${llama_kl} + ${GATE_HF_SLACK}" | tee -a "${dir}/gate.txt"
        else
            echo "  ${name}: GATE FAILED: engine KL to HF ${engine_kl} > ${GATE_HF_RATIO} x llama.cpp's ${llama_kl} + ${GATE_HF_SLACK}" | tee -a "${dir}/gate.txt"
            failed=$((failed + 1))
        fi
    done
    [[ "$failed" -eq 0 ]] || fail "${failed} HF reference check(s) failed; see ${dir}"
}

stage_q8() {
    require_cmd hf
    require_gguf
    local dir q8_dir name failed=0 q8
    dir="$(stage_dir q8)"
    q8_dir="$(realpath -m "${QWEN4_Q8_DIR:-${MODELS_DIR}/qwen4exp-q8}")"
    if ! verify_files "$q8_dir" "$Q8_FILES" size > /dev/null; then
        hf download "$GGUF_REPO" --revision "$GGUF_REVISION" --local-dir "$q8_dir" --include "Qwen4-35B-A3B-Q8_0-*" \
            > "${dir}/download.log" 2>&1 || fail "hf download of the Q8_0 shards; see ${dir}/download.log"
    fi
    verify_files "$q8_dir" "$Q8_FILES" "${QWEN4_VERIFY:-sha256}" || fail "the Q8_0 files do not match their pins"
    q8="${q8_dir}/Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf"
    [[ -x "${LLAMA_DIR}/build/bin/llama-server" ]] || fail "run the llama stage first"
    llama_placement "$(manifest_bytes "$Q8_FILES")"
    llama_references "$q8" "$dir" "q8"
    env "${LLAMA_ENV[@]}" "${LLAMA_DIR}/build/bin/llama-bench" -m "$q8" -ngl 999 "${LLAMA_ARGS[@]}" -p 512 -n 128 -o md \
        > "${dir}/llama_bench_q8.md" 2>&1 || true
    : > "${dir}/results.tsv"
    for name in prose chat; do
        probe_run "${dir}/engine_q8_${name}_cached" QWEN4_GGUF_PATH="$q8" QWEN4_FORCE_FROM="${dir}/llama_q8_${name}.json" \
            || { failed=$((failed + 1)); continue; }
        compare "${dir}/q8_vs_llama_q8_${name}" "${dir}/llama_q8_${name}.json" "${dir}/engine_q8_${name}_cached.json" \
            --cand-logits "${dir}/engine_q8_${name}_cached.f32" --min-top1 "$GATE_TOP1" --max-mean-kl "$GATE_KL" || failed=$((failed + 1))
    done
    [[ "$failed" -eq 0 ]] || fail "${failed} Q8_0 check(s) failed; see ${dir}"
}

# ----------------------------------------------------------------------------------------------- speed: three commits
# Times three commits of the engine (QWEN4_SPEED_A/B/C) on one GPU with the same prompt, then llama.cpp's llama-bench on the same card.
# Each commit is its own git worktree, so the running script file is never replaced under bash. Runs B and C are teacher-forced on A's
# tokens and compared with it; two profiled runs give the stage tables. Every step rewrites speed/summary.txt, which collect includes.
SPEED_SHA_A="${QWEN4_SPEED_A:-5e765da65}"
SPEED_SHA_B="${QWEN4_SPEED_B:-c401d46a3}"
SPEED_SHA_C="${QWEN4_SPEED_C:-HEAD}"   # the checked-out branch head; its hash is in speed/C_*.commit.txt
SPEED_STEPS="${QWEN4_SPEED_TOKENS:-160}"
SPEED_PROFILE_FROM="${QWEN4_SPEED_PROFILE_FROM:-96}"
SPEED_IDS="248045,8678,198,24342,286,4879,369,716,310,1496,13,248046,198,248045,846,198,7734,264,12654,709,310,10562,1330,10300,10278,11140,13,361,26003,29,248046,198,248045,74455,198,248068"

speed_summarize() {   # speed_summarize: rewrites speed/summary.txt from every probe JSON, stage table and comparison there
    local dir
    dir="$(stage_dir speed)"
    python3 - "$dir" "$SPEED_PROFILE_FROM" > "${dir}/summary.txt" <<'PY'
import glob, json, os, re, sys
d, profile_from = sys.argv[1], int(sys.argv[2])
def mean(xs): return sum(xs) / len(xs) if xs else float("nan")
def text(name):
    path = os.path.join(d, name)
    return open(path, encoding="utf-8").read().strip() if os.path.exists(path) else ""
for path in sorted(glob.glob(os.path.join(d, "*.json"))):
    tag = os.path.basename(path)[:-5]
    try:
        r = json.load(open(path, encoding="utf-8"))
    except ValueError:
        continue
    if "load_ms" not in r:
        continue
    ms = [s["ms"] for s in r["steps"]]
    placement = r.get("placement") or {}
    print(f"== {tag}: {r['new_tokens']} steps, forced from {r.get('forced_from')}, knobs {r.get('knobs')}")
    print(f"   ms/token steps 1-31 {mean(ms[1:32]):.1f}, steps 96-159 {mean(ms[96:160]):.1f}, all decode {r.get('ms_per_token') or float('nan'):.1f}; "
          f"prefill {r['prefill_ms']:.0f} ms ({r['prompt_tokens']} tokens); load {r['load_ms'] / 1000:.1f} s")
    print(f"   placement {placement.get('mode')}, expert budget {placement.get('expert_budget_bytes', 0) / 1048576:.0f} MiB, "
          f"offload rows {len(r.get('offload') or [])}; {text(tag + '.peak.txt')}; stage peak MiB {r.get('stage_peak_used_mib')}")
    for o in r.get("offload") or []:
        print(f"   offload: {o['description']} (resident {o['resident_rows']}, streamed {o['streamed_rows']}, host {o['host_rows']})")
    print(f"   first decoded ids {r['decoded_ids'][:16]}")
for path in sorted(glob.glob(os.path.join(d, "*.stages.tsv"))):
    body = open(path, encoding="utf-8").read()
    m = re.search(r"over the (\d+) step", body)
    n = int(m.group(1)) if m else 0
    print(f"== stage table {os.path.basename(path)[:-11]} ({n} steps from step {profile_from}; the scopes sync, so slower than unprofiled)")
    print("   stage\tcalls\ttotal_ms\tms_per_token")
    for line in body.splitlines():
        f = line.split("\t")
        if len(f) == 3 and re.fullmatch(r"\d+", f[1]) and re.fullmatch(r"[\d.]+", f[2]):
            print(f"   {f[0]}\t{f[1]}\t{f[2]}\t{float(f[2]) / n:.2f}" if n else f"   {line}")
if text("results.tsv"):
    print("== comparisons (name, steps, top-1 excl. ties, flips, near-ties, mean KL, max KL, KL kind, first argmax split, gates)")
    print(text("results.tsv"))
for name in ("llama_flags.txt", "llama_bench.md"):
    if text(name):
        print(f"== {name}")
        print(text(name))
PY
}

speed_tree() {   # speed_tree <A|B|C>: the commit as its own worktree with the engine tests built; prints the folder
    local var="SPEED_SHA_$1" tree
    tree="${DEFAULT_ROOT}/speed-$1"
    [[ -d "$tree" ]] || git -C "$REPO_ROOT" worktree add --detach "$tree" "${!var}" >&2 || return 1
    if [[ ! -f "${tree}/.speed_built" ]]; then
        dotnet build "${tree}/tests/HartsyInference.Engine.Tests" -c Release -f net10.0 -nologo -v q > "${RUN_DIR}/speed/build_$1.log" 2>&1 || return 1
        touch "${tree}/.speed_built"
    fi
    echo "$tree"
}

speed_probe() {   # speed_probe <tag> <A|B|C> [VAR=value ...]: one cached greedy probe of that commit; the logits stay beside the JSON
    local tag="$1" key="$2" dir tree status=0
    shift 2
    require_gguf
    dir="$(stage_dir speed)"
    tree="$(speed_tree "$key")" || fail "building commit ${key} failed; see ${dir}/build_${key}.log"
    echo "commit ${key}: $(git -C "$tree" log -1 --format='%h %s')" | tee "${dir}/${tag}.commit.txt"
    # A container's memory cgroup counts the page cache of the model file the last run read, and the engine's host-RAM check reads the
    # cgroup's headroom, so the cached pages of the model files are dropped before each load.
    python3 -c 'import os, sys
for n in os.listdir(sys.argv[1]):
    fd = os.open(os.path.join(sys.argv[1], n), os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)' "$(dirname "$GGUF")"
    start_vram "${dir}/${tag}.vram.csv"
    ( REPO_ROOT="$tree"; probe_run "${dir}/${tag}" QWEN4_TOKENS="$SPEED_STEPS" QWEN4_DECODE=cached "$@" ) || status=$?
    echo "peak VRAM $(peak_vram "${dir}/${tag}.vram.csv")" > "${dir}/${tag}.peak.txt"
    speed_summarize
    [[ "$status" -eq 0 ]] || fail "the probe ${tag} failed; see ${dir}/${tag}.log"
}

speed_tokens() {   # speed_tokens: the variable that gives a run A's tokens, or the fixed prompt when A did not finish
    if [[ -f "${RUN_DIR}/speed/A_greedy.json" ]]; then echo "QWEN4_FORCE_FROM=${RUN_DIR}/speed/A_greedy.json"; else echo "QWEN4_IDS=${SPEED_IDS}"; fi
}

speed_compare() {   # speed_compare <B|C>: the run against A, full-vocabulary KL
    local dir="${RUN_DIR}/speed" key="$1"
    [[ -f "${dir}/A_greedy.f32" ]] || fail "no run A to compare ${key} with"
    # Without numpy (not installed on this pod on purpose), the stdlib script gives the same full-vocabulary result.
    if ! python3 -c 'import numpy' 2>/dev/null; then PYREF_COMPARE="${PYREF}/compare_logits_stdlib.py"; else PYREF_COMPARE="${PYREF}/compare_probe.py"; fi
    PYREF_COMPARE="$PYREF_COMPARE" compare "${dir}/${key}_vs_A" "${dir}/A_greedy.json" "${dir}/${key}_forced.json" \
        --ref-logits "${dir}/A_greedy.f32" --cand-logits "${dir}/${key}_forced.f32" || fail "the comparison ${key} vs A failed; see ${dir}/${key}_vs_A.txt"
    speed_summarize
}

stage_speed_a() { speed_probe A_greedy A QWEN4_IDS="$SPEED_IDS"; }
stage_speed_b() { speed_probe B_forced B "$(speed_tokens)"; speed_compare B; }
stage_speed_c() { speed_probe C_forced C "$(speed_tokens)"; speed_compare C; }
stage_speed_prof_c() { speed_probe C_profile C "$(speed_tokens)" QWEN4_PROFILE_FROM="$SPEED_PROFILE_FROM" HARTSY_GPU_TEST_KNOBS="diagnostics.stageProfile=true"; }
stage_speed_prof_a() { speed_probe A_profile A "$(speed_tokens)" QWEN4_PROFILE_FROM="$SPEED_PROFILE_FROM" HARTSY_GPU_TEST_KNOBS="diagnostics.stageProfile=true"; }

# llama.cpp's llama-bench on the one visible card. The model is larger than a 24 GB card, so the experts of some layers stay on the CPU:
# QWEN4_LLAMA_N_CPU_MOE (a list is tried in order), else 22, then 30 and 38 when the card runs out of memory. The flags used are recorded
# in llama_flags.txt.
stage_speed_llama() {
    require_cmd git cmake nvcc
    require_gguf
    local dir n status=1
    dir="$(stage_dir speed)"
    llama_build "$dir" llama-bench
    git -C "$LLAMA_DIR" log -1 --format='llama.cpp %H %cs' > "${dir}/llama_flags.txt"
    for n in ${QWEN4_LLAMA_N_CPU_MOE:-22 30 38}; do
        echo "llama-bench -m <Q4_K_M shard 1> -ngl 999 --n-cpu-moe ${n} -p 512 -n 128 -o md (GPU 0 only)" >> "${dir}/llama_flags.txt"
        if CUDA_VISIBLE_DEVICES=0 timeout 600 "${LLAMA_DIR}/build/bin/llama-bench" -m "$GGUF" -ngl 999 --n-cpu-moe "$n" -p 512 -n 128 -o md \
            > "${dir}/llama_bench.md" 2> "${dir}/llama_bench.err"; then status=0; break; fi
        echo "  n-cpu-moe ${n} failed: $(tail -n 2 "${dir}/llama_bench.err" | tr '\n' ' ')" >> "${dir}/llama_flags.txt"
    done
    speed_summarize
    [[ "$status" -eq 0 ]] || fail "llama-bench did not run; see ${dir}/llama_flags.txt"
}

# The driver: every step in its own process with its own time limit, then collect, whatever failed.
stage_speed() {
    mkdir -p "$RUN_DIR"
    local stage failed=()
    for stage in ${QWEN4_SPEED_STEPS:-speed-A speed-C speed-profC speed-profA speed-llama speed-B}; do   # QWEN4_SPEED_STEPS: a rerun of some steps
        run_stage "$stage" || failed+=("$stage")
    done
    bash "$SCRIPT" collect || true
    [[ "${#failed[@]}" -eq 0 ]] || fail "speed step(s) failed: ${failed[*]}"
    echo "speed run ok"
}

show_file() {   # show_file <file> [grep pattern]: prints the file under its run-relative name, when it exists
    [[ -f "$1" ]] || return 0
    echo "-- ${1#"${RUN_DIR}"/}"
    if [[ -n "${2:-}" ]]; then grep -E "$2" "$1" || true; else cat "$1"; fi
}

stage_collect() {
    local summary="${RUN_DIR}/summary.txt" f
    {
        echo "Qwen4-35B-A3B pod run, collected $(date -u +%FT%TZ)"
        echo "commit: $(git -C "$REPO_ROOT" rev-parse HEAD)"
        show_file "${RUN_DIR}/llama/llama_commit.txt"
        nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv,noheader || true
        echo
        echo "== stages"
        show_file "${RUN_DIR}/stages.tsv"
        echo
        echo "== comparisons (name, steps, top-1 excl. ties, flips, near-ties, mean KL, max KL, KL kind, first argmax split, gates)"
        for f in "${RUN_DIR}"/*/results.tsv "${RUN_DIR}"/hf-*/gate.txt; do show_file "$f"; done
        echo
        echo "== tokenizer, chat, CLI, API"
        if [[ -f "${RUN_DIR}/tokenizer/tokenizer.json" ]]; then json_get "${RUN_DIR}/tokenizer/tokenizer.json" 'd["summary"]'; fi
        for f in "${RUN_DIR}/chat/chat.txt" "${RUN_DIR}/split/chat_split.txt" "${RUN_DIR}/offload/chat_auto.txt"; do show_file "$f" '^(Qwen4 chat|--- )'; done
        if [[ -f "${RUN_DIR}/api/api.json" ]]; then
            json_get "${RUN_DIR}/api/api.json" '"\n".join("api %s: %s%s" % (r["check"], "pass" if r["ok"] else "FAIL", " (prompt %s tokens at %s tok/s)" % (r.get("prompt_tokens"), r.get("prompt_per_second")) if r["check"].startswith("long") else "") for r in d["results"])'
        fi
        echo
        echo "== speed and memory"
        for f in "${RUN_DIR}"/*/peak.txt; do show_file "$f"; done
        show_file "${RUN_DIR}/llama/llama_bench_q4.md" '\|'
        show_file "${RUN_DIR}/q8/llama_bench_q8.md" '\|'
        echo
        echo "== speed (three commits)"
        show_file "${RUN_DIR}/speed/summary.txt"
    } > "$summary" 2>&1
    cat "$summary"
    tar -C "$(dirname "$RUN_DIR")" --exclude='*.f32' -czf "${RUN_DIR}.tar.gz" "$(basename "$RUN_DIR")"
    echo "collected: ${summary} and ${RUN_DIR}.tar.gz ($(du -h "${RUN_DIR}.tar.gz" | cut -f1); logits files left out)"
}

write_status() { mkdir -p "$RUN_DIR"; printf '%s\t%s\n' "$(date -u +%FT%TZ)" "$*" >> "${RUN_DIR}/status.txt"; }

# Each stage of `all` runs in its own process, so `set -e` holds inside it, and in its own process group, so a stage past
# QWEN4_STAGE_TIMEOUT_MIN is killed with everything it started (test hosts, llama-server, the API) and frees the GPUs for the next.
run_stage() {
    local stage="$1" started status=0 pid watchdog result timed_out="${RUN_DIR}/.timed_out_$1"
    started="$(date +%s)"
    rm -f "$timed_out"
    echo "=== ${stage} ($(date -u +%H:%M:%S))"
    write_status "stage ${stage} running"
    setsid bash "$SCRIPT" "$stage" > >(tee "${RUN_DIR}/stage_${stage}.log") 2>&1 &
    pid=$!
    ( sleep $(( STAGE_TIMEOUT_MIN * 60 )); touch "$timed_out"; kill -TERM -- "-${pid}" 2>/dev/null; sleep 60; kill -KILL -- "-${pid}" 2>/dev/null ) &
    watchdog=$!
    wait "$pid" || status=$?
    kill "$watchdog" 2>/dev/null || true
    wait "$watchdog" 2>/dev/null || true
    if [[ -f "$timed_out" ]]; then
        result="FAILED (killed after ${STAGE_TIMEOUT_MIN} min)"
        status=124
    elif [[ "$status" -eq 0 ]]; then
        result=ok
    else
        result="FAILED (${status})"
    fi
    printf '%s\t%s\t%ss\n' "$stage" "$result" "$(( $(date +%s) - started ))" >> "${RUN_DIR}/stages.tsv"
    write_status "stage ${stage} ${result}"
    return "$status"
}

stage_all() {
    mkdir -p "$RUN_DIR"
    : > "${RUN_DIR}/stages.tsv"
    local stage failed=()
    for stage in preflight localize build download ptx-check gpu-lane llama; do
        run_stage "$stage" || { bash "$SCRIPT" collect || true; fail "foundation stage ${stage} failed; later stages need it"; }
    done
    for stage in probe compare tokenizer chat split offload cli api; do
        run_stage "$stage" || failed+=("$stage")
    done
    bash "$SCRIPT" collect
    [[ "${#failed[@]}" -eq 0 ]] || fail "stage(s) failed: ${failed[*]}"
    echo "all stages passed"
}

# Copies the run's summary, stage table, status, environment and tarball (logits left out) to QWEN4_RESULTS_DIR/<run id>.
save_results() {
    [[ -n "$RESULTS_DIR" ]] || return 0
    local dest="${RESULTS_DIR}/${RUN_ID:-qwen4-run}" f
    mkdir -p "$dest" || { echo "cannot create ${dest}; results stay in ${RUN_DIR}"; return 0; }
    for f in summary.txt stages.tsv status.txt environment.txt unattended.log; do
        if [[ -f "${RUN_DIR}/${f}" ]]; then cp "${RUN_DIR}/${f}" "${dest}/" || true; fi
    done
    if [[ -f "${RUN_DIR}.tar.gz" ]]; then cp "${RUN_DIR}.tar.gz" "${dest}/" || true; fi
    write_status "results copied to ${dest}"
}

# Deletes this Runpod pod with the pod's own key: every pod comes with runpodctl and a pod-scoped RUNPOD_API_KEY. The key is never
# printed and never on a command line (curl reads the header from a file descriptor).
delete_pod() {
    if command -v runpodctl > /dev/null 2>&1; then
        runpodctl pod delete "$RUNPOD_POD_ID" > /dev/null 2>&1 && return 0
        runpodctl remove pod "$RUNPOD_POD_ID" > /dev/null 2>&1 && return 0
    fi
    if [[ -n "${RUNPOD_API_KEY:-}" ]]; then
        curl -fsS -X POST -H 'Content-Type: application/json' -d '{"action":"terminate"}' -H @<(printf 'Authorization: Bearer %s\n' "$RUNPOD_API_KEY") \
            "https://api.runpod.io/v2/pods/${RUNPOD_POD_ID}/action" > /dev/null 2>&1 && return 0
    fi
    return 1
}

# On a Runpod pod (RUNPOD_POD_ID set) and unless QWEN4_DELETE_POD=0: deletes the pod and never returns, retrying every five minutes
# until the pod is gone. Anywhere else it returns.
finish_pod() {
    if [[ -z "${RUNPOD_POD_ID:-}" || "${QWEN4_DELETE_POD:-1}" != 1 ]]; then
        write_status "pod kept (not a Runpod pod, or QWEN4_DELETE_POD=0)"
        return 0
    fi
    # A pause before the delete, so an outside reader can fetch the last files from the status port.
    if [[ "${QWEN4_LINGER_MIN:-0}" -gt 0 ]]; then
        write_status "pod ${RUNPOD_POD_ID} is deleted in ${QWEN4_LINGER_MIN} min (QWEN4_LINGER_MIN)"
        sleep $(( QWEN4_LINGER_MIN * 60 ))
    fi
    while true; do
        if delete_pod; then write_status "pod ${RUNPOD_POD_ID} delete requested"; else write_status "pod delete FAILED; retrying in 5 min"; fi
        sleep 300
    done
}

stage_unattended() {
    local -a stages=("$@")
    local stage status=0
    if [[ "${#stages[@]}" -eq 0 ]]; then stages=(all); fi
    RUN_ID="${QWEN4_RUN_ID:-qwen4-$(date -u +%Y%m%dT%H%MZ)-${RUNPOD_POD_ID:-local}}"
    export RUN_ID
    mkdir -p "$RUN_DIR"
    exec > >(tee -a "${RUN_DIR}/unattended.log") 2>&1
    write_status "unattended ${RUN_ID}: stages ${stages[*]}; deadline ${DEADLINE_MIN} min; stage limit ${STAGE_TIMEOUT_MIN} min"
    if [[ -n "$STATUS_PORT" ]]; then
        python3 -m http.server "$STATUS_PORT" --bind 0.0.0.0 --directory "$RUN_DIR" > /dev/null 2>&1 &
        BACKGROUND_PIDS+=($!)
        write_status "serving ${RUN_DIR} read-only on port ${STATUS_PORT}"
    fi
    # The deadline holds whatever is still running: collect what there is, copy it, delete the pod.
    (
        sleep $(( DEADLINE_MIN * 60 ))
        write_status "DEADLINE: ${DEADLINE_MIN} min passed; collecting and stopping"
        timeout 600 bash "$SCRIPT" collect > /dev/null 2>&1 || true
        save_results
        finish_pod
    ) &
    for stage in "${stages[@]}"; do
        bash "$SCRIPT" "$stage" || { status=$?; break; }
    done
    write_status "finished: exit ${status}"
    save_results
    finish_pod
    return "$status"
}

usage() {
    awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$SCRIPT"
}

case "${1:-}" in
    preflight)    stage_preflight ;;
    localize)     stage_localize ;;
    fetch)        stage_fetch ;;
    build)        stage_build ;;
    download)     stage_download ;;
    verify)       stage_verify ;;
    ptx-check)    stage_ptx_check ;;
    gpu-lane)     stage_gpu_lane ;;
    llama)        stage_llama ;;
    probe)        stage_probe ;;
    compare)      stage_compare ;;
    tokenizer)    stage_tokenizer ;;
    chat)         stage_chat ;;
    split)        stage_split ;;
    offload)      stage_offload ;;
    cli)          stage_cli ;;
    api)          stage_api ;;
    speed)        stage_speed ;;
    speed-A)      stage_speed_a ;;
    speed-B)      stage_speed_b ;;
    speed-C)      stage_speed_c ;;
    speed-profC)  stage_speed_prof_c ;;
    speed-profA)  stage_speed_prof_a ;;
    speed-llama)  stage_speed_llama ;;
    hf-reference) stage_hf_reference ;;
    q8)           stage_q8 ;;
    collect)      stage_collect ;;
    all)          stage_all ;;
    unattended)   shift; stage_unattended "$@" ;;
    -h|--help|"") usage ;;
    *) fail "unknown stage: $1" ;;
esac
