#!/bin/bash
# Renders the songs of a case file with one CLI build, one after another.
# Usage: run-cases.sh <hartsy cli> <checkpoint> <out dir> <gpu index for nvidia-smi> <case file>
# A case is one line: name|seconds|lyrics file|style|seed|more CLI options (no spaces inside a value; @LORA is replaced by $LORA_DIR, @ABC by $ABC_DIR).
# Keeps per song: WAV, score, log with times, GPU memory each second. A finished song is not run again, so the script can be started again.
set -u
export LC_ALL=C.UTF-8
CLI=$1; CKPT=$2; OUT=$3; GPU=$4; CASES=$5
HERE=$(cd "$(dirname "$0")" && pwd); mkdir -p "$OUT"
while IFS='|' read -r -u 9 name s l style seed extra; do
  case "$name" in ''|\#*) continue;; esac
  [ -n "${GPU_BUSY_FLAG:-}" ] && [ -f "$GPU_BUSY_FLAG" ] && exit 75
  grep -qs "^$name exit=0 .*shared=no" "$OUT/summary.txt" && continue
  d="$OUT/$name"; mkdir -p "$d"; extra=${extra//@LORA/${LORA_DIR:-}}; extra=${extra//@ABC/${ABC_DIR:-}}
  IFS=' ' read -r -a opts <<< "$extra"
  nvidia-smi -i "$GPU" --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader,nounits -l 1 > "$d/vram.csv" & smi=$!
  t0=$(date +%s.%N)
  timeout 900 "$CLI" music "$(cat "$HERE/lyrics/$l.txt")" -m yue2 --model-path "$CKPT" -b cuda -g "$style" -d "$s" --seed "$seed" -o "$d" \
    --set diagnostics.logLevel=Debug "${opts[@]}" 2>&1 | while IFS= read -r line; do printf '%(%s)T %s\n' -1 "$line"; done > "$d/run.log"
  code=${PIPESTATUS[0]}; t1=$(date +%s.%N); kill $smi 2>/dev/null; wait $smi 2>/dev/null
  idle=$(awk -F, 'NR==1{print $2+0}' "$d/vram.csv"); peak=$(awk -F, '$2+0>m{m=$2+0}END{print m+0}' "$d/vram.csv")
  wav=$(find "$d" -name '*.wav' | head -1); pcm=none; len=0
  [ -n "$wav" ] && { pcm=$(tail -c +45 "$wav" | sha256sum | cut -c1-64); len=$(awk "BEGIN{printf \"%.1f\", ($(stat -c %s "$wav")-44)/192000}"); }
  shared=no; [ -n "${GPU_BUSY_FLAG:-}" ] && [ -f "$GPU_BUSY_FLAG" ] && shared=yes
  echo "$name exit=$code asked=$s song=$len wall=$(awk "BEGIN{printf \"%.1f\", $t1-$t0}") idleMiB=$idle peakMiB=$peak pcm=$pcm shared=$shared" | tee -a "$OUT/summary.txt"
done 9< "$CASES"
