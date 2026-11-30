#!/usr/bin/env bash
# OVB segmentation over the 40-image COCO sample. One CLI call per image (each loads the model once).
# Defaults are the 4B run on the 3060 PC. Override with OVB_MODEL, OVB_OUT, OVB_LOG, OVB_PROMPT, OVB_ROOT, OVB_CLI, OVB_MODELS
# (see tools/ovb/GPU_JOB.md). The prompt stays the 5-class list so frame_NNNN keeps its class.
set -u
ROOT="${OVB_ROOT:-C:/Users/AI Overlord/Desktop/Projects/HartsyInference}"
CLI="${OVB_CLI:-C:/Users/AI Overlord/Desktop/Worktrees/HartsyInference/open-vision-banana-9722a8/src/HartsyInference.Cli/bin/Debug/net10.0/HartsyInference.Cli.exe}"
MODELS="${OVB_MODELS:-C:\Users\AI Overlord\Desktop\Projects\HartsyInference\Models}"
MODEL="${OVB_MODEL:-open-vision-banana-4b}"
OUT="${OVB_OUT:-$ROOT/Datasets/coco2017/ovb-seg}"
LOG="${OVB_LOG:-$ROOT/Datasets/coco2017/progress.log}"
mkdir -p "$OUT"
PROMPT="${OVB_PROMPT:-person,car,bus,bicycle,dog}"
for f in $(python -I -c "import json;print(' '.join(json.load(open('$ROOT/Datasets/coco2017/sample40.json'))['file_names']))"); do
  stem="${f%.jpg}"
  if [ -f "$OUT/$stem/done" ]; then continue; fi
  t0=$(date +%s)
  timeout 900 "$CLI" vision -m "$MODEL" --mode segment -p "$PROMPT" -o "$OUT/$stem" \
    --set "paths.modelsRoot=$MODELS" --set paths.sideModelAutofetch=false \
    "$ROOT/Datasets/coco2017/images_png/${stem}.png" < /dev/null > "$OUT/$stem.log" 2>&1
  rc=$?
  n=$(find "$OUT/$stem" -name "*.png" 2>/dev/null | wc -l)
  echo "$(date +%H:%M:%S) $f rc=$rc masks=$n secs=$(( $(date +%s) - t0 ))" >> "$LOG"
  [ $rc -eq 0 ] && touch "$OUT/$stem/done"
done
echo "$(date +%H:%M:%S) ALL DONE" >> "$LOG"
