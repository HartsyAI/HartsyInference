# OVB-9B GPU jobs

Use the [acceptance criteria](../../docs/Checklists/OVB9B_COMPLETION_SPEC.md) for the fixed protocol, pass rules and reporting. [Diffusers comparison](PYTHON_COMPARISON.md) is a separate run.

- Get the user's own approval in the GPU session per run. On the shared 3060 also wait for explicit confirmation that the GPU is free. Check `nvidia-smi` in each launch command and stop if busy.
- Use local inputs only. Stop on missing data, the time limit or three consecutive failed images. Watch the progress log. The sample script skips existing `done` markers and does **not** enforce the failure limit.
- Save the engine and PR SHAs, exact commands, elapsed time, peak VRAM, per-image exit codes and SHA-256 of inputs and outputs. Start with new output folders.

## Preflight

Set `OVB_ROOT` to the parent of `Datasets`, `MODELS` to a local models root with both checkpoints and side models, and `CLI` to the executable from `dotnet build src/HartsyInference.Cli -c Release`. Use Bash, Python with Pillow and numpy, and GNU timeout. Check all inputs before launch.

```bash
DATA="$OVB_ROOT/Datasets/coco2017"
export OVB_ROOT OVB_CLI="$CLI" OVB_MODELS="$MODELS"
sha256sum "$DATA/sample40.json" "$DATA"/gt/* "$DATA"/images_png/* > "$DATA/inputs.sha256"
```

## G0 and G1 · COCO sample

Run G0 (4B, 2 h) first. Check the log for 40 successful images. Run G1 (9B, 4 h) on the same inputs and engine commit. Label the ground truth and encoder build. Report both scores side by side, including per-class values.

The original ground truth was lost. Require `mIoU_5_objects` of 0.779 rounded to three decimals **only** to reproduce the original control with its original data and protocol. Otherwise stop the historical comparison. Use [rebuilt data](build_coco_sample.py) for a separate paired run without a retrospective threshold. See [measured baselines](../../docs/Checklists/MODEL_STATUS_IMAGE.md#open-vision-banana).

```bash
OVB_MODEL=open-vision-banana-4b OVB_OUT="$DATA/ovb-seg-4b-ctrl" OVB_LOG="$DATA/progress-4b-ctrl.log" \
  timeout 2h bash tools/ovb/run_segment_sample.sh
python -I tools/ovb/eval_coco_sample.py "$DATA" "$DATA/ovb-seg-4b-ctrl" "$DATA/metrics-4b-ctrl.json"
```

```bash
OVB_MODEL=open-vision-banana-9b OVB_OUT="$DATA/ovb-seg-9b" OVB_LOG="$DATA/progress-9b.log" \
  timeout 4h bash tools/ovb/run_segment_sample.sh
python -I tools/ovb/eval_coco_sample.py "$DATA" "$DATA/ovb-seg-9b" "$DATA/metrics-9b.json"
```

## G2 and G3 · Blank masks

G2 is CPU only. Save each verdict for frames 0002–0005. Pick stems from `present-classes.tsv` covering every visible target for G3. Retain the five-class prompt. Every rerun must exit 0 with no FAIL from the check.

```bash
python -I tools/ovb/blank_rule.py check "$DATA" "$DATA/ovb-seg-9b" > "$DATA/blank-check-9b.tsv"; echo "exit=$?"
python -I tools/ovb/blank_rule.py present "$DATA" > "$DATA/present-classes.tsv"
```

```bash
mkdir -p "$DATA/ovb-seg-9b-visible"
for STEM in <STEM_FOR_CAR> <STEM_FOR_BUS> <STEM_FOR_BICYCLE> <STEM_FOR_DOG>; do
  nvidia-smi --query-gpu=memory.used --format=csv
  timeout 900 "$CLI" vision -m open-vision-banana-9b --mode segment -p "person,car,bus,bicycle,dog" \
    -o "$DATA/ovb-seg-9b-visible/$STEM" --set "paths.modelsRoot=$MODELS" --set paths.sideModelAutofetch=false \
    "$DATA/images_png/$STEM.png" < /dev/null > "$DATA/ovb-seg-9b-visible/$STEM.log" 2>&1; echo "$STEM rc=$?"
done
python -I tools/ovb/blank_rule.py check "$DATA" "$DATA/ovb-seg-9b-visible" --only-present
```

## G4 · Determinism (1 h)

Run twice. Compare corresponding SHA-256 values. On mismatch report pixel deltas and both mIoUs.

```bash
mkdir -p "$DATA/determinism"
for RUN in a b; do
  "$CLI" vision -m open-vision-banana-9b --mode segment -p "person,car,bus,bicycle,dog" \
    -o "$DATA/determinism/$RUN" --set "paths.modelsRoot=$MODELS" --set paths.sideModelAutofetch=false \
    "$DATA/images_png/000000032887.png" < /dev/null > "$DATA/determinism/$RUN.log" 2>&1; echo "run $RUN rc=$?"
done
( cd "$DATA/determinism" && sha256sum a/*/*.png b/*/*.png ) > "$DATA/determinism/sha256.txt"
```

## G5 · Second image (1 h)

Set `SECOND` to a COCO val2017 PNG outside sample40 with a person and a car. Check all three outputs against the acceptance criteria and record what you see.

```bash
mkdir -p "$DATA/second"
for MODE in segment depth normal; do
  P=""; [ "$MODE" = segment ] && P="-p person,car,bus,bicycle,dog"
  "$CLI" vision -m open-vision-banana-9b --mode "$MODE" $P -o "$DATA/second/$MODE" \
    --set "paths.modelsRoot=$MODELS" --set paths.sideModelAutofetch=false "$SECOND" < /dev/null > "$DATA/second/$MODE.log" 2>&1
  echo "$MODE rc=$?"
done
```

## G6 · API

Start the [API](../../deploy/README.md) at the tested revision. Set `SERVER` to its origin. Add `--dry-run` to inspect the request offline.

```bash
python -I tools/ovb/api_segment.py --url "$SERVER" --image "$DATA/images_png/000000032887.png" \
  --classes "person,car,bus,bicycle,dog" --out "$DATA/api/a" --model open-vision-banana-9b
```

Record `response.json`, server SHA and any error. Compare decoded pixels in `mask_01.png` through `mask_05.png` against G4 in class order. The server may also return `painted.png`.
