# GPU job spec: OVB-9B completion

Tasks and pass rules: [docs/Checklists/OVB9B_COMPLETION_SPEC.md](../../docs/Checklists/OVB9B_COMPLETION_SPEC.md). This file lists the runs. Nothing here has run. The GPU session runs them and reports to the manager with the engine commit, the harness commit and the numbers.

## Ground rules

- Each GPU run needs the user's own typed yes in the GPU session's chat. Do not relay an approval.
- `nvidia-smi` free check inside the same launch command as the run. On the shared 3060, wait for an explicit "GPU free".
- Every run has a hard time budget and a progress log. Stop the run after 3 consecutive images with rc not 0, and report it.
- No download. If weights, GT or images are missing, stop and report which ones. Do not fetch them.
- Record for every run: `git rev-parse HEAD` of the engine checkout, the PR head SHA, the exact command, wall time, peak VRAM, rc, and `sha256sum` of every output file.

## Variables (fill in; do not guess)

| Name | Meaning | Value |
|---|---|---|
| `OVB_ROOT` | the folder that contains `Datasets/coco2017/` (the layout `run_segment_sample.sh` expects) | TO FILL |
| `DATA` | `$OVB_ROOT/Datasets/coco2017`: `sample40.json`, `gt/`, `images_png/` | TO FILL. **Not on the 3060 PC**; the 4B run's GT and masks are not there either |
| `CLI` | the `hartsy` CLI built at the PR head: `dotnet build src/HartsyInference.Cli -c Release`, then the built executable | TO FILL |
| `MODELS` | the `paths.modelsRoot` for the GPU box (the 3060 PC uses a junction to `E:\Models`) | TO FILL |
| `SERVER` | the API origin (`http://HOST:PORT`, no path) for run G5 | TO FILL |
| `SERVER_START` | the command that starts the API at the PR head | TO FILL. Not documented in the repo |

## Preflight P0 (no GPU compute)

1. `sha256sum` of `sample40.json`, every file in `gt/` and every file in `images_png/`. Save the list next to the outputs. These are the inputs for task b.
2. Confirm the 4B and 9B OVB checkpoints are present under `MODELS`, at the paths the 9B run record uses. The 9B run record is on the GPU server, under the run folder the manager points to. If absent, stop.
3. Confirm `ovb-seg` outputs from the 4B run are not reused: every output folder below is new.

## Run G0: 4B control (gate for task b)

Same protocol as the 4B run: fixed prompt, 40 images, seed 0 (fixed in code), 28 steps, CFG 3.5. Time budget 2 h.

```bash
nvidia-smi --query-gpu=memory.used --format=csv   # GPU free check; stop unless the card is free
OVB_ROOT="$OVB_ROOT" OVB_CLI="$CLI" OVB_MODELS="$MODELS" OVB_MODEL=open-vision-banana-4b \
  OVB_OUT="$DATA/ovb-seg-4b-ctrl" OVB_LOG="$DATA/progress-4b-ctrl.log" bash tools/ovb/run_segment_sample.sh
python -I tools/ovb/eval_coco_sample.py "$DATA" "$DATA/ovb-seg-4b-ctrl" "$DATA/metrics-4b-ctrl.json"
```

- Prompt: `person,car,bus,bicycle,dog`.
- Output folder: `$DATA/ovb-seg-4b-ctrl/`.
- **Pass:** `mIoU_5_objects` equals **0.779** to three decimals. If not, stop. The GT or the harness differs from the original run, and no 9B number can be compared until that is explained.

## Run G1: 9B on the same 40 images (task b)

Same protocol as G0, with the 9B. Time budget 4 h (about 40 images at roughly 220 s each, from the 9B single-image time).

```bash
nvidia-smi --query-gpu=memory.used --format=csv
OVB_ROOT="$OVB_ROOT" OVB_CLI="$CLI" OVB_MODELS="$MODELS" OVB_MODEL=open-vision-banana-9b \
  OVB_OUT="$DATA/ovb-seg-9b" OVB_LOG="$DATA/progress-9b.log" bash tools/ovb/run_segment_sample.sh
python -I tools/ovb/eval_coco_sample.py "$DATA" "$DATA/ovb-seg-9b" "$DATA/metrics-9b.json"
```

- Prompt: `person,car,bus,bicycle,dog`.
- **Pass:** `metrics-9b.json` exists, all 40 images have rc 0. Report `mIoU_5_objects`, `mIoU_6_with_background`, `pixel_accuracy` and the per-class IoU **next to** the G0 numbers.

## Run G2: blank-mask rule over G1 (task a, part 1, GPU-free)

```bash
python -I tools/ovb/blank_rule.py check "$DATA" "$DATA/ovb-seg-9b" > "$DATA/blank-check-9b.tsv"; echo "exit=$?"
python -I tools/ovb/blank_rule.py present "$DATA" > "$DATA/present-classes.tsv"
```

- The check gives R1 and R2 for every class of every image. The frames 0002 to 0005 of the 9B run are car, bus, bicycle and dog. Record each of their verdicts.
- **Pass:** a verdict for every blank frame. Exit 0 means no failures.

## Run G3: visible-target rerun (task a, part 2)

Only for classes with no rerun image yet (from `present-classes.tsv`, pick one image with GT pixels for each of car, bus, bicycle and dog). Keep the 5-class prompt. Stems chosen from the TSV; one line each.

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

- **Pass:** every rerun image has rc 0. `blank_rule.py check` shows **no FAIL**: each class with GT pixels is painted, and each class without GT pixels is blank. `--only-present` checks only the stems that have a folder in `$DATA/ovb-seg-9b-visible`, so the rerun folder does not need all 40 images.

## Run G4: determinism (task c)

Same image twice, same command, two folders. Image: `000000032887.png` (the first image of sample40). Budget 1 h.

```bash
mkdir -p "$DATA/determinism"
for RUN in a b; do
  "$CLI" vision -m open-vision-banana-9b --mode segment -p "person,car,bus,bicycle,dog" \
    -o "$DATA/determinism/$RUN" --set "paths.modelsRoot=$MODELS" --set paths.sideModelAutofetch=false \
    "$DATA/images_png/000000032887.png" < /dev/null > "$DATA/determinism/$RUN.log" 2>&1; echo "run $RUN rc=$?"
done
( cd "$DATA/determinism" && sha256sum a/*/*.png b/*/*.png ) > "$DATA/determinism/sha256.txt"
```

- **Pass:** each `a/` file's sha256 equals its `b/` file's sha256, for every `frame_NNNN.png`. The CLI's mask branch writes only the frame files; there is no painted image on this path. If not: report the max absolute pixel difference per file and the `mIoU` of each run against GT. The tolerance decision goes to the manager; do not pick one.

## Run G5: a second image, all three modes (task d)

The manager picks the image: a COCO val2017 photo not in sample40 that has a person and a car. Budget 1 h.

```bash
SECOND="<PATH_TO_SECOND_IMAGE_PNG>"   # TO FILL
mkdir -p "$DATA/second"
for MODE in segment depth normal; do
  P=""; [ "$MODE" = segment ] && P="-p person,car,bus,bicycle,dog"
  "$CLI" vision -m open-vision-banana-9b --mode "$MODE" $P -o "$DATA/second/$MODE" \
    --set "paths.modelsRoot=$MODELS" --set paths.sideModelAutofetch=false "$SECOND" < /dev/null > "$DATA/second/$MODE.log" 2>&1
  echo "$MODE rc=$?"
done
```

- **Pass:** rc 0 for all three; segment has 5 masks; depth values in [0, 1]; normals have mean norm within 0.01 of 1 over valid pixels. Look at the outputs and write "checked by eye" with what you saw.

## Run G6: server and API path (task e)

Start the API at the PR head, then post the same image as G4 through it.

```bash
# on the server, in the engine checkout at the PR head
SERVER_START    # TO FILL: the command that starts the API. Note its port.

# from the same machine (or any host that reaches SERVER)
python -I tools/ovb/api_segment.py --url "$SERVER" --image "$DATA/images_png/000000032887.png" \
  --classes "person,car,bus,bicycle,dog" --out "$DATA/api/a" --model open-vision-banana-9b
```

- Optional dry run first (no server needed): `python -I tools/ovb/api_segment.py --url http://unused --image <png> --classes "person,car" --out <dir> --dry-run` writes `request.json` only.
- On a failure `response.json` holds the status and the body, and the script exits 1. Record both.
- **Pass:** the response status is 200; `mask_01.png` … `mask_05.png` exist (one per class, in class order); `painted.png` is written when the server returns the picture; each decodes to the same pixels as `$DATA/determinism/a/*/frame_000N.png` from G4 (compare decoded arrays, not the file bytes, because the API and CLI encoders may differ). Record the engine commit that served the request.
- Refusals are already covered by CPU tests in this PR and need no GPU.

## Return to the manager

1. The G0 and G1 tables side by side, with commits and the `SHA256SUMS`/sha256 lists for every run folder.
2. The G2 verdict for each blank frame, and the G3 check output.
3. The G4 sha256 comparison, or the pixel differences.
4. The G5 rc list and the "checked by eye" note.
5. The G6 status and the decoded-pixel comparison.
6. Anything missing or stopped, with the reason.
