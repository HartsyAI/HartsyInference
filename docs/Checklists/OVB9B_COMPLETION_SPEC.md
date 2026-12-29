# Open Vision Banana 9B acceptance

Follow the [GPU job](../../tools/ovb/GPU_JOB.md) for commands and authorization.
The [recorded runs](MODEL_STATUS_IMAGE.md#open-vision-banana) include 4B and 9B
COCO scores, [diffusers comparisons](../../tools/ovb/PYTHON_COMPARISON.md), 9B
streaming on 12 GB and SwarmUI depth. The FP8 encoder improved 9B mIoU to 0.736
but left 26 absent-class paints. That fails the strict R1 gate below.

## Historical control

The original ground truth for **0.779** is lost. To reproduce that study, recover the exact
inputs and require `mIoU_5_objects` to round to 0.779 at three decimals. Stop the historical
comparison if either condition fails. The same engine scored 0.775 with rebuilt ground truth.
Use a separate same-commit comparison for those inputs.

## Fixed protocol

Recover `sample40.json`, `gt/` and `images_png/` from the 4B run or rebuild them
with [build_coco_sample.py](../../tools/ovb/build_coco_sample.py) and the checked-in sample list.
Verify input hashes before scoring. Configure
`OVB_ROOT`, `OVB_CLI`, `OVB_MODELS`, `OVB_MODEL`, `OVB_OUT` and `OVB_LOG` for
`tools/ovb/run_segment_sample.sh`. Use separate output folders on the same commit.
All images use `person,car,bus,bicycle,dog` in that order, one legend, 28 steps,
CFG 3.5 and the engine's fixed seed 0. Mask numbering starts at `frame_0001.png`.

1. Rerun 4B first. Score with `eval_coco_sample.py DATA PRED_DIR OUT_JSON`.
   Require 40 successful results and identify the ground truth. Run 9B on the
   same 40 inputs. Compare both IoUs (five objects and six with background), pixel
   accuracy and per-class IoU side by side. No 9B regression threshold has been set.
2. Run `blank_rule.py check` on all 40 and identify the original blank frames 0002–0005.
   R1 requires zero mask pixels above 127 for absent classes. R2 requires at least one
   pixel above 127 for a class with ground truth. Use `present` to pick visible examples
   for every class. Rerun with the same prompt, then `check --only-present`. Require R2
   for every class on a visible example and R1 for every absent class. Record all failures.
3. Run 9B twice on `images_png/000000032887.png`. Require identical SHA-256 for each mask.
   On mismatch report maximum pixel delta per file and both mIoUs. No tolerance is set.
4. Choose a COCO val2017 photo outside sample40 with a person and car. Require successful
   segment, depth and normal exits, one mask per class, depth in [0, 1] and mean normal
   length within 0.01 of 1 over valid pixels. Record any visual review separately.
5. Use `api_segment.py` on the determinism image and commit. Require HTTP 200 from
   `POST /v1/native/vision`, model `open-vision-banana-9b`, mode `Segment` and the fixed
   prompt. Decode `masks` in class order and require exact CLI pixels.

Record engine and harness commits, output folder, checksums and verdicts in
[model status](MODEL_STATUS.md) and [parity](PARITY_VERIFICATION.md). CPU route tests
cover 501, 400 and missing-checkpoint refusals only.

## Before claiming completion

Record the 9B Vulkan result including latent operations, LoRA generation and CPU HTTP
success. The 4B Vulkan comparison and LoRA key mapping cover only parts of those checks.
Verify the original single-image report's conflicting checksum claims against its artifacts.
