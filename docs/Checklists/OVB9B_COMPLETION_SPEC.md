# Open Vision Banana 9B: completion spec

What "OVB-9B complete" means, the tasks to get there, and what each one needs. The GPU runs are in [tools/ovb/GPU_JOB.md](../../tools/ovb/GPU_JOB.md). Nothing here is a claim: the status rows stay "not production-ready" until tasks a to e have results (task f). Base: `origin/main` c8c57ada6.

## Where it stands

| Fact | Source |
|---|---|
| 4B segmentation on 40 COCO val2017 images: **mIoU_5_objects 0.779** (our protocol, not the paper's 73.9) | [PARITY_VERIFICATION.md](PARITY_VERIFICATION.md) row 202, [MODEL_STATUS_VISION.md](MODEL_STATUS_VISION.md) row 24 |
| 9B one-image run on the 4090 (segment, depth, normal) reported by the GPU session. Records are on the GPU server, not on this PC | [PARITY_VERIFICATION.md](PARITY_VERIFICATION.md) row 203 |
| The CLI writes one mask per class, in class order, as `frame_0001.png` … (1-based): `frame_0001` = `classes[0]` | `src/HartsyInference.Engine/FrameWriter.cs:37`, `GenerationDispatch.cs:539` |
| So in the 9B report, `frame_0001` (person) has pixels and `frame_0002` to `frame_0005` (car, bus, bicycle, dog) are blank | derived from the line above and the report |
| Seed is fixed at 0 in code (`OvbPerception.Seed`). The vision CLI and the API take no seed | `src/HartsyInference.Engine/Features/OvbPerception.cs` |
| The 4B GT, `sample40.json`, the 40 images and the 4B masks are **not on this PC**. `Datasets/coco2017/ovb-seg/` holds 40 `.log` files and no PNGs | checked 2026-11-29 |
| The 9B row in PARITY says the records were **not copied or hash-checked on this PC**. The brief says 45 of 45 checksums were verified locally. These disagree; this spec does not resolve it | [PARITY_VERIFICATION.md](PARITY_VERIFICATION.md) row 203 |

## Rule for absent classes (task a decision)

- The decoder snaps each pixel to one legend colour, so a class absent from the image gets **no pixels**. An empty mask is the correct output for an absent class. Source: `src/HartsyInference.Engine/Vision/OpenVisionBanana/OvbDecoder.cs` (`SnapToLegend`).
- **R1.** A class with **no GT pixels** in an image passes when its mask has **0 pixels above 127**. Any pixel there fails.
- **R2.** A class with **GT pixels** passes when its mask has **at least 1 pixel above 127**. A blank mask on a visible target fails.
- **R3.** The rerun keeps the 5-class prompt, so `frame_NNNN` keeps its class and the protocol is unchanged. "A visible target for each class" is met by **choosing images**: for each of car, bus, bicycle and dog, at least one rerun image has GT pixels for that class (`tools/ovb/blank_rule.py present` lists them). R1 and R2 are then applied per class to every rerun image.
- **R4.** Blank frames 0002 to 0005 of the 9B run are car, bus, bicycle and dog. They are correct only if those classes have no GT pixels in that image. `blank_rule.py check` decides it per image. Which image ids those frames came from is not recorded in the repo; the GPU job asks for it from the run folder.
- The eval scores the same thing as IoU. R1 and R2 are the per-image gate that says whether a blank is a bug or a correct answer.

## Tasks

Owner key: **GPU** = the GPU test session (needs the user's typed yes in its own chat; see [GPU_JOB.md](../../tools/ovb/GPU_JOB.md)). **Manager** = the manager session. **This PR** = code and docs merged from this branch.

### a. Blank frames and visible-target rerun

- **Owner:** rule decided here (this PR). Run: GPU.
- **Inputs:** the 9B fixed-prompt run on the 40 images (task b's run, same folder); the GT; `tools/ovb/blank_rule.py`.
- **Steps:** (1) `blank_rule.py check` on the 9B fixed-prompt run gives R1/R2 verdicts for all 40 images, including the blank frames 0002 to 0005; (2) for each class with no image yet showing it, pick an image with GT pixels for it (`blank_rule.py present`) and rerun with the 5-class prompt; (3) `blank_rule.py check --only-present` on the rerun folder.
- **Pass:** every class has at least one rerun image with GT pixels, and that image passes R2 for that class. No class with no GT pixels is painted (R1) in any image. Each blank frame from the 9B run has a recorded verdict (correct under R1, or a failure). Any FAIL is reported with its numbers, not fixed in the docs.

### b. 9B COCO segmentation on the 4B protocol

- **Owner:** harness change in **this PR** (done, CPU-tested). Runs: GPU, both the 4B control and the 9B.
- **Inputs:** `sample40.json`, `gt/`, `images_png/` (all **missing on this PC**, to be located on the GPU server or the 3060 PC: the 4B run used the layout in `tools/ovb/run_segment_sample.sh`). Harness: `tools/ovb/eval_coco_sample.py DATA PRED_DIR OUT_JSON` (same metric code, only the paths are arguments) and `tools/ovb/run_segment_sample.sh` (overridable: `OVB_ROOT`, `OVB_CLI`, `OVB_MODELS`, `OVB_MODEL`, `OVB_OUT`, `OVB_LOG`; defaults are the 4B run; the prompt is fixed).
- **Protocol:** fixed prompt `person,car,bus,bicycle,dog` on every image, one legend, 28 steps, CFG 3.5, seed 0, as the 4B run.
- **Gate:** the 4B control is rerun on the same commit. It must reproduce **0.779** (`mIoU_5_objects`, three decimals). If it does not, stop: the GT or the harness differs, and the 9B number cannot be compared.
- **Pass:** a table with the 4B and 9B values **side by side**: `mIoU_5_objects`, `mIoU_6_with_background`, `pixel_accuracy`, per-class IoU, the engine commit and the harness commit. No threshold is set here. The manager decides what gap counts as a regression.

### c. Determinism

- **Owner:** GPU.
- **Inputs:** one image from sample40 (`000000032887.jpg`), the 9B, the same command run twice into two folders on the same engine commit.
- **Pass:** every `frame_NNNN.png` has an equal sha256 between the two runs (the CLI's mask branch writes only these files; no painted image is written on this path). If not, the report gives the max pixel difference per file and the `mIoU` of each run. **The tolerance is the manager's decision**; none is set here.

### d. A second image

- **Owner:** GPU (image chosen by the manager).
- **Inputs:** one COCO val2017 image not in sample40 that contains a person and a car. Run the 9B in segment (fixed 5-class prompt), depth and normal.
- **Pass:** all three calls return rc 0; segment returns one mask per class; depth values in [0, 1]; normals have mean norm within 0.01 of 1 over valid pixels. Looking at the outputs is recorded as "checked by eye" and is not a pass criterion.

### e. Server and API path

- **Owner:** GPU (server run); the request helper `tools/ovb/api_segment.py` is in **this PR** (dry-run tested). The server start command is not in the repo docs; the GPU job leaves it as a variable to fill.
- **Inputs:** the server at the same engine commit as (c); the image from (c).
- **Pass:** `POST /v1/native/vision` with `{"model":"open-vision-banana-9b","request":{"image":…,"mode":"Segment","prompt":"person,car,bus,bicycle,dog"}}` returns **HTTP 200**; `masks` has one entry per class in class order; each decoded mask is **pixel-equal** to the matching `frame_NNNN.png` from the CLI run (c) on the same commit.
- **Already covered on CPU (this PR):** the 501, 400 and no-checkpoint refusals for both 4B and 9B, through the real route with an empty models root and autofetch off. No success path on CPU (see Limits).

### f. Status rows

- **Owner:** the manager, after a to e have results. Not in this PR.
- **Rows:** [MODEL_STATUS_IMAGE.md](MODEL_STATUS_IMAGE.md) line 94 (says "no real-weight or GPU run yet", contradicting line 593); line 593 (the 4B run and its metric); line 607 ("the API is not exercised", now partly wrong: refusals are exercised); [MODEL_STATUS_VISION.md](MODEL_STATUS_VISION.md) row 24 (4B); [PARITY_VERIFICATION.md](PARITY_VERIFICATION.md) rows 202 and 203 (9B; the checksum claim).
- **Pass:** each updated row names the engine commit, the harness commit, the run folder and its `SHA256SUMS.txt`, and the results of a to e. The claim stays **not production-ready** until the items under "Still open" are closed.

## Still open after a to f (outside this task list)

These come from the completion bar in `finish-rules` and from the OVB audit, not from this task. They are still required before OVB is called complete.

- **9B streaming.** The 9B DiT is about 18 GB at F16. `Flux2EditPipeline` preloads the whole DiT and `Flux2Recipe` declares no memory support, so the 9B cannot run on the 12 GB card. Whether it fits beside activations on the 24 GB 4090 is unmeasured. (audit-22, B1)
- **Real-weight parity against diffusers.** `dump_ovb_reference.py` has not been run against real weights. (audit-22, B3)
- **Vulkan.** No OVB run and no latent-op test on Vulkan.
- **LoRA.** `Flux2Recipe` advertises LoRA; no OVB LoRA test or run.
- **SwarmUI.** Recorded as deferred in the vision rows; needs an explicit decision.
- **Success path over HTTP on CPU.** The route cannot take an injected generator, so a tiny-config success test needs an engine seam. Not built here.

## CPU verification (this PR)

Run on the branch head, `CUDA_VISIBLE_DEVICES=-1`, no weights, no network:

- `python tools/ovb/test_ovb_harness.py`: **10 of 10 pass** (eval: perfect prediction scores 1.0 and absent classes give IoU None; one false pixel gives the hand-computed 5/6; wrong mask count fails. Blank rule: prompts list only visible classes; visible targets painted with absent classes blank passes; a blank visible target fails. API body: raw RGB base64, dimensions, prompt; `--only-present` skips a stem with no folder and a missing mask fails without it; an HTTP 400 is returned with its status and body).
- `dotnet build tests/HartsyInference.API.Tests/HartsyInference.API.Tests.csproj --no-dependencies`: **failed** with CS0246 and CS0122 errors in `tests/HartsyInference.Engine.Tests` and `tests/HartsyInference.Diffusion.Tests` (referenced projects with stale outputs). Not a change in this PR.
- `dotnet build tests/HartsyInference.API.Tests/HartsyInference.API.Tests.csproj` (with dependencies): **succeeded**, 0 warnings, 0 errors, about 60 s.
- `dotnet test ... --no-build --filter "FullyQualifiedName~OvbVisionRouteTests"`: **8 of 8 pass** (the 501, no-class-names, too-many-classes and no-checkpoint theories, each for 4B and 9B).
- `bash -n tools/ovb/run_segment_sample.sh`: syntax ok. The script was not run.

## Limits

- The 9B result and the determinism result cannot be produced here. Nothing in this PR is a GPU result.
- The C# success path is not tested on CPU; only refusals are.
- `run_segment_sample.sh` still hardcodes the 3060 PC paths; only its root, CLI, models root, model, output and log are overridable; the prompt is fixed at the 5-class list.
