# Service runner evidence

Use the [same plan and review procedure](README.md) as the CLI. Supply one plan per
workload, with the policy and required output below. Run at least two alternating pairs.
Predeclare the model, input, settings, device, allowed changes and independent reference.
Each arm of a runner pair only needs a `dir` in the plan. The runner records its own
measurements and produces every file in that directory. Run the following locally.

```bash
node tools/GenCapture/automation/create.mjs /captures/plan.json > /captures/receipt.json
```

## Run directory

Write the actual command as an argument array to `command.json`. Use identical arguments
and relative paths in isolated working directories for each arm. Keep the command files
byte-identical. Retain a distinct
`trace.log` from each process with its build details, workload, timings and measured results.
Keep the same harness source, normalized generation settings and physical device across
both builds. Hash the actual runner source and the built assembly that exercises the change.
Retain both for review. Each arm needs a `run.json` like the following, using real values.
Include all output hashes in `fileHashes`, using lowercase SHA-256.

```json
{
  "policy": "image-repeat",
  "commit": "FULL_BUILD_COMMIT",
  "recordedUtc": "2026-10-30T20:05:38.593Z",
  "runnerSha256": "RUNNER_SOURCE_SHA256",
  "binarySha256": "TESTED_ASSEMBLY_SHA256",
  "modelSha256": "CHECKPOINT_SHA256",
  "inputsSha256": "INPUT_FILE_SHA256",
  "settingsSha256": null,
  "backend": "cuda:0",
  "backendKind": "cuda",
  "device": "NVIDIA GeForce RTX 4090",
  "wallMs": 8500,
  "peakRamBytes": 2100000000,
  "peakVramBytes": 3500000000,
  "fileHashes": {
    "command.json": "SHA256",
    "config.json": "SHA256",
    "trace.log": "SHA256",
    "control.rgb": "SHA256",
    "recovered-1.rgb": "SHA256",
    "recovered-2.rgb": "SHA256"
  }
}
```

Write `config.json` with `backend`, `device`, `modelSha256`, `inputsSha256` and
`settingsSha256` matching the manifest. Include a `generation` object with the full
effective options, dimensions, seed and other model-specific parameters. The file
must be byte-identical across runs. Use a null settings hash only without a settings
file. Record times as positive whole milliseconds, peak RAM and VRAM as bytes, and
null VRAM only for CPU runs. Verify the actual binaries, settings, command and
resources against the source logs. This review remains mandatory.

## Fixed policies

The local checker reads and compares every RGB value, token ID and log probability,
word timestamp or voxel logit in the selected endpoint. It checks all file digests
against the manifest. The trusted workflow checks summary counts, output repeatability
across all arms and any required state transitions. It never opens a runner file.

- `image-repeat` requires `control.rgb`, `recovered-1.rgb` and `recovered-2.rgb`.
  Set `required` to `control.rgb`. Use interleaved RGB bytes with `width` and `height`
  in the generation options. Both repeats must match the control. This policy only
  covers image equality. Include any additional operation comparisons in the
  affected-path proof and review them separately.
- `vae-full-frame` checks FLUX.2 GPU decoding under memory pressure. Set `required` to
  `control.rgb` and use the same RGB format and dimensions as `image-repeat`. Save
  the final step's preview latent as `latent.f32` (32 channels, one eighth of each
  image dimension, little-endian F32). Decode it independently in full and forced tiled modes
  as `control.rgb` and `tiled.rgb`. Save the pipeline result as `automatic.rgb`.
  Use multiples of 16 and exceed 512 pixels on at least one axis to exercise tiling.
  In `events.json`, record the preview's `latentSha256`, the pipeline's `automaticRgbSha256`,
  post-trim `freeBytes` before any release, `decodeFreeBytes` at the decode decision,
  GEMM `elementBytes`, effective im2col cap `bandBytes` (zero without banding),
  full-frame `requiredBytes` including headroom, boolean `releasedDenoiser` and
  `automaticMode` from the trace. For each reference, record its actual input hash
  (`latentSha256`), result hash (`rgbSha256`) and observed `mode` in a separate
  `full` or `tiled` object. Both builds must start below the required free
  memory. Main must retain the denoiser and reproduce the tiled result (`tiled`).
  The candidate must release it and match the full frame (`full`) exactly. The latent
  and both distinct references must stay identical across all runs.
- `device-sweep` uses those same files and an additional hashed `events.json` array.
  Capture two sweeps with `cycle` 1 and 2. Record `before` and `after` persistent
  tag counts, `staleMarker`, `deviceRetained`, `weights`, `WeightBytes` and
  `ActivationBytes`. Start with positive tag counts. Both builds must retain the
  device and clear the caches. Only main must leave stale tags and a stale marker.
- `lease-recovery` uses the same three images and a hashed `events.json` with two
  cycles. Inject a documented allocation failure while holding one lease. Record
  `cycle`, `heldCount`, `heldResident`, `releasedCount`, `releasedResident`,
  `samePipeline`, `samePixels`, `reportedWeightsMB` and `reportedActivationsMB`.
  Main must lose the marker early and reuse its cached pipeline. The candidate must
  retain the marker through the lease, release the cache and rebuild. Both must
  release the marker and report zero cached MB after the sweep.
- `checkpoint-replacement` requires `original.rgb` and compares `repeat.rgb`,
  `replaced.rgb` and `reference.rgb`. Include `replacementSha256` in the generation
  settings. The new checkpoint and its fresh-load reference must differ from the
  originals. Main must reproduce the stale warm result. The candidate must match the
  fresh replacement. The original warm repeat must stay identical.
- `text-cancellation` requires `reply.json` with the service's serialized `control`,
  `next` and `scored` results, cancellation observations and capacity. See the
  [complete example](runner.test.mjs) for field names. Preserve the raw text, token
  IDs and every score. Main must prefill the canceled prompt and wait for release.
  The candidate must skip canceled prefill and return while the lease is held.
  Both must preserve the worker, retry successfully and return to full capacity.
- [Mapped Qwen4](#mapped-qwen4) checks retained token IDs, both turns and the
  affected memory behavior. Use `qwen4-mapped-trim` for Windows pressure and
  `qwen4-host-gather` for Linux CUDA readbacks. Both require `turns.json`.
- `timed-transcript` requires `transcript.json` containing a serialized
  `CohereAsrTranscript`. Set `samples` and `rateHz` for the input clip in the
  generation settings. Require full alignment and positive, ordered, nonoverlapping
  word intervals inside the recording. All text and boundaries must match.
- `occupancy-volume` requires `occupancy.f32`, a decoded 64 × 64 × 64 occupancy
  output of little-endian F32 logits. Require finite values with both signs and
  identical occupied counts. Inspect the generated geometry alongside its values.

If the baseline no longer exhibits the stated defect, the corresponding repair
policy will fail. Repeat the investigation against current main. Do not substitute
an unchanged workload or relabel an earlier capture.

## Native Mistral 5 Nano image handoff

Use `mistral5-vision` with required output `vision.json` for the initial CPU image
implementation. The comparison requires two alternating pairs. Each run starts a
fresh Engine, generates a scored text control and then submits an image to the
same Engine without an intervening unload. The control must stay resident.
The operator must inspect the actual results and the placement trace. The
synthetic fixtures in `runner.test.mjs` exercise the checker only.

Use the consolidated Nano checkpoint whose full-file SHA-256 is
`c8683430934445e41983ceca13ed79dc3cf7a6609dee539b9b6fb51bdaf517ea`.
Retain the native tokenizer and parameter file hashes in the affected-path proof.
Write `input.rgb` as 56 × 28 interleaved RGB24, row-major, the first 28 columns pure red and
the other 28 pure blue. Its SHA-256 is the manifest's `inputsSha256`. The checker
constructs all 4,704 expected bytes independently. Include `input.rgb`,
`events.json`, `vision.json` and `settings.json` in the hashed run files.
Use the same empty settings file as the runner, the two UTF-8 bytes `{}` with
no trailing newline. Set `settingsSha256` to its digest in the configuration
and manifest. Use exactly the following generation options on all four runs.

```json
{
  "policy": "mistral5-vision",
  "promptIds": [1, 2599, 9056, 1398, 10188, 1460],
  "prompt": "Left and right colors?",
  "width": 56, "height": 28, "threads": 2,
  "temperature": 0, "greedy": true, "seed": 1, "effort": 50,
  "maxTokens": 96, "textMaxTokens": 2, "ramGiB": 20, "reserveGiB": 2
}
```

1. For the text turn use the raw IDs with a two-token limit and request scores.
   Save `text` in `vision.json` with the result's `Text`, string `Stop`, `PromptTokens`,
   `CachedPromptTokens`, `CompletionTokens` and full `TokenScores`. Require ` Paris.`
   including the leading space, IDs 13125 and 1046, and the length stop.
   Both greedy IDs, both top IDs and all log probabilities must match across runs.
2. For the image turn use the chat prompt, effort 50 and the 96-token limit.
   Image requests do not expose scores. The independent answer is determined
   by the two halves of the input. Save `image` alongside `text`. On main its only
   fields are `error` equal to `NotSupportedException` and `message` equal to
   `Mistral 5 preview accepts text turns without images or tools.` On the candidate,
   record the exact five fields `Text`, `Stop`, `PromptTokens`, `CachedPromptTokens`
   and `CompletionTokens` from the successful result. Require `Left: red. Right: blue.`,
   natural `Stop`, 23 uncached prompt tokens and the reference count of 76 completion
   tokens. The count comes from the earlier trained Nano run of this fixture.
   Exclude private reasoning. Leave retention and `AlwaysFreeMemory` unset. Allow at
   least 45 minutes for the image turn on a two-worker CPU.
3. Under the idle slot lock, observe the loaded decoder before and after the image
   request. Compare host model object identity, since the slot itself is reused.
   Record the 40-character build SHA as `revision` and the measured `sameEngine`,
   `initial`, `after`, `sameDecoder` and `unloaded` in `events.json`. Both arms must
   start with `widened`. Main retains that decoder after refusing the image.
   The candidate replaces it with a `mapped` decoder. Check cleanup after the
   final explicit unload. Record RAM, OS commit, peak process memory and separate
   turn timings in the trace. A policy cap alone cannot demonstrate that the old
   decoder had to be released before replacement. Verify that branch separately.

The receipt compares the common text control and validates each arm's distinct
image outcome. It does not authorize image edits, other models, GPU paths or
general unscored text comparisons.

## Mapped Qwen4

Run one cold and one follow-up request in each process on the same physical CUDA
device. Keep both conversations, all shards, software versions and the device
inventory with the evidence. In `config.json`, put the full request settings in
`generation`. Include `policy`, `architecture`, `placement` set to `auto`, `context`, `maxTokens`, `seed`,
`greedy` and `prefixReuse` set to true, zero `temperature` and `enableThinking`
set to false. Set `expected.cold` and `expected.warm` to distinct independent
answers before the first run. Set `qwen4ExpertCacheMb` explicitly. Zero runs all
experts on CPU. A positive MiB budget requires both GPU and CPU rows and
nonzero resident expert bytes within the budget on each turn.
Review the references against the actual input. Hash both
`turns.json` and `events.json` in the manifest. The [test fixture](runner.test.mjs)
shows the complete shape.

Write a `cold` and a `warm` object in `turns.json`. Preserve the untrimmed
service `text`, `rawText` (explicit null when absent), `stop`, `promptTokens`,
`cachedPromptTokens` and `completionTokens`. Each answer must stop naturally and
match its reference after trimming exterior whitespace. The entire result file,
including whitespace, must repeat byte for byte.

The SSM service cannot supply scores or forced tokens. Under the idle slot lock
after each turn, copy the retained text IDs from `Qwen4SsmModel`'s decode state.
Verify the length equals the prompt plus completion count. Save just the
generated suffix as `tokenIds` and its tokenizer decoding as `decoded`. Check
the decoding, raw reply when present and visible text against the predeclared
answer after trimming exterior whitespace. Never
re-tokenize service text to reconstruct sampled IDs. Compare every credited
warm prefix ID with the saved cold state before reporting `samePrefix`.

Record the following in `events.json`.

- Set `revision` from the tested assembly (full SHA or version plus SHA), `os`
  from the host and `architecture` from GGUF metadata (`qwen4exp`). Verify
  `sameModel`, `sameOffload` and `samePrefix` from retained state. Compare the
  live objects by reference.
- Record each loaded placement in `cold` and `warm`. The service must report
  `Offload`, one matching device, the requested context, storage-backed CPU
  experts, host-only misses and a positive mapped window. Record the plan's
  expert budget and actual resident bytes, pins, host copy cap and bytes held.
  No pins, expert host copies or host cache budget may remain. Use per-turn
  deltas for `cpuRows`, `gpuRows`, `streamedRows` and `d2hSyncs`. Both turns
  must actually run CPU experts with no streamed rows. The row counts,
  cache sizes and usage counts must repeat across all captures.
- Preview the follow-up before applying pressure (`naturalFits`) and again
  under the test conditions (`previewFits`, net available `previewHostBytes`,
  `claimBytes`). Neither preview may trim any pages (`previewTrims`).
  Release the model and any claim. Verify `unloaded` and zero `loadedAfter`,
  `pendingHost`, `pendingCommit` and `pendingCuda`.

For `qwen4-mapped-trim` on Windows, use a bounded host reservation after cold
generation to force a measured warm preview shortage. Check the refusal names
host RAM. Record the admission scan and any second idle scan in `trims`, in
order. Include the number of independently observed eligible nonresident
experts, scanned and deferred bytes, working-set exits and net host room before
and after the scan. Convert the engine's rounded IEC log fields to whole bytes.
Require measured exits and sufficient room after the first scan. Main must
report no deferral. The candidate must place eligible pages last within the
mapped window and the original 8 GiB scan bound. Deferred bytes describe
scan order. Working-set exits do not measure free RAM or physical disk reads.

For `qwen4-host-gather` on Linux, use at least 16 cold prompt tokens to exercise
bounded host gathers. Both previews must fit without claims or trims. Read
the CUDA backend's device-to-host synchronization counter before and after each
turn. For every pair the candidate must reduce cold readbacks and must not
increase warm readbacks. Review the traces separately for latency and peak
memory changes.

## Inkling 2 Mini initial integration

Use `inkling2-reference` with required output `inkling2.json` only while main
cannot run `inkling2_loop`. Use the ordinary matched generation procedure once
main supports this model. Retain the runner, both builds and all inputs and
outputs described above. Include each additional file below in `fileHashes`.

1. Pin the IQ4_NL GGUF, Q8_0 projector and official Windows CUDA llama.cpp
   `llama-server` b13876 (6ea86e841) by their SHA-256 hashes in
   [inkling2.mjs](inkling2.mjs). Use the same indexed CUDA device for all runs.
   Set `modelSha256` to `inklingModel`. Write `inputs.json` from the exported
   `inklingInputs` string and `settings.json` as `{}` (UTF-8, no trailing newline).
   Hash both for the manifest. Use the exact PNG bytes pinned in the input,
   a 160×120 blue image and a 120×120 red image in that order. The
   [runner tests](runner.test.mjs) include the PNGs in base64.
2. Run both prompts independently in llama.cpp before the Hartsy comparison.
   Use the exported `inklingSettings` (seed 1, greedy, 128 tokens per response,
   thinking disabled, three loops, no draft) with the checkpoint's chat template.
   Preserve the ordered text and image parts. Retain raw requests, responses,
   tokenizer results, launch command and model loading log in `reference.log`.
   Save the independent answers as `reference.json`. Freeze these two files
   for all arms. The `generation` object must contain exactly `inklingSettings`
   plus `referenceSha256` and `referenceTraceSha256`, their respective file hashes.
3. Attempt normal loading on main. Require a real unsupported architecture or
   missing GGUF metadata diagnostic. Record it in the trace and on one line in
   `events.json`. Replay the frozen answers through the shared GGUF tokenizer.
   On the candidate, run both prompts using the native decoder and projector,
   without supplying reference completions. Keep the raw endpoint results in
   each run's trace. Write `events.json` with exactly `mode` (`replay` on main,
   `generate` on candidate), `refusal` (diagnostic on main, null on candidate)
   and `visionCompletionTokens` (positive count from the image response).
4. Write both `reference.json` and each build's `inkling2.json` with exactly
   `promptIds`, `tokenIds`, `text`, `textStop`, `vision` and `visionStop`.
   Match every rendered arithmetic prompt ID and every sampled ID including
   control and reasoning tokens through end_message. Omit only a terminal EOG
   if returned. Require visible text `42`, both stop reasons `stop` and each
   completion count below 128. The image answer must be blue then red, with
   no other words. Allow case, whitespace, one separating comma, semicolon,
   slash or hyphen and an optional final period. Main must replay the original
   image answer exactly. Each revision must repeat its own raw answer bytes
   and image completion count across the alternating pairs.

Inspect the logs for the specific main load refusal, actual tokenizer replay,
independent llama.cpp generation and unforced candidate generation on both
images. A missing file, device failure or unrelated error is invalid. The
receipt binds exact text IDs and normalized visible answers. It establishes
only this checkpoint and workload. It does not compare vision token IDs,
logits, other quants, longer contexts, tools or speculative decoding.

## MAGI-2 video and audio

Use `magi2-av` for matched text-to-video requests. Require `frames.rgb` (all RGB24 frames,
including the repeated final frame) and hash `stereo.f32` (interleaved little-endian PCM).
Set integer width, height, frames, fps (25), rateHz (44100), seed and steps in generation.
Use complete groups of four after the two boundary frames, at least six frames total.
Hash the complete model set, prompt and generation options. Compare every frame and both
audio channels exactly across two alternating pairs on CUDA.

For initial integration where main lacks the transformer, use `magi2-reference` with
the same decoded checks on fixed real latents through both builds' shared Wan and Oobleck
implementations. Retain the identical runner with any missing decoder adapters identified
in the proof. In addition hash `pytorch.f32` and `prediction.f32`, each three rows of 64
little-endian floats. The baseline replays the independent PyTorch prediction. The candidate
runs the native transformer on the same inputs. Bind the checkpoint, trace generator, inputs
and reference hashes before running. Require zero text and padding, per-modality relative L2
at most 5% and maximum absolute error at most 0.25, and repeatable candidate predictions.
Inspect the retained layer comparisons and real service output separately. This policy
cannot establish end-to-end equivalence with upstream or replace subsequent service comparisons.
