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
