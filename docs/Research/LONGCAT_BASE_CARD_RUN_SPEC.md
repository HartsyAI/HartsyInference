# LongCat base full run: card-run spec

Purpose: settle where the 217 s per step (832x480, 93 frames, 50 steps, base release) and the 12 min 15 s load go. Findings and the reasoning behind this list are in `.claude/run-outputs/longcat-full-run-speed.md` (worktree, not committed) and summarised in PR #1494.

Status: not approved. No run starts until the user approves a GPU slot in the GPU session. Do not start, stop or create a RunPod pod, do not download weights, and do not touch the GPU queue or lock directories.

## Preconditions

- Build from the PR head (or main, for the baseline arm), with PTX rebuilt.
- Confirm the checkpoint on disk is the F32 base release (54.3 GB) and log its size.
- Host memory cap 48 GB (`systemd-run --user --scope -p MemoryMax=48G`), as in the reference comparison.
- One suite at a time. No benchmark or generation alongside.
- Record head SHA, GPU name and driver, host RAM, and the knob values of each arm.

## Instrumentation (separate scratch branch, not merged into #1494)

Build these timers on a scratch branch off the PR head. They are logged only and do not change output.

1. **Tile-height log.** At the call site of `TileRows` / `TileRowsFromDevice` in `src/HartsyInference.Cuda/CudaBackend.cs` (around line 6470), log one line per attention call: `sq`, `skv`, heads, free bytes, total bytes, chosen `Br`, tile count `ceil(sq / Br)`. Count calls per forward and per step.
2. **Streaming split.** Around `CudaStreamingWeightCache.BeginUploadAsync` and `CopyUpload`, sum host time per step: staging memcpy, H2D enqueue, and `AcquireStagingSlot` waits. Log bytes per step.
3. **Load phases.** In `LongCatRecipeSupport` around the load path: `LongCatCheckpoint.Open`, `HoldDenseAsBf16` (F32 read and BF16 conversion), `QuantizedWeightPolicy.PrepareForBackends`, `dit.LoadWeights`, `LoadProductionVae`, `LoadProductionUmt5` (including `EnsureSideModelAsync`), and the first denoise forward. Log wall time per phase and whether any download happened.
4. **Host RAM.** Log peak working set and committed bytes at load end, after step 1, and at the end of the run.

## Runs

All runs: 832x480, 93 frames, seed 1234, same prompt, default knobs unless stated.

- **R1 baseline (2 steps):** default knobs. Records load phases, tile log, streaming split, host RAM.
- **R2 tile-from-device (2 steps):** as R1 with `numerics.tileFromDevice=true`. Tests whether a larger tile changes the per-step time. Output may differ; report the difference, do not gate on it.
- **R3 full 50 steps, only if R1 shows a per-step time that scales to a total within the 7,800 s cap.** Otherwise stop after R1 and R2.
- **R4 mapped-BF16 check (only if a mapped BF16 release is available on disk; do not download):** `vram.streamHostCopyMb=0` vs a cap equal to all streamed bytes, two steps each, alternating arms. This is the only test of #1494's knob. Latents of the two arms must be bit-identical.

Run each arm twice and alternate them so thermal drift hits both.

## Reading the results

- If the per-forward time in R1 is dominated by attention while the tile count is high, the main cost is the query-tiled F32 attention with a tile height set by free VRAM. Next step: a fixed tile height under streaming, as its own PR.
- If the streaming split is a large share of the forward, the main cost is host staging of owned BF16. Next step: pinned owned copies, or a device-side dequant.
- If the load is dominated by the F32 read and conversion, the next step is an on-disk BF16 release or conversion once, cached.
- If R4 shows the knob helps a mapped release, decide separately whether #1494 is worth merging for those releases.

## Report

Return: head SHAs, command lines, the per-step table for each arm, the tile log summary, the load-phase table, host RAM peaks, GPU and driver, and whether each claim above is measured or still inferred.
