# FastFrames S and L

[Parity index and scope](../PARITY_VERIFICATION.md)

## FastFrames

(Apple, S 1.3B / L 14B) 🔬 (tiny random weights only)

**Rollout vs Apple's own code on a tiny random-weight model, 2026-11-24:** ml-fastframes `a65c592` run FP32 on CPU (torch 2.7.1 CPU image, not the pinned 2.9.1/CUDA; the dump replaces upstream's hard-coded BF16 and cuDNN-only attention), saved noise and prompt embeds as inputs; a non-square latent (8x12), 3 latent frames, bridged decoder, clean pass and KV refinement included.

C# CPU F32 (`FastFramesUpstreamParityTests`): latents relative RMS 5.5e-7 to 6.0e-7, 9 pixel frames 6.9e-7 (tolerance 1e-5); skipping the refinement moves frame 2 by 2.6e-2 and fails it.

Refiner and decoder also match double-precision loop transcriptions (`FastFramesRefinerDecoderTests`) and their loaders match the key names and shapes in the released S and L file headers.

**Released S failed the provisional 0.01 bound.** On four latent frames (CUDA 3060), relative RMS
was 0.026 for latents and 0.070 for pixels against upstream FP32. No equivalent L run was recorded. The CUDA parity evidence is on a synthetic decoder: `FastFramesDecoderGpuParityTests` on a 4090 at commit 498c3f228 (per #1214; date not recorded): exact GEMM lane 6.4e-8 (bound 1e-5); default TF32 lane 1.19e-4 at frame 0 (bound 1e-3).

The streamed-vs-resident test `FastFramesUpstreamParityTests.TheStreamedRolloutMatchesTheResidentOneOnCuda` is reported as passed by the GPU session; the repo holds no log, commit or date for that run. The renorm device-sync test `FastFramesRefinerGpuSyncTests` (#1209) has no recorded GPU run.

Oracle: `tools/parity/dump_fastframes_reference.py` (`checkpoint` mode replays the released weights once they are on disk).

## FastFrames S 1.3B, 81-frame clip (CUDA, RTX 4090, head aab021c53, Release CLI; run date 2026-11-27, generation started 00:26:46 -05:00)

🔬 (runs to completion; motion not judged against a reference)

`hartsy video "a cat walking through a sunlit garden" -m fastframes-s --frames 81 --seed 1`, 900 s timeout, rc 0, no OOM, no NaN. 81 frames, 832x480, 16 fps, 5.06 s, H.264; video sha256 `49d037b237deaeb78ef2e51a9cc933abfc06a87ae8faf0ac22dca45b0bcccb01`.

64 s generation wall; 20 timed denoise steps: mean 946.6 ms, min 808, max 1091, rising across the run (854 to 1091 ms). GPU-wide peak 19,965 MiB (0.5 s sampling).

Viewer's note on 5 of 81 frames: the same cat throughout, no washout, no repeating texture; the cat stays mostly crouched and does not clearly walk in the sampled frames. **Not judged:** whether the weak motion matches upstream for this prompt and seed.

No 81-frame upstream reference exists here; the only upstream comparison is the 4-frame S parity run (latent 0.026, pixel 0.070), which did not meet the provisional 0.01 bound. **Rising step time:** expected from the design.

Each frame attends to every earlier frame's cached keys and values, so the per-step cost grows with the frame index. Reported by the GPU session; the evidence is on the GPU host, not in this repo.

## FastFrames S 1.3B, real weights, RTX 3060

CUDA, RTX 3060, 2026-11-24, commit not recorded, before #1161. Date as written, not verified. Row added by #1243 (43d014241, 2026-11-26).

🔬 (runs end to end; washed out; not checked against upstream)

**81-frame text-to-video, 832x480, seed 1, prompt "a cat walking through a sunlit garden"**, fastframes-s (Causal Forcing++ generator read from `framewise-2step.pt` via the envelope reader, umT5 fp8 text encoder, KV refiner, pixel decoder). Opening the generator pickle worked.

Dry run (5 frames): 2 latent frames, denoise about 3.5 s. Clip: 21 latent frames, denoise about 10 min wall clock.

Per-latent-frame denoise rose from about 3 s to about 70 s once the process passed the about 8 GiB of VRAM Windows gives it and spilled to system memory (CUDA warning in the log); the other GPU user was at 24-28% util. Peak VRAM not measured on this card.

Frames: a coherent cat on grass across the clip, but washed out with a fine periodic texture. #1161 is the likely cause (device results read through views); the post-fix look is not checked, see the 4090 row below. Not compared with Apple's output. MP4 mux skipped (no ffmpeg on this machine), so the clip is 81 PNG frames.

Run logs, the run script and the contact sheet are kept in `.claude/run-outputs/fastframes-s/` in the main checkout (git-ignored, on this machine). The run predates the admission check (#1175): its 11.6 GiB frame cache would be refused on a 12 GB card. Not yet: a numeric check against upstream on real weights, the L run.

## FastFrames S 1.3B, real weights, RTX 4090

CUDA, RTX 4090, candidate 455d91273. Run date unknown. Commit dated 2026-11-25, row added by #1243 (43d014241, 2026-11-26).

🔬 (runs; look unchecked; not compared with upstream)

**81-frame clip, prompt "a cat walking through a sunlit garden", seed 1**. Figures from the GPU session's report, on the candidate 455d91273 (main plus #1173, #1178, #1209). That predates the run script (#1220). The figures: 93 s total, steps 0.85 to 1.1 s, peak VRAM 20.0 GB, all 30 blocks resident.

The frames and log are not in the repo. The PR bodies (#1175, #1178, #1209) cite these figures; none records a visual check of the clip. #1161 is the likely cause of the 3060's washed-out look. Not yet: the numeric check against upstream on real weights; the L run.

## FastFrames generator residency, real CUDA device

RTX 4090, driver 595.99.02, commit 4db50a67b. Run date unknown. Commit dated 2026-11-26, row added by #1292 (e47b15b6b, 2026-11-26).

🔬 (residency test passes; reported by the GPU session)

`ResidentThenStreamedClipsOnCudaReleaseTheGenerator` (`FastFramesUpstreamParityTests`): passed, 0 skipped, 12 s. After a resident clip the pin is resident and generator weights are on the device; after a streamed clip neither holds.

Negative control: with the streamed-branch `FreeWeights` line in `ReleaseOrKeepGenerator` removed (not committed), the test fails at "no generator weight may stay on the device after a streamed clip", as intended.

Reported by the GPU session; the evidence is on the GPU host (`/home/hartsy/evidence/fastframes-b1-pin-4db50a67b/`), not in this repo.

## FastFrames pipeline dispose, real CUDA device

RTX 4090, driver 595.99.02, commit 44a92f433. Run date unknown. Commit dated 2026-11-26, row added by #1296 (f8a7ee158, 2026-11-26).

🔬 (dispose test passes; reported by the GPU session)

`DisposingAResidentPipelineFreesTheGeneratorOnCuda` (`FastFramesUpstreamParityTests`): 1 passed, 0 skipped. After a resident clip some generator weight is on the device; after `Dispose` none is. Reported by the GPU session; the evidence is on the GPU host (`/home/hartsy/evidence/fastframes-dispose-44a92f433/`), not in this repo.

Merged to main as e47b15b6b (#1292).

## FastFrames S real-weights parity, CUDA (RTX 3060, this PC, GPU run 2026-11-26) — SUPERSEDED, not reproduced

🔬 (superseded by the 2026-11-27 row below; its 0.026 gap is unexplained, see the note)

Run on commit 61632038e, a local merge of #1312 and the harness, on branch `hartsy/fastframes-s-gpu-run`, which is local and unpushed. The harness `FastFramesRealWeightsParityTests` is on the pushed branch `hartsy/fastframes-s-parity` (commit 86d2d20b0, the numpy-save dump).

The comparison is against Apple's FP32 run (4 latent frames, `io.safetensors` from that dump, seeded random prompt embeddings). Engine on CUDA (F16 weights and slots) vs upstream FP32: latent relative RMS 0.0130, 0.0220, 0.0257, 0.0251 per frame; pixels worst 0.0702 over 13 frames.

Provisional bound 0.01 (not measured); the BF16-vs-FP32 floor is not yet measured, so the bound is unset. No pass claimed. **Note:** these figures (latent 0.026 worst, pixel 0.070) are within the bounds set after this run (latent 0.04, pixel 0.10).

The L comparison is not yet run: the BF16 reference (the L reference run on the server's CPU) and the L engine comparison (on the RTX 4090) wait for the streaming harness.

## FastFrames L clip, real weights (H100 80GB, rented pod, 2026-11-26, commit faf1ca684)

🔬 (one clip; eyeballed only; no parity)

81 frames at 832x480, prompt "a cat walking through a sunlit garden", seed 1, `fastframes-l` via the CLI: 293 s total; denoise 5.6 to 6.7 s per latent frame over 21 frames; peak VRAM 79,539 MiB of 81,559 MiB (sampled with nvidia-smi every 2 s). All four L files matched their sha256 before the run.

Frames looked at by eye (contact sheet of 11 frames plus one full-resolution frame): a consistent cat on grass, natural colours, no washout seen. Not checked: parity against upstream (no L reference dump), the streamed or resident L paths, the L F16-slot path test, and any Vulkan or quant path.

The run used ffmpeg-less PNG output (no MP4).

## FastFrames CUDA parity tests, real CUDA device

RTX 4090, commit 1b43ad3cd. Run date unknown. Commit dated 2026-11-26, row added by #1299 (8326f0856, 2026-11-26).

🔬 (all 14 `FastFramesUpstreamParityTests` pass; reported by the GPU session)

14 passed, 0 skipped at 1b43ad3cd, including the residency and dispose CUDA facts; the mid-clip dispose change is in this run. Reported by the GPU session; the evidence is on the GPU host (`/home/hartsy/evidence/fastframes-followup-1b43ad3cd/`), not in this repo. 1b43ad3cd is the #1296 head; #1296 merged as f8a7ee158.

## FastFrames S 1.3B, API route `/v1/native/video/stream`

RTX 3060, 2026-11-27, server built from commit 5220dab1f, the #1412 head. Merged as f6610b5fc.

🔬 (route runs end to end; output not judged against a reference)

`POST /v1/native/video/stream`, model `fastframes-s`, 9 frames at 832x480, 16 fps, seed 1, with `settings.set` `paths.sideModelAutofetch=false` on the request; weights from the worktree `Models` folder (no download). HTTP 200, 9 `frame` events and one `complete` event (`frames: 9`), 280 s wall including the first build.

Server log: `FF-S ready (30 layers, inner 1536)`, `FF-S/denoise: 30 blocks, resident prefix 30, streamed 0`, cuDNN SDPA engaged. The run held the GPU lock (`.claude/gpu-lock.d`), taken by mkdir and released by removal. Logs and the stream are in the side-session notes (`api1-run/`), not in the repo.

## FastFrames S 1.3B, Vulkan real weights (RTX 3060, this PC, 2026-11-27, commit 0e87b7c30 = the bounds PR #1418 head; harness from 161c64cb4)

🔬 (passes the S bounds set after the 2026-11-26 measurement, latent 0.04 and pixel 0.10, but on a 2-latent-frame reference of unrecorded provenance, so not a verified 4-frame result)

**Build state:** the run used the working tree, with the bounds edit still uncommitted. That edit is the content of 0e87b7c30, committed afterwards with identical test code.

The later #1418 commits change comments only. `FF_REAL_PARITY_BACKEND=vulkan`, generator `framewise-2step.pt`, kv refiner and pixel decoder from the catalog folder, reference `io.safetensors` with **2 latent frames and 5 pixel frames** (F32).

The reference was found in the local scratch folder, dated 2026-11-24 by file time, and its producing commit is not recorded, so treat it as unverified; the 4-frame reference of 2026-11-26 is not on this PC.

Worst latent relative RMS 0.0172 (frames 0 and 1: 0.01417 and 0.0172) against bound 0.04; worst pixel relative RMS 0.01369 over 5 frames against bound 0.10. Test passed in 25 s (169 s wall with the build).

Run under the GPU lock (`.claude/gpu-lock.d`), taken by mkdir and removed afterwards; the gate refused one earlier attempt because the card was at 13% utilisation.

## FastFrames S 1.3B through SwarmUI (separate instance, RTX 4090, 2026-11-27, extension 60c275859 on engine 89ff455ea; extension merged as 19ea29a51)

🔬 (HTTP 200, 9 frames, and a visual check passed: all 9 frames viewed; VRAM not sampled; no reference comparison)

`kv_refiner.safetensors` selected in SwarmUI. The extension resolved it to the generator beside it, `framewise-2step.pt` (from the extension's resolver, not the engine log; the log `FF-S ready (30 layers, inner 1536)` does not name the file). 9 frames at 832x480, 16 fps, 167 s wall, HTTP 200.

Visual check: matches "a person speaking", natural colour, no visible artefacts, the mouth moves, small smooth motion, no repeated frames. The 3060 rerun is queued and will be recorded separately.

## FastFrames S 1.3B, real weights vs a 4-frame FP32 reference

RTX 3060, 2026-11-27. Engine built from `c1d97a0ef` (origin/main then. The harness and the engine are the same commit). Dumper at `790e635c3` and `e7d2394c3`.

🔬 (passes the set bounds, latent 0.04 and pixel 0.10, with wide margin; the reference's converted generator is confirmed equal to the engine's read of the pickle, all 825 tensors bit for bit (#1436), but not checked against upstream `torch.load`)

CUDA: worst latent relative RMS 0.000532 (frames 0 to 3: 0.000513, 0.000532, 0.000509, 0.000500), worst pixel 0.002072 over 13 frames. Vulkan: worst latent 0.000519 (frames: 0.000485, 0.000519, 0.000495, 0.000488), worst pixel 0.001266 over 13 frames. Both `auto` streaming, all 30 blocks resident, 4 latent frames.

**Reference:** upstream FP32 (a65c592) on CPU, 4 latent frames, seeded prompt embeddings (`prompt512.safetensors`, seed 0), generator read from **`framewise-2step.safetensors`**, the engine's converted copy, not the pickle.

Its producer is `tools/fastframes/ConvertGenerator` at commit `c8300b3d3`, on `hartsy/fastframes-s-parity` and **not on main**; input sha256 `8f899a01…` (the catalog pin), output sha256 `3670ad42…` (5,676,092,679 bytes, 825 F32 tensors).

The converted file's exact build is not recorded (file dated 2026-11-26 15:37; converter commit 15:53). **Conversion:** the converted file equals the engine's read of the pickle, all 825 tensors bit for bit (`FastFramesConversionTests`, #1436, run on the CPU).

That is the engine's reader on both sides; the pickle is not checked against upstream `torch.load`, which the GPU runbook does not allow for a `.pt`.

**The earlier 0.026 row (2026-11-26) is superseded, not reproduced:** its reference was a different dump (dumper `86d2d20b0`, upstream loader on the pickle under the fp32 alias) and its engine was `61632038e`, a local unpushed merge that is not on main; its 4-frame `io.safetensors` is not on disk.

The 50x gap is unexplained: candidates are the engine commit, how the reference read the pickle (upstream loader vs engine reader), and the prompt and noise. This is not a verdict on either engine.

## FastFrames S 1.3B, real weights vs the 4-frame FP32 reference, CPU

CPU backend, 2026-11-27. Engine built from `c1d97a0ef`, the same build as the CUDA and Vulkan rows.

🔬 (passes the set bounds, latent 0.04 and pixel 0.10, by a wide margin; the same converted-generator caveat as the CUDA and Vulkan rows applies, see #1436 and #1435)

CPU lane (F32 weights, F32 slots): worst latent relative RMS 7.862E-07 (frames 0 to 3: 6.573E-07, 7.862E-07, 7.235E-07, 7.072E-07), worst pixel 2.076E-06 over 13 frames. Auto streaming, all 30 blocks resident. The run took 20 min 46 s of test time (21 min wall). Free RAM 30.7 GB at start, 27.8 GB at end.

Run at below-normal priority under a 30-minute budget. The CPU lane is about 600 times closer to the reference than the CUDA F16 lane (latent 5.3E-04), as expected for F32 against the FP32 reference.

## FastFrames S 1.3B through SwarmUI, RTX 3060 on the GPU server (2026-11-27; job-level run, extension merged as 19ea29a51)

🔬 (job passed: HTTP 200 and a peak of 9,255 MiB; visual check of frames 1, 5 and 9 passed: a realistic woman against a plain wall, mouth moving, identity and background steady, no visible defect; frames 2 to 4 and 6 to 8 were not viewed)

SwarmUI job on the 3060 with `kv_refiner.safetensors` selected; the extension resolved the generator beside it. Wall time 52 s, peak 9,255 MiB. Output `...-a person speaking-fastframes-skv_refiner.mp4`. The extension commit the instance ran was `60c2758` (the PR #54 branch head; merged as `19ea29a51`).

Engine: the instance did not use a published package. The extension was built with a local engine from a clean checkout at `89ff455ea` (main, #1410). The engine DLLs were built at 03:49:52 on 2026-11-27, before the 09:41 run, and were not checked against that commit (local build, not verified against the DLLs).

Quality is not judged here: the 4090 run's visual check (PR #1426) is a different run.

## FastFrames S 1.3B, real weights vs upstream, 21 latent frames

81 pixel frames, 832x480. GPU and PC reports. Run date and backend not recorded.

🔬 (passes the set bounds, latent 0.04 and pixel 0.10, with wide margin)

Reference: upstream ml-fastframes `a65c592`, FP32, CUDA, TF32 off, cross-checked with CPU to about 1e-6; seeded prompt embeddings `prompt512.safetensors` (copied from the S run, sha256 `91fb3000…`), seed 0.

The reference's generator is the engine's converted copy `framewise-2step.safetensors` (sha256 `3670ad42…`, 825 F32 tensors, equal to the engine's read of the pickle, all 825 bit for bit, #1436); the engine read the pickle.

Metric: worst latent relative RMS **0.000531** (bound 0.04); worst pixel relative RMS **0.00215** over 81 pixel frames (bound 0.10). Not checked: the converted copy against upstream `torch.load`. Per-frame latent values are not in the reports.

## FastFrames S 1.3B, speed on RTX 4090 against upstream Python

81 frames, 21 latent frames, seed 1. Engine `969d97066`, measured at `afaecbf67`. GPU and PC reports, 2026-12-02. Python reference card and exact run date not recorded.

🔬 (single runs; the engine is 1.09x Python per latent frame, precision not matched)

Metric: per-latent-frame DiT denoise (frames 1–20) and rollout (DiT, refine and other; decode excluded). Engine: DiT median **0.230 s**, rollout about **0.29 s**, clip wall 29 s, peak VRAM 13.4 GB.

Python (ml-fastframes `a65c592`, bf16, the same clip with precomputed prompt embeddings, timers synced around each `_predict`): DiT median **0.211 s**, rollout mean **0.266 s**, total wall 12.5 s including 6.2 s of load. Ratios 1.09x (DiT) and 1.09x (rollout).

Caveats: Python ran bf16 and the engine its default precision; the engine's 30 s wall includes model load; one run each.

## FastFrames S 1.3B, engine speed series on RTX 4090

81 frames, seed 1, frame hashes identical in every run. GPU and PC reports, 2026-12-02.

🔬 (absolute numbers per engine commit; single runs)

Per latent frame, frames 1–20. `b300aa651` (#1521): DiT median 0.347 s, refine about 0.55 s, 0.94 s per frame including refine, clip wall 42 s, peak VRAM 19.8–20.0 GB. `38d6482a7` (#1523, #1524): DiT median 0.276 s, refine about 0.029 s, wall 30 s, peak 13.1 GB. `969d97066` (#1525; measured at `afaecbf67`): DiT median 0.230 s, wall 29 s, peak 13.4 GB; frame 1 step 0 125 to 70 ms; frame 20 step 0 208 to 159 ms.

Open: the cuDNN attention rate and the device-side Fill (see the details in MODEL_STATUS_VIDEO.md).

## FastFrames L 14B, real weights vs upstream, 4 latent frames

BF16 reference with block offload, engine with `FF_REAL_PARITY_STREAMING=auto`. Backend, card and run date not recorded.

🔬 (passes the L bounds set before any L figure: latent 0.04, pixel 0.10)

Reference: upstream ml-fastframes `a65c592`, `dump_fastframes_reference.py checkpoint --model ff-l --precision bf16 --device cuda --offload-blocks`, 4 latent frames, seed 0, the generator read from `dit.safetensors` via `--dit-file`. Engine: 13 of 40 blocks resident.

Metric: worst latent relative RMS **0.0087** (bound 0.04); worst pixel relative RMS **0.03998** (bound 0.10). Not checked: the generator read against upstream's own loader; a full clip against upstream (none run); L speed against upstream Python (not run).

## FastFrames L 14B, RTX 4090 24 GB, clean card, defaults, 9 and 81 frames

Engine `3b69434f3`, #1521. GPU and PC reports, 2026-12-02.

🔬 (both clips complete; not checked against a reference; the 81-frame slowdown was explained by #1530, see the 2026-12-03 row below)

9 frames: completes, wall 140 s, peak 23,982 MiB, host 19.6 GB, prefix 15 of 40; seven recovered `[CudaMemory] OOM on async first attempt` retries (the first evicted 2,715 MB of cast cache). Before #1521 the same run ran out of memory.

81 frames: completes, wall 928 s, peak 23,276 MiB, host 49.4 GB, no OOM, prefix 19 of 40, frame cache offloaded (1,279 MB resident). Denoise 17–33 s per latent frame for frames 2–15, 52–115 s for frames 16–21; GPU utilisation fell from about 28% to 6% in that window.

Cause not proven (no swap or page-cache samples; host peak 47.1 GiB of 62.6 GiB). An earlier uncontrolled run took 1,155 s (not an A/B).

## FastFrames L 14B, RTX 4090 24 GB, 81 frames after #1530

Checkpoint `fastframes-l/dit.safetensors`. CUDA. Engine `0019bb086`. Clean card, Swarm and ComfyUI paused. Defaults. 62.6 GiB host RAM. GPU report, 2026-12-03.

🔬 (completes in 419 s; reference: none, no Python L run exists; frames not compared with another build)

Metric: wall clock, per-latent-frame denoise, stage profile, disk reads. Wall 419 s against the earlier 928 s measurement at #1521 (other conditions; not an A/B).

Prefix 19 of 40, 21 blocks streamed (14,077 MB per forward), kept as host copies read from the file once; frame cache offloaded, 25,593 MB F16, all page-locked, of 46,970 MB available. Peak VRAM 23,335 of 24,564 MiB; lowest MemAvailable 5.3 GiB; swap-in 254 kB.

Denoise 9.7–14.6 s per latent frame; frames 2–15 average 10.7 s, frames 16–21 average 12.9 s (1.20x, the cache upload growing with the prefix from 0.9 to 3.1 s per step).

Frames 1+ stage profile (40 forwards): self-attention 97.8 s (cache upload 80.0 s), block stream 12.1 s, FFN 7.7 s, cross-attention 4.0 s, rest 1.0 s; frame 0 block stream 78.9 s. Disk reads 30.5 GB, about 30 GB in the first 3 minutes, then under 0.3 GB per minute.

81 PNG frames and `video.mp4` written; frames 1 and 81 viewed and show the prompt. **Not verified:** no frame hashes compared with another build; `video.mp4` not checked; no Python L run; the 1.20x late-frame growth remains.

## FastFrames S 1.3B at 12 GB, 81 frames (RTX 3060 GPU box and RTX 3060 PC; GPU test-session and PC agent reports, 2026-12-02)

🔬 (runs on the GPU box; the PC refuses 81 frames on main and #1521 for host RAM)

GPU box, #1521 and main: 243 s and 240 s, byte-identical outputs (82 files), peak 9.0 GB, host peak 31.5 GB, frame cache 767 MB offloaded, prefix 30 of 30.

PC (about 9 GB free host RAM): 81 frames refused with "FF-S needs 11901 MiB of host memory for the offloaded frame cache (21 latent frames); the host has 8967 MiB available"; 49 frames 116 s on #1521 and 175 s on main.

After #1523 (F16 cache, 6,690 MB resident for 81 frames against 11,901 MB F32): 49 frames about 31 s (was about 84 s); 81 frames re-place with the cache offloaded, 178 s (main 191 s).

## FastFrames S 1.3B through SwarmUI, RTX 4090, separate instance

GPU and PC reports, 2026-12-02. Engine `2.0.0-alpha.455` from nuget.org. Extension main `9f2b557`, then #59 head `153f690`.

🔬 (9 and 81 frames generate; no visual or reference check recorded for these runs)

9 frames: MP4 H.264, 832x480, 16 fps, generation 58.1 s (wall 61 s, first run). 81 frames: 5.0625 s of video, generation 22.5 s (wall 23 s). Swarm records the model as `fastframes-s/kv_refiner.safetensors`; a bare `fastframes` resolves to `fastframes-l/dit` through Swarm core's name matching. Weights copied, not downloaded.

L through Swarm: not run.

## FastFrames S `kv_refiner.safetensors`, GPU box replacement (2026-12-02)

🔧 (note)

The file on the GPU box did not match its catalog pin and was replaced from the Hub; the old file is kept as `.superseded-2026-12-02`. S rows measured on that box before the replacement may have used the other file.
