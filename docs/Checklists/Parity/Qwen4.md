# Qwen4-35B-A3B numerics and kernel checks

[Parity index and scope](../PARITY_VERIFICATION.md)

## Qwen4-35B-A3B step-8 divergence (device numerics) — open

Records: 35B Q4_K_M GGUF, 5 prompt ids, 32 greedy steps, from the GPU box (`/mnt/model-storage/scratch/qwen4-jobs/out/`: probe-b-3060, probe-4090-single, probe-c2-placement; extract `parity-extract-2026-12-05.txt`).

- Tokens: 4090 single and split (layers 0-25 on the 4090, 26-39 plus lm_head on the 3060) agree on all 32 steps. The 3060-only run agrees on steps 0-7 and first differs at step 8 (3060 picks 6924, both 4090 runs pick 53347).
- Logits at the same context: step 0 top-1 differs by 0.117 (3060 vs 4090 single). At step 8 the 3060 top-2 are 6924 16.451 and 53347 15.961 (margin 0.490); the 4090 single top-2 are 53347 16.244 and 6924 15.907 (margin 0.337). The 3060-vs-4090 delta on those tokens is 0.54 and 0.28.
- Same-card split vs single differs by 0.15 at step 0 and by 0.03 at step 8.
- **Not yet decided.** No reference exists for the 35B, so none of the three records is shown to be correct. The step-8 flip is not shown to be a near-tie: the margin is smaller than the device delta, which is not the same as being within 1e-3.

**Controlled tiny-fixture run** (`Qwen4NumericsProbeTests`, commit `d17438058` — the tie-band gates were widened to all arms in `1ac50c39d`; the 3060 has run the gated version, the 4090 has not — tiny checkpoint, 8 positions, CPU reference; both cards 1 passed, 0 skipped, under 5 s each):

| Card | CUDA F32 max abs vs CPU (bound 1e-3) | CUDA packed Q8 relRMS vs CPU (bound 0.03) | Q8 vs CPU-dequant relRMS | Top-1 flips |
|---|---|---|---|---|
| RTX 3060 (PCI 03:00.0) | 2.38e-7 | 0.01345 | 0.00452 | 1, position 7, CPU margin 3.44e-4 (inside 1e-3 band); the flip is in the quantized arms — cpu_dequant and cuda_q8 pick 325 while cuda_f32 keeps the reference's 115 |
| RTX 4090 (PCI 04:00.0) | 3.79e-4 | 0.01338 | 0.00450 | 1, position 7, same |

CPU-dequantized weights vs CPU reference: relRMS 0.01246, so the Q8 quantization itself is the largest error source at this size, and the device kernels contribute relRMS 0.0045 against the dequantized reference (the two combine roughly in quadrature to the 0.0134 total).

Reading: at tiny scale both cards are within the stated tolerances, and both flip the same near-tie position. The 4090 F32 error is about 1,600 times the 3060's (3.8e-4 against 2.4e-7); it is inside the bound but its cause is not yet identified. The leading suspect is TF32: the probe has not yet been rerun on the 4090 with TF32 off for GEMM and SDPA (the `Tf32Gemm=… Tf32Sdpa=…` startup line names the knobs); a drop to about 1e-7 would identify it, and TF32 would then be a direct candidate for the step-0 0.117 delta on the 35B. The tiny fixture does not use the real 35B shapes or Q4_K experts, so this does not show the 35B step-8 flip is numerical.

**Still open:** the device-level comparison on the real 35B GGUF (a per-layer residual checksum at step 0 to find where the 3060 departs; the split result points at layers 0-25). Both real-model runs need the user's yes in their own session. The missing reference is planned in [QWEN4_POD_RUNBOOK.md](../QWEN4_POD_RUNBOOK.md): llama.cpp on the same GGUF and the Hugging Face release, teacher-forced at the same contexts, with TF32 off as a reported arm. The llama.cpp half has run once since (2026-12-09, one prompt, pre-series engine; see the series table below); the Hugging Face half and the TF32-off arm have not. The 3060 and 4090 records were made by the earlier probe, since replaced by `Qwen4RealWeightsGpuTests`.

Caveat for the packed Q8 test: its top-1 tie-band rule (flip margin below 1e-3) was added after a run showed a flip at a 3.4e-4 margin. It is a post-hoc criterion; it is called out here, not changed.

## Qwen4-35B-A3B sparse selection on the device (long context) — partly verified

The device route of the indexer selection and the paged attention over the selected groups (PR #1776) against the host route it replaced. Tiny `tiny_sparse` on the CPU (budgets of one and two groups): every hidden value within 1e-5 over prefill, step decode, passes, appends and regeneration; the no-selection control differs by more than 1e-3. Real-shape trunk on an RTX 4090 (head dim 256, budget 64, TF32 off): within 2e-3 of the largest value, the control differs by more than 4x that. Real Q4_K_M weights on an RTX A6000, teacher-forced 16 steps on the exact-F32 eager path (`numerics.sdpaNoTf32`, `numerics.noTf32`): 8,192-token prompt, top-1 17/17, mean top-20 KL 0.00056 (passes the 0.01 gate); 2,048-token prompt, top-1 16/17 (a 0.025-nat near-tie), mean KL 0.012 (misses the gate; step 0 there has no selection, so it is the prefill kernel swap). For scale, main's TF32 default against the same reference is 0.011 at 2k and 0.0009 at 8k. **Exact mode after the fix** (`numerics.sdpaNoTf32` now builds the model on the reference route: dense F32 SDPA over a host mask below the budget, the host indexer past it): main `f8260f80f` exact against this branch `4171193ee` exact on an RTX A40 48 GB (driver 595.112.13, CUDA 13.2), AtomicChat Q4_K_M 38.5 GB, every expert resident, teacher-forced on main-exact's tokens. Gate fixed before the run: step-0 KL at most 1e-6 and median KL orders below 5e-4. Result: the logits files are **byte-identical** at 31 tokens + 160 steps, 1,569 + 32, 6,219 + 32 and 24,387 + 32 (KL 0 at every step). Default against main-exact (full-vocabulary KL, stdlib): 31 tokens main 0.0204 / branch 0.0222 (both 6 flips in 160 steps); 1,569 main 0.0028 / branch 0.0026; 6,219 main 0.0026 / branch 0.0024; 24,387 branch 0.0018 (main default not run at 24k). Not run: the two-card split and expert offload.

## Qwen4-35B-A3B series kernels (#1782 to #1797, alpha.478) — checked against their own composed ops and exact-knob logits; llama.cpp comparison pre-series

Real weights are the owner's AtomicChat Q4_K_M (38.5 GB) or the official ggml-org Q4_K_M (three shards); each row's PR body says which. Tolerances were fixed before measuring. "Exact knobs" is `numerics.sdpaNoTf32=true;numerics.noTf32=true`, which keeps the host n-gram layer and the reference attention route. The PR bodies hold the raw tables; the two-card box's raw outputs were not committed.

| Path | Verified | Backend, precision | Evidence | Open |
|---|---|---|---|---|
| Whole model against llama.cpp (the only external reference) | Top-1 155 of 160, mean KL 0.0072 (top 10 renormalised), one prompt, 160 teacher-forced steps | ggml-org Q4_K_M on a pod, engine `1553cc2d1`, TF32 on, llama.cpp build 279ba5e94 | 2026-12-09; [MODEL_STATUS_LLM.md](../MODEL_STATUS_LLM.md), Qwen4 section, real-weights row | **Predates the series** (engine `1553cc2d1`, not on main: unmerged branch `perf/qwen4-host-simd`). One prompt, not the runbook's four; re-run on the series head on two prompts (second row below); the Hugging Face release never compared |
| Whole model, series default knobs against exact-knob logits | A40, teacher-forced 160 steps: 512-token prompt mean KL 0.0067 (main default 0.0055), top-1 160 of 161; 2,048 tokens 0.0062 (main 0.0057), 156 of 161. Exact knobs byte-identical to main (KL 0, 161 of 161) at the heads those runs used; the final head is not (next row). Two-card box (4090 + 3060), 161 forced tokens, at the head of #1786 (before #1782, #1787 and #1792): default mean KL 0.0099 against main-exact, main's own default 0.0096, exact knobs byte-identical to main at that head | CUDA F32 trunk, TF32 on in the default arms | #1782, #1787 and #1793 PR descriptions (A40, A6000); the two-card gate is in #1776's description; raw files not committed | Each default-on kernel below moves logits at main's own noise level, not to zero |
| Whole model at the final head (`95d937830`), exact knobs against the pre-series main `cfbcd0fdf` | **Not byte-identical.** 36-token prompt, 161 teacher-forced steps: top-1 98.7 % excluding ties, 2 flips, mean KL 0.0102, max 0.380. 2,000-token prompt: 99.4 %, 1 flip, mean 0.0021, max 0.038. Bisect: identical to `cfbcd0fdf` through #1785 and the reuse commit; the first difference is #1787's MoE experts from the quantized stacks (`75217349b`), and the device decode commit of #1782 (`5efdd0336`) moves the logits again; every commit from there on equals head. The difference enters with those commits and no knob undoes it (with the new numerics knobs off the head still differs: mean KL 0.0143 on the short prompt, 0.0024 on the long one) | 2 x RTX 4090 pod, CUDA, the owner's 38.5 GB Q4_K_M, two cards, single card and offload placements all differ | `.claude/run-outputs/lane-f/progress.txt` (G4 compare and bisect lines) | Which kernel carries the difference is not isolated; the earlier byte-identical results (A40 tables, the two-card gate at #1786) were at earlier heads |
| Whole model at head: default knobs against exact knobs, and both against llama.cpp | Default against head-exact: 36-token prompt top-1 99.4 %, 1 flip, mean / median / max KL 0.0082 / 8.4e-5 / 0.235; 2,000-token prompt top-1 100 %, mean 0.0032, max 0.112. The step graph and eager runs are byte-identical to each other. Against llama.cpp (build `08c00f2be`, teacher-forced, 160 steps, KL over llama.cpp's top 10 renormalised): 36-token prompt, pre-series exact top-1 96.9 %, KL 0.0188; head exact 95.0 %, KL 0.0181; head default 94.4 %, KL 0.0218. 2,000-token prompt: pre-series exact 99.4 %, 0.0042; head exact 100 %, 0.0040; head default 100 %, 0.0040 | CUDA, two cards, TF32 on in the default arms | same files | Two prompts; the head is as close to llama.cpp as the pre-series engine on this pod, not closer or further by more than the noise of one prompt |
| Conversation reuse against none, through the API (`vram.textContextTokens=32768`) | Follow-up turns give the same reply with reuse on and off. Turn 1 of a 29k-token prompt at temperature 0 differs (reuse on prefills in two passes around the saved state); with the exact knobs the replies are identical, so the cause is float order. A turn at 34,367 tokens, past the reserved context, is prefilled in full with no log line | CUDA, two cards | `.claude/run-outputs/lane-f/g5/api/` (`reuse4_compare.txt`) | The silent full prefill past the reserve is unlogged |
| Device n-gram layer (`ngram_step_f32`, `numerics.qwen4DeviceNgram`) | Host path and device path equal to 1e-3 over interleaved steps; step graphs equal eager byte for byte | CUDA F32 | `Qwen4CachedDecodeCudaTests` (uneven chunks), `Qwen4StepGraphCudaTests`; decode KL between the two paths 0.0006 (A40) | The kernel runs on GPU only; the CPU lane runs the ring, catch-up and roll-back state machine bit for bit against the host-table route (`Qwen4NgramRingModelTests`, a CPU backend that reports CUDA and serves the step as composed ops) |
| Grouped Q8_0 projections and lm_head (`LinearMulti`), Q8_0 gated read (`hc_gated_q8_0`), many-row gated read (`hc_gated_rows`) | Bit for bit against one `Linear` per weight (1, 3, 4 rows) and against the F32 read of the decoded weights (1, 8 fused rows; 9 composed) | CUDA, Q8_0 with DP4A | `Qwen4LinearMultiCudaTests`, `HcGatedQ8ReadGpuTests`, `Qwen4GatedResidualCudaTests` (A6000, A40) | Neither bit-for-bit test asserts that the fused kernel launched: when it declines, the fallback gives the same bits |
| Gated DeltaNet fused decode step (`ssm_decode_step_f32`) and staged prefill scan (`ssm_prefill_f32`) | Fused step equals the composed ops bit for bit over six steps, both gates; staged scan checked in the SSM GPU lane | CUDA F32 | `SsmGatedDeltaStepGpuTests` (asserts the op is served), `SsmDeltaPrefillGateGpuTests` (A6000) | No Vulkan form |
| Single-row decode attention over selected pages (V.6) | Within 2e-5 of the host-length decode at 1 to 1,400 keys, eager and replayed from one graph; asserts the route | CUDA F32 | `Qwen4DeviceDecodeAttentionCudaTests` (A6000) | |
| Grouped MoE tensor-core experts (`moe_grouped_mma`, `numerics.moeGroupedMma`) | Direct route within 4.5e-3 of the scale of an F64 reference (bound 1e-2), no worse than 1.25 times the cuBLAS stack route (5.2e-3 to 6.8e-3); the whole block within 2.2e-3; repeat runs bit-identical | CUDA, BF16 tensor cores, sm_80 and newer | `MoeGroupedMmaParityTests` (A6000) | The test does not assert the kernel ran, so on a card that falls back both arms are the stack route (review finding, owned by the MoE lane) |
| Grouped expert offload (`numerics.moeGroupedOffload`) | Cached-only, miss-only and mixed passes equal the resident grouped path bit for bit; offload 8k teacher-forced top-1 16 of 17, mean top-20 KL 0.0020 (round 1 default 0.0020) | CUDA, Q4_K and Q5_K, Q6_K, Q8_0 | `MoeGroupedOffloadTests`, `MoeGroupedOffloadPlanTests`; #1787 (A6000, A40) | Split and offload speed measured on 2 x RTX 4090 (MODEL_STATUS_LLM, pod row), not on the 4090 + 3060 pair |
| Paged prefill attention in F16 (F.11, `numerics.pagedPrefillF16`) | Kernel within 4e-3 of the host reference and of F.10; in the real-shape trunk (head dim 256, budget 64) every hidden value within 1e-2 of the largest | CUDA, F16 tensor cores for QK and PV, F32 softmax | `PagedPrefillGpuTests` (RTX 3060, then the A40 pair), `Qwen4DeviceSelectionCudaTests.Cuda_TheBlockRow_MatchesThePerRowRow` (3060) | Whole-model effect is inside the default-knob rows above |
| Prefix reuse and the n-gram ring across marks | A rolled-back conversation equals a fresh run bit for bit; at 6,531 tokens the first question token's KL against one pass over the same ids is 0.0056 (main 0.0057) | CUDA | `Qwen4PrefixReuseCudaTests`, `Qwen4PrefixReuseTests` (CPU) | |
| Two-stage pipeline (`numerics.qwen4StagePipeline`) | Pipelined passes and the decode after them equal the serial passes bit for bit (tiny, tiny_ple, tiny_sparse); 8k pipelined split top-1 16 of 17, mean top-20 KL 0.0020 | CUDA pair (A40), CPU pair in the CPU lane | `Qwen4StagePipelineTests` | No record on the 4090 + 3060 pair |

## Checkpoint and consumer runs

### Checkpoints, licences and pins (read from Hugging Face on 2026-12-15)

The official release `Qwen/Qwen4-35B-A3B` is Apache-2.0 (its card). The catalog's `qwen4exp` is `ggml-org/Qwen4-35B-A3B-GGUF` (Apache-2.0, card): three Q4_K_M shards and `mmproj-Qwen4-35B-A3B-Q8_0.gguf`; the four sha256 values in `ModelCatalog.cs` equal the repository's LFS ids (the Q4_K files carry the same ids as the Q4_K_M ones).

Not re-hashed from downloaded bytes in this pass. The owner's uncensored fine-tune `AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF` (an abliteration of the same base) states `license: apache-2.0` in its card and ships an Apache-2.0 `LICENSE`. It is not in the catalog.

Its Q4_K_M is two shards on Hugging Face (24,496,398,624 bytes, sha256 `0348b2cef11d8364a3c24da4ff85bcedda56e1d2bf32a8c6920f3045b107eb82`; 14,080,315,584 bytes, sha256 `4efe6316660dd33f098820555c7f94b5c4d8c895421185b228314be08c8fd651`) and its mmproj files are BF16 and F16 only; the 38.5 GB file the real-weight runs used (the 4090, A40 and A6000 rows) has no recorded hash, so a pin for it cannot be taken from the LFS ids.

### Two-card pod gate at the series head

2026-12-15/16, 2 x RTX 4090, driver 595.112.13, CUDA 13.2, 127,909 MiB RAM, a 114.6 GiB container limit, engine `95d937830`, the owner's 38.5 GB Q4_K_M.

**SwarmUI-LLMAssistant end to end:** 10 of 10 steps passed on the pinned engine (`0.0.0-e2e.95d937830`), placement `Split cuda [0,21), cuda:1 [21,40), every routed expert resident`: a plain reply, thinking apart from the answer, two tool calls with their results fed back, a 19k-token pasted file (about 7,700 prompt tokens/s to the first text), an image question, Stop, a new chat, and unload.

Prefix reuse on a 23,403-token chat: turn 1 first output after 2.80 s, turn 2 after 0.10 s with 23,407 of 23,437 tokens reused. Decode through the extension was 83 to 142 tokens/s after the first text (109 on the first reply, 48 on the tool-call step).

The same 10 steps also passed with one card shrunk to 12 GB, and with both shrunk to 12 GB so that 6.2 GB of experts stay on the host (placement `Split ... with per-stage expert offload`); decode there was 25 to 30 tokens/s on plain replies and 15.5 on the tool-call step.

**GPU lane:** the whole LLM.Tests `Category=GpuIntegration`: 420 passed, 0 failed, 153 skipped; the two-device and stage-pipeline tests ran.

**Speed against llama.cpp (build `08c00f2be`, same pod, same prompts):** prefill 3.2k against 3.9k tokens/s at 2k, 7.2k against 8.0k at 32k (from the CLI's first-token time); decode about 103 against about 140 tokens/s.

**The speed bar (at least llama.cpp's decode) is not met for decode** and is close but not met for prefill (the final gate below has later numbers).

**A turn past the reserved context** (34,367 tokens with `vram.textContextTokens=32768`) is accepted and prefilled in full (time to first token 4.2 s) with no log line saying so; the turn at 32,366 tokens reused 29,078.

**With conversation reuse on, turn 1 of a long prompt at temperature 0 gave a different reply from reuse off** (the prompt is prefilled in two passes around the saved state, `Qwen4SsmModel.ForwardLastLogits`); under the exact knobs the two replies are identical, so the difference is float order. The follow-up turns agreed.

See the kernel comparisons above for accuracy. **Host memory:** the host RAM held after an unload grew over reloads (main at `95d937830`, SwarmUI load, unload and reload, 12 GiB of VRAM ballast on each card and 55 GiB of host RAM ballast, about 64 GiB left available): resident anonymous memory 4.1, 8.8, 12.5 and 15.6 GiB after the first four unloads (4,313,848, 9,245,256, 13,063,604 and 16,387,800 KiB), and the sixth load was refused (41.1 GB free, about 42.2 GB needed). #1799 fixes it (merged, squash `d05a6b2a3`, 2026-12-15): its own measurement on an A40 in a 50 GB container, resident set at the start and after 1, 2 and 3 unload and reload cycles, was 490, 843, 911 and 990 MB under offload (472, 858, 926, 941 MB with every expert resident; 484, 845, 936 MB with a per-request free), every reload accepted; the offload arm still grows about 70 MB a cycle that is not attributed, and a 10-cycle run is planned in that PR's final gate.

The final gate below re-measured the reload loop after the fix (10 cycles). This run came close to, but did not use, a 62 GB host limit.

**Final gate on main `92e019cfe` (2 x RTX 4090 pod, a later run than the series-head gate above).** **Tests:** LLM.Tests `Category=GpuIntegration` 460 passed, 0 failed; Core.Tests 115 passed, 0 failed; Engine.Tests Qwen4 12 passed.

**SwarmUI-LLMAssistant end to end:** 10 of 10 steps; turn 2 of the long chat took 0.14 s, with 23,407 of 23,437 tokens reused. **Unload and reload:** 10 cycles, resident set 1.49 to 1.74 GB against 0.97 GB at the start, every reload accepted. **Decode** through the extension: 97 to 120 tokens/s.

**3-hour agentic soak** (`tools/qwen4-soak`, engine alpha.482, 1,545 requests, 53 compactions): task quality late in the session 3.25 of 4 against 4 of 4 for the control arm; decode rate in the last quarter against the first 0.997; cache reuse 1,487 of 1,487; time to first token p95 730 ms; 0 of 1,922 tool calls malformed; VRAM flat (+2.27 % and +0.15 %).

**Speed against llama.cpp on the same GGUF (this pod):** default prefill is slower, 386 / 1,107 / 3,368 ms at 2k / 8k / 32k tokens against 281 / 903 / 3,102; the opt-in `numerics.qwen4SplitPasses` and `numerics.qwen4DensePaged` reach llama.cpp's rate at a small accuracy cost (the second failed its accuracy gate; both are off by default).

Decode after #1821 is 1 to 11 % behind on means and 0.6 to 2.4 % on medians, so the speed bar is still not met for either.

**Open from this gate:** host resident-set growth between the soak's thirds (+206 MiB) is glibc keeping freed memory in per-thread arenas, not a leak: the managed heap stayed flat, and a 3-hour soak with `MALLOC_ARENA_MAX=2` and `MALLOC_TRIM_THRESHOLD_=131072` stayed flat (+25 MiB/h) against +97 MiB/h with the defaults (run the server with it: the pod runbook, section 4; the engine calling a trim when a conversation is replaced is a TODO in `Qwen4SsmModel.ReusePrefix`); a tool call cut by `max_tokens` was dropped in the soak (fixed by #1863, merged afterwards and not re-run on real weights: the chat protocol row); recall misses in the soak, attributed to the compaction summary naming the previous codename (the engine's conversation reuse isolation is covered by the tests in the open PR #1866, which is not merged); the first step-graph capture of a cold model logs a benign `CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED` (the step runs eagerly, the next captures; a TODO in `Qwen4Model.StepGraph.cs`); `Qwen4UnloadMemoryBenchmark` fails instead of skipping when the GPU lacks free memory (a TODO in the test); the prefill and decode gaps above (TODOs in `Qwen4Model.cs`, `Qwen4Model.StepGraph.cs` and the knob).

**Not run:** the live SwarmUI check on the owner's own box (pending); a re-run of the soak on a build with #1863; the 4090 + 3060 pairing and a real 62 GB host. **Not covered by the series-head gate:** the 4090 + 3060 pairing, and a real 62 GB host.

Raw files: `.claude/run-outputs/lane-f/` (`progress.txt`, `g2_resident/report_full.md`).

### Vision input, GGUF mmproj through the text service (2026-12-10)

`qwen4exp` + its Qwen3-VL mmproj (`mmproj-*.gguf` beside the model, the catalog layout) is wired for image requests on the CPU and CUDA routes (single device, expert offload, layer split): the sidecar loads through `LoadVisionInto`, `Qwen4VlGenerator` renders the conversation with `Qwen4ConversationEncoder` (one image, placeholders kept in the PLE ids), prefills with M-RoPE positions in passes of at most 2,048 rows, as text does (an image may straddle a pass), and decodes on the carried state (`Qwen4DecodeState.PositionDelta`).

The GGUF reader now takes `rope.dimension_sections`; the shared `Qwen3VlEncoder` now reads its 48x48 position grid from the row count (it read 34 on this tower and the other 1152-wide catalog towers, 28 on the 768-wide Qwen3.5-0.8B one).

The tower loads on the first image, not with the model (`Qwen4ImageTower`): a load with the sidecar plans, places and sizes its expert caches exactly as without it (`Qwen4TextPathTests.Placement_WithTheSidecar_IsByteIdenticalToWithout`).

Each image encodes on the stage-0 card when its free memory holds the tower's estimate (2,533 MB for the Q8_0 mmproj at the 768x768 budget: 1,703 MB of F32 weights plus 830 MB for one image's activations), else on the device with the most free memory; with no room anywhere, a CUDA tower reserves its room from an expert cache (below); any other backend evicts the shortfall for one encode and refills within its unchanged budget after the tower is freed; or the image is refused naming the MB needed and free.

On a backend with a streaming cache (CUDA), the tower uploads through it, so its 440 tensors (1,690 MB) come from the stream-ordered pool.

A tower that lacks room reserves it once: the expert cache's budget comes down to where its trim leaves the cache, by at least the tower's estimate (2,520 MB as logged, weights and activations); the trim gives back at least the device's shortfall, and the budget and the residency end at the same place, so refills cannot take the tower's room back.

The tower then stays resident, and later images need neither an upload nor a trim. **Cost:** the expert cache holds at least 2,520 MB less while the reservation holds (more when it held less than its budget).

The reservation is given back after 60 s with no image, at the next text-only request, and the next image reserves again; the miss host-copy cap follows the budget both ways.

An upload that still runs out of memory is released, the budget comes down once more by the driver's shortfall, and the upload runs once; a second failure refuses the image by name. Measured on an A40 (2026-12-13).

Round 12 (head 6ad4ca57f) held 20 GiB free: the first image reserved 2,519 MB (the budget went from 14,080 to 11,559 MB), and 19 more images stayed resident with no trim, upload or OOM; image decode median 19.6 tok/s over short answers (3 to 33 tokens).

Round 13 (fabef2dbe, tests to 2c0ffdeb) adds the cap recompute and the idle release. With the reservation held, 20 images decoded at a median 40.57 tok/s over 160-token answers, against 42.46 tok/s for text with no image; text after a release ran at 43.48 tok/s; 10 image, idle release and image cycles had 11 reserves and 11 releases with no OOM.

Without the 20 GiB hold, text ran at about 72 tok/s. On an A40 held to 20 GiB free (2026-12-13, commit 3a7593a), each of two and three images in one process cost one expert trim of 621 to 627 MB, and each image answered correctly (a red circle and a blue square, a green triangle, the circle again); cuBLASLt fell back to zero-workspace plans, as on main.

On main, the second image's upload fails at tensor 422 of 440 with 2 MB free, and the next text turn still answers (15 tok/s); the driver reads the same before and after that failed image. The driver's held memory rose 132 MB after the first image of a process and 2 to 32 MB after each later one.

Not done: the tower's tensors are not excluded from auto-promotion (that flag is internal to the CUDA streaming cache). The tower stays on the device only while the planner's 1,536 MB reserve stays free beside it and the cache's remaining growth, unless it reserved its room from the cache (CUDA, above).

A missing tower refuses the image by name, and so does a Qwen4 safetensors directory (host reference, text only); video stays refused.

**Ran:** tiny CPU tests (cached step equals full recompute within 1e-4, `Qwen4VisionParityTests` 4-token greedy equals transformers, synthetic mmproj end to end through `TextService`); the real 614 MB Q8_0 mmproj against the released safetensors tower on one 256x256 image, CPU: every row's cosine similarity at least 0.99928 (mean 0.99984; with the old 34-wide grid, min 0.149, mean 0.753) (`Qwen4MmprojRealFileTests`, `QWEN4_MMPROJ_PATH` + `QWEN4_HF_DIR`).

**Ran on GPU (2026-12-10):** the real 38.5 GB Q4_K_M GGUF with its Q8_0 mmproj (RTX 4090 + RTX 3060 box): three images described correctly through the CLI on both cards and on the 4090 alone; API image requests non-streamed, streamed and as a follow-up turn; the API refusals (two images 501, image with tools 501, a bad image 400); text-only logits byte-identical with the sidecar present; `Qwen4RealWeightsGpuTests.ImageChat_ThroughTextService_AnswersAboutTheImage` with `QWEN4_IMAGE`.

On one RTX 3060: `Qwen4VisionCudaTests` (one card, expert offload behind a quarter-size device cache, the step graph on with an image) and `Qwen4TextPathTests.Cuda_GgufTowerAndImagePrefill_MatchTheCpu_AndRunThroughTextService`, all within 1e-3.

The tiny tower keeps its BF16 weights, so on the default CUDA route its GEMMs round the activations to BF16 (rows 5.6e-4 from the CPU) and the trunk carries that to 1.7e-3 in the logits; the tests hold each stage on the CPU's input there (logits from the CPU's rows 2.0e-4) and the whole chain under `HighPrecisionGemm` (3.3e-7).

On A40s (2026-12-12): the Engine Qwen4 GPU lane on two cards, `Cuda_TwoDevices_ImagePrompt_MatchesTheCpuPath` included; with real weights, a 12,627-token conversation with a 768x768 image after its first turn answered with the image's colour and the first turn's code word, peaking at 28,191 MiB (33,027 MiB on main, where the image call ran as one pass); the 256x256 shapes image through `TextService`, with and without a 20 GiB-free hold that made the expert cache trim.

**Not run:** first-image latency and VRAM before and after the lazy tower on real cards.
