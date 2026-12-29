# Engine checks and Duo product runs

[Parity index and scope](../PARITY_VERIFICATION.md) · [Duo upstream comparisons](Duo.md)

## CPU checks

- **JiT-World camera history, 2026-12-26.** All 1,028 ordered selections matched the [upstream selector](https://github.com/TencentARC/JiT-World/blob/5a357f2c10e3e13129458100b9a685539abf7608/renderer/source/camera_history.py) on .NET 8 and 10. Seven blocks from the 119-frame park recording, three variants (return, reverse view, repeated poses) and 1,000 seed-42 targets including partial blocks. Last park block `[3, 4]`, revisit `[0, 1]`. Renderer and adapter untested.
- **Wan 2.1 VAE, 2026-12-26.** `Wan21VaeStreamTests`, F32, `HARTSY_WAN21_VAE=wan_2.1_vae.safetensors` (SHA-256 prefix `2fc39d31`). Incremental encode/decode matched the clip API within 1e-5 at 16×24 (three latents, 1/4/4 RGB groups, restart). A 48×32 moving square matched `f7fbfd86e` bitwise across 1,152 latent and 41,472 RGB values. GPU and upstream untested.
- **Symbolic links, #1646.** Real Linux links on `e7b273b14` passed Core 7/7, ModelAssets 2/2, LLM and Engine 1/1 each. Report dated 2026-12-05 omitted run date and test names.

## GPU integration

**KV join, JOB V.** `KvSegmentStoreGpuTests` passed 3/3 (RTX 3060, `d69d8717a`, 2026-11-26). CUDA matched CPU on head-major four-segment and leading-axis joins. The former averaged 0.363 ms over 20 runs. Peak 445 MiB.

**#1611 sweep.** `Category=GpuIntegration`, one process per class, `ExactGemmScope` counted per backend, Linux RTX 4090 24 GB, `cd1651d31`, 2026-12-04. **159 passed, 1 failed, 16 skipped** of 176. Core `SdpaTileFromDeviceGpuTests.KnobOff_TheFreeReadingCanMoveThePath_ByRoundingOnly` failed at relative L2 1.017e-4, also seen December 2. Unresolved.

Same-host follow-ups with inputs enabled:

- `VoiceIsolatorGoldenParityTests` 12/12 including Vulkan, weights `inworld/voice-isolator@9b0285b3`, fixtures `inworld-ai/voice-isolator@c73b3fab`. The earlier 1e-4 tolerance and errors were not recorded for this run.
- `GpuRunKnobsTests` 4/4 each in Core and Audio with `HARTSY_GPU_TEST_KNOBS=numerics.tileFromDevice=true`. `WhisperDuoUserSpeechRealWeightsTests` 2/2 (Whisper-base CPU and CUDA).
- Two NCCL tests need 2 or 8 GPUs. Duo L3 lacked oracle files on this host. See [3060 evidence](Duo.md#l3-reference-image-encode).

## Duo speech and Intent on released weights

No upstream comparison. Assets from `Duo-1.0-causal-base@345945e9`, 2026-12-04.

- **[A1 speech](../../Research/DUO_V1_WEIGHTS.md#speech).** Qwen3-ASR-1.7B + ForcedAligner-0.6B, `speech/` hashes checked against HF LFS. `Qwen3AsrDuoUserSpeechRealWeightsTests` 2/2, Linux RTX 3060 CUDA, `81d9f2010` (#1627). Exact 4.31 s transcript “Hello there. Please turn the lights on in the kitchen.” (English, 15 tokens). Word times −0.08 to +0.18 s versus Whisper-base, a proxy. `lm_head` matched `embed_tokens` bytewise. Other clips, Japanese/Korean alignment and long speech untested.
- **[I1 Intent](../../Research/DUO_V1_WEIGHTS.md#intent).** Tiny packed CUDA + LoRA, 4090, #1618 (SHA absent), relRMS 7.497e-3 versus CPU (limit 1e-2), two-stage versus one-stage 0 (limit 1e-5). Released Qwen3-VL-32B + adapter, `6c1177888`, 4090 + 3060, synthetic chat. Q4_K matched Q6_K on 10 speak/wait decisions and chunks 0–7 text. Largest first-margin delta 0.73. BF16 (66.7 GB) untested.

## Duo Realization quantization

[JOB Q records](../../Research/DUO_V1_WEIGHTS.md#runtime-traps), 2026-12-04, Linux RTX 4090 (+3060 for Q7 onward). `DuoRepack quantize` #1626, `0c0e1bb21`. Q6 CUDA revisions unrecorded. Compare random inputs to the engine's BF16 merge-at-load, 1.2 causal, 320×384, 2 steps. Q7–Q10 use seed 1, 17 frames/block.

**The unquantized Q10 control also failed the drift rule.** Keep the original outcomes, but the ratio cannot qualify a quantizer. INT8 remains opt-in. No conditioned quality, upstream or multi-seed evidence.

### Q6–Q9 drift

Pixel means (max), levels 0–255. Initial rule fixed before runs required block 0 ≤8 and last block ≤2× block 0.

| Run | Storage and outcome | Block means (max) | Audio mean absolute error |
|---|---|---|---|
| Q6 | Four ConvRot linears, **fail** 2.35× | b0 2.938, b5 6.897 | 2.143e-6 |
| Q7 | fc2 unrotated per-row INT8, device dequantization + dense GEMM. Pass 1.93×, limit 6.45, margin 0.22 | 3.223 (88), 4.419 (74), 4.986 (74), 5.702 (91), 5.715 (83), 6.224 (98) | 2.063e-6 |
| Q8 | Q7 at 12 blocks, **fail** 2.62×, limit 6.446 | b0 3.223 (88), b5 6.249 (104), b11 8.458 (119) | 1.724e-6 |
| Q9 | All four unrotated, weight-only per-row INT8. **Fail** separate b5 gate ≤5.95. Stopped before 204 frames | 3.365 (73), 5.144 (65), 5.175 (72), 5.905 (69), 7.308 (90), 8.177 (98) | — |

- `DuoInt8GpuTests` 2/2, tiny packed error 6.100e-3 versus BF16, INT8 GEMM executed. Distilled Q6 (4 steps, 17 frames) mean 21.34 levels, max 237, no preset bound.
- Q7b repeated Q7 bytewise. Q8 b5 discrepancy unexplained. Q8 bound recorded at 19:33:59 in `duo-quant/q8-bound.txt`. INT8 versus BF16 over 204 frames took 5:52 vs 8:09, max RSS 3.8 vs 56.6 GB, GPU peak 16,865 vs 15,914 MiB.
- Eleven-step means in ms (page-cache dependent) were BF16 7,476, Q6 9,803, Q7 9,585 and Q9 9,928.

### Q10 BF16 control

`--set numerics.noTf32=true --set numerics.sdpaNoTf32=true` disabled both TF32 paths. All 204 frames and audio differed from default BF16. Audio mean 1.389e-6. Block 11 reached 5.30× block 0.

Block means (max) were 0.737 (30), 1.744 (39), 2.345 (48), 2.473 (46), 2.603 (59), 2.772 (69), 2.912 (73), 3.052 (72), 3.096 (80), 3.233 (76), 3.807 (139), 3.906 (100). Exploratory Q8/control ratios were 4.37 initially, then 2.0–2.5 without upward trend. Set new criteria before fresh runs.

### Q8_0 CPU proxy

H3 image DiT linears, blocks 0, 16, 33, 49. File and SHA unknown. Relative L2 ranges were ConvRot INT8 9.40e-3–1.24e-2, unrotated per-row INT8 1.02e-2–2.68e-2, Q8_0 5.35e-3–6.88e-3, Q6_K 2.22e-2–2.65e-2. Q5_K trailed ConvRot. Q8_0 improved 1.5–2.3× against a 3× gate. No build, Duo weights or activations tested. `DuoAssets.ReadMerged` accepted `int8_tensorwise` only.

## Duo conversations

[Linux box report](../../Research/DUO_V1_WEIGHTS.md#runtime-traps), 2026-12-05. RTX 4090 24 GB + 3060 12 GB, 62 GiB RAM, i7-6900K, RAID0 HDD pair (~290 MB/s). Revisions `1f6324d23` / `47edc3dfc`, mapping and dates unknown. J2, S1 and J3 causal release unspecified. Synthetic 101×113 rainbow portrait, scripted chat and 2 denoise steps versus release 50. Runs were disk-bound and far below real time. No quality, upstream or in-conversation Qwen3-ASR check.

| Job | Setup | Outcome |
|---|---|---|
| J2 | Typed at 0/9/15 s, 320×384, window 51, Q4_K split 40,24, BF16 merge at load | Exit 0, 1 h 51 min for 30 chunks (510 frames, 21.25 s). ~215 s per 0.708 s, real-time factor 304 mean, 345 worst. Interrupted at chunks 12/21, ended at 25/26. Picture degraded by 20 s, cause unknown. |
| S1 | Whisper-base, 0.31 GB | 10 words over 7 chunks. Budget 2 h 15 min exhausted at 17 chunks, 416–473 s each. |
| J3 | 320×384, WAV + typed, Whisper | 9,900 s budget exhausted at 20/30 chunks. Denoise 428–537 s, `md0` read 2,420,080 MiB. |
| J6 | Q7 causal INT8 | Exit 0 after 3,264 s, 12 chunks. Denoise 238.2–238.9 s, mean total 260.6 s/chunk, factor 368. 10 words over 7 chunks. |

### Admission and speech memory

All three plans refused at open with exit 1 on the same box.

- S2 before #1645 placed Qwen3-ASR at 9.33 GB (estimate 6.8), leaving 1.79 GB for Intent. Exit after 141 s.
- Q6_K split 45,19 placed 19.75 GB of Intent on the 4090. Realization needed 6.47 GB with 3.69 available. Intent opened at 115.3 s, exit at 130 s before prefix forward (#1640).
- J3 at 448×640 required 11.99 GB (9.26 history), 10.46 available. Exit at 116 s.

**S1b after #1645** (4090, SHA and clip unspecified). Same words and times (0 ms maximum delta) with F32 and BF16 towers. Reported pairs unlabeled.

| Towers | Placement | Times (ms) |
|---|---|---|
| F32 | 6.868 GB | 1,966 / 205 |
| BF16 | 5.618 GB (computed 5.62) | 301 / 132 |
| BF16 + CPU aligner | 4.085 GB | 3,262 / 3,011 |

### L1 live route

`GET /v1/native/duo/ws`, distilled INT8, 4 steps. Report lists a three-chunk cap but four delivered, 10 s audio. Exit 0 after 32:29, max RSS 37.6 GB. **Real-time flag false**, 0.002 vs required 1.412 chunks/s.

- Intent opened in 18.7 s. Planned peaks 6.47 GB denoise, 15.03 GB decode. Heard 10 words in 6 chunks.
- Mean denoise 385.2 s, decode 15.0 s, Intent 769 ms, recognition 99 ms. First chunk 391.7 s after microphone start, mean interval 406 s vs 708 ms. Factor 566.4, 4 late, 4 rebases, 0 A/V clock issues.

### J6 page cache

At `memory.max` 56 GiB, no cgroup pressure or direct reclaim (`pgsteal_kswapd` 118M, `pgsteal_direct` 0). Host `MemFree` 0.4 GiB, `Cached` 40.8 GB. Only 40–42% of the 20.0 GiB INT8 DiT was resident versus all 16.7 GB of Intent GGUF. `md0` reads 220–270 MB/s tracked 56,000–66,000 refaulted pages/s.

#1647 merged 2026-12-07. OFF at `a9138b786` had more host memory free, denoise 243.4/240.9/334.7/118.1 s, exit 0 in 32:57. G1w34 (December 9) measured 11:36 on versus 18:42 off at window 34 only. Neither isolates the 40G/54G cap in B1c.
