# Local CUDA checks

Windows, RTX 3060 12 GiB, driver 610.88, i7-9700K, 48 GiB physical RAM. Runs used existing local files only. The reference was `639a1ceb6`. GPU executions were serial, with other processes active on the host. Cold means a fresh CLI process. The OS file cache was left intact.

The target was identical greedy tokens and identical seeded output pixels. Each process ran one request. The run order was reference 1, worktree 1, reference 2, worktree 2, then a later worktree build (3) including additional activation and warm-cache checks. Later changes to system commit accounting are outside these generation timings.

- Text used Qwen3.5-0.8B-Q4_K_M GGUF, CUDA, 17 prompt tokens, 12 generated tokens, greedy decoding, thinking off, seed 42. A separate request-aware forecast returned 8,192 context tokens, 3.14 GiB VRAM including 1.50 GiB reserve, 2.69 GiB host conversion peak.
- SD 1.5 used a red cube prompt, 256 by 256, two steps, seed 42. Bernini-R 1.3B used a moving red cube prompt, five frames, otherwise the same settings. FFmpeg was absent so the comparison used each saved PNG. Catalog previews at 512 by 512 are separate from the actual generation sizes.
- The first reference ran before process sampling. Later runs sampled the Windows peak working set and peak pagefile usage counters, cumulative read bytes and system-wide free VRAM via nvidia-smi, with 100 ms between polls. Polling includes command overhead. VRAM is the largest observed drop since launch and can include unrelated GPU changes. Read counters include process I/O and do not capture all file-backed faults.

All memory and read columns are GiB. The last column gives time to first token in ms and decode tokens/s for text, or the CLI's last denoising progress timing in ms for image and video.

| Arm | Work | Wall s | Free RAM | Free GPU | Peak working set | Peak commit | GPU delta | Reads | Timing |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Main 1 | Text | — | — | — | — | — | — | — | 491 / 58.2 |
| Main 1 | Image | — | — | — | — | — | — | — | 1359 |
| Main 1 | Video | — | — | — | — | — | — | — | 274 |
| Branch 1 | Text | 37.49 | 13.72 | 9.66 | 2.78 | 5.01 | 2.81 | 0.05 | 1266 / 28.2 |
| Branch 1 | Image | 367.95 | 13.28 | 9.67 | 1.84 | 3.80 | 1.84 | 3.48 | 1851 |
| Branch 1 | Video | 185.74 | 16.61 | 9.90 | 9.73 | 11.98 | 4.11 | 7.01 | 459 |
| Main 2 | Text | 32.51 | 19.87 | 10.19 | 2.80 | 5.01 | 2.82 | 0.05 | 745 / 56.8 |
| Main 2 | Image | 83.39 | 20.02 | 10.19 | 1.83 | 3.80 | 1.83 | 3.48 | 1835 |
| Main 2 | Video | 137.10 | 21.07 | 10.43 | 9.74 | 11.99 | 4.27 | 7.01 | 258 |
| Branch 2 | Text | 30.14 | 19.72 | 10.55 | 2.78 | 5.01 | 2.82 | 0.05 | 786 / 70.1 |
| Branch 2 | Image | 135.42 | 20.78 | 10.55 | 1.82 | 3.79 | 2.08 | 3.48 | 575 |
| Branch 2 | Video | 111.79 | 21.95 | 10.56 | 9.74 | 11.98 | 4.51 | 7.01 | 678 |
| Branch 3 | Text | 8.42 | 18.01 | 10.42 | 2.78 | 5.01 | 2.82 | 0.05 | 863 / 67.9 |
| Branch 3 | Image | 59.44 | 17.22 | 10.42 | 1.83 | 3.80 | 2.07 | 3.48 | 634 |
| Branch 3 | Video | 121.17 | 17.88 | 10.41 | 9.74 | 11.92 | 4.07 | 7.01 | 298 |

The Qwen forecast exceeded the sampled VRAM delta by about 0.32 GiB. The working set exceeded the predicted incremental host peak by about 0.09 GiB. Process working set includes mapped pages, runtime and driver overhead. It is not a measurement of the model's private allocations. The higher process commit peak prompted a separate Windows graphics commit check. The precise source of the working-set difference is unresolved. There was significant wall-time variance, especially for image generation. These runs do not establish a speed improvement or unchanged throughput.

A forced CUDA run with a 1 GiB VRAM budget and CPU fallback disabled was refused before loading. The same cap on Auto selected CPU, warned about the fallback and gave the same greedy reply at 2.0 tokens/s with 1,823 ms to first token. The CPU forecast required 5.03 GiB host RAM and refused a 1 GiB RAM cap. Vulkan returned a forecast only. This request involved no expert cache.

## Follow-up CPU vision check

After adding image-aware preview, the CLI ran the local Qwen3.5-0.8B-Q4_K_M file and its 154-tensor F16 projector on CPU with the 256 by 256 shapes fixture. Both preview and generation used thinking off and three new tokens. The forecast was 5,437,425,920 host bytes at 8,192 context and 82 prompt tokens. Generation logged exactly 82 prompt tokens and three output tokens. Time to first token was 6,979 ms and decode throughput was 1.3 tokens/s during concurrent builds. This checks sizing and dispatch. It does not establish visual answer quality.

## Output comparison

Every 0.8B text-only run in the table returned the same 12-token completion. The SD 1.5 PNG SHA-256 began `2b09cce17c9305d0`. In order, the five video PNG digests began `a3dc7b44ae9d482f`, `585618312ed5e6c9`, `93050c86980f0a16`, `3e00f7cd10fba7b7` and `3b424be2c399a763`. The comparison used full SHA-256 digests.

## Follow-up CUDA checks

The same 0.8B Qwen vision case on CUDA consumed 82 input tokens and generated three, matching the CPU prefix. Another test was active, so this checks token accounting only.

Granite 3.0 1B A400M Instruct Q4_K_M ran with 13 prompt tokens and eight greedy completion tokens at seed 42. All five requests used tiled SDPA, tile size 256 and H3 chunk rows 1000000. Each row represents a new process. Shared host activity varied.

| Build and placement | First token ms | Decode tokens/s | GPU cache rows | CPU rows |
|---|---:|---:|---:|---:|
| Main resident | 364 | 15.8 | n/a | n/a |
| Branch resident | 211 | 57.8 | n/a | n/a |
| Main offload | 346 | 16.5 | 4,032 | 0 |
| Branch offload | 361 | 16.5 | 4,032 | 0 |
| Branch offload, 512 MiB GPU and 128 MiB RAM cache limits | 630 | 12.1 | 2,871 | 1,161 |

Both builds returned the same tokens within each placement. The resident reply differed from the offload reply in both builds. The capped run matched uncapped offload, admitted 14 experts during execution and ended with 563 experts cached. The GPU served 71.2% of rows. There were zero streamed rows, so sustained SSD miss behavior remains open.

Nanbeige 4.3 3B Q4_K_M and Q8_0 each processed 36 input tokens and eight generated tokens. Neither produced visible answer text in that budget. First token times were 467 and 49,309 ms respectively. These measurements preceded the Windows physical-memory change and do not isolate the cause of the long Q8_0 prefill.

On December 28 a separate guarded Q4_K_M attempt on the 3060 requested 128 tokens with thinking disabled. The CLI reported an unknown CUDA forecast. The campaign stopped the worker after 28.106 s at its 6,656 MiB process limit. Sampled private memory reached 7,056,240,640 bytes and peak working set reached 6,428,139,520 bytes. This produced no completion. The stop was a harness limit, with 6,854,520,832 bytes of system RAM still available. Keep the [earlier CPU result](ARCHITECTURES.md#prior-executions-outside-the-candidate-list) separate.

During a separate Qwen3.5 4B Q8_0 test the CUDA allocation budget reported 10.99 GiB. The 8.80 GiB forecast admitted the model and the prefill recheck refused it with 1.44 GiB left for a 2.05 GiB requirement. On this shared host the new optional NVML reading reported 4,088 MiB, compared with 4,181 MiB from nvidia-smi after the probe exited. Subsequent forced CUDA preview refused before loading with 3.81 GiB available. In another snapshot Auto reported both deficits for 17 input tokens, eight output tokens and context 8,192. It needed 8.80 GiB on the GPU with 2.59 GiB available or 26.20 GiB RAM with 23.80 GiB available for expanded CPU execution.

## Two-card reference on Linux

The GPU agent ran unmodified alpha.539 assemblies for `639a1ceb6` on its own host. The existing Llama 3.2 1B Instruct Q8_0 GGUF had SHA-256 `432f310a77f4650a88d0fd59ecdd7cebed8d684bafea53cbff0473542964f0c3`. With greedy sampling, seed 42 and a 12-token cap, the single-device and explicit 2 to 1 runs both returned the same seven-token reply. The agent confirmed both CUDA contexts in the split.

| Baseline | 4090 layers | 3060 layers | Peak 4090 MiB | Peak 3060 MiB | Wall s |
|---|---:|---:|---:|---:|---:|
| Single | 16 | 0 | 5,598 | 214 | 3.801 |
| Forced split | 11 | 5 | 2,682 | 975 | 3.544 |

These are agent-reported device peaks including resident processes. The initial baseline ran before the revised branch was available.

## Draft PR checks

On Linux the GPU agent built `d85c1eb83` from source for .NET 10 Release. Preview and execution agreed on mode, device order, layer boundaries and budgets for all five generations. Greedy output at seed 42 and a 12-token limit matched within each model. Llama used the 1B Q8_0 file above. The agent also ran Granite MoE. The measurements are MiB in 4090 and 3060 order. Forecasts include 1,536 MiB of reserve per card. Observations are per-process allocations after generation including CUDA pools. They do not capture the upload peak.

| Model and route | Layers | Planned MiB | Observed MiB | Process s |
|---|---:|---:|---:|---:|
| Llama single | 16 / 0 | 5,130 / 0 | 4,374 / 0 | 3.994 |
| Llama 2 to 1 | 11 / 5 | 3,830 / 3,630 | 2,466 / 1,334 | 4.751 |
| Llama Auto | 16 / 0 | 5,130 / 0 | 4,374 / 0 | 4.444 |
| Granite single | 24 / 0 | 3,019 / 0 | 1,466 / 0 | 3.548 |
| Granite 2 to 1 | 16 / 8 | 2,571 / 2,243 | 1,062 / 506 | 4.412 |

A forbidden device raised a configuration error. With a 1 MiB VRAM limit both forecast and generation refused. Neither case loaded weights. The agent confirmed unload and lease release. These runs precede the fixed KV and retry review changes.

On the follow-up build `981af4998`, three cold and warm Llama requests produced identical greedy responses. The warm run retained one model slot with zero prefix tokens reused. These measurements show weight reuse only.

On Windows the local review build ran Qwen3.5 4B Q8_0 on Auto after the earlier low-memory refusal. The 8.80 GiB plan saw 10.71 GiB available on CUDA. The same 17-token request completed with eight output tokens, 653 ms to first token and 30.8 decode tokens per second. The CUDA backend reported 3,471 MiB free before cleanup and 11,157 MiB free afterwards. These are snapshots on a shared machine.

## Projection cache investigation

On Linux at `1abe44c4` the released `.547` kernels matched 257 PTX and 215 SPIR-V files. Two cold and warm comparisons on an RTX 4090 and RTX 3060 retained identical output hashes within each model between the single GPU and 2 to 1 split. The actual Llama and Granite cuts matched their forecasts at 11 / 5 and 16 / 8. The isolated 4090 Qwen vision row and logit errors were 0.0001096 and 0.0002221. MovieRoll passed on that GPU with zero readbacks and a maximum error of 0.002482 against a threshold of 0.0025. This result applies to the tested 4090.

The request-sized Llama 3.2 1B Q8_0 forecast at this revision underestimated GPU use. All quantities below are MiB. The process initially held zero, then 440 after preview, 4,374 after the first generation, 478 after unloading and 458 after disposal. Generation allocated 3,934 above the preview baseline against the 3,697.45 forecast including a 1,536 reserve. This exceeded even the reserved amount by 236.55. A post-call snapshot is a lower bound on the peak.

The backend reported 1,898.41 fixed weights plus 1,856 cached conversions. Pool usage of 1,856.03 overlaps those conversions. Adding the two counts would double charge them. The projection profile in `c5c4d189a` predicts 16 × 116 MiB for the Llama trunk plus 501 MiB for the possible tied head. Packed single-row execution can skip that final conversion. The profile conservatively includes it because the cached model can serve later requests.

### Measured CUDA conversion choices

The Linux GPU agent ran `c5c4d189a` in .NET 10 Release with driver 595.112.07, a 4090 at ordinal 0, a 3060 at ordinal 1, and CUDA package 2.0.0-alpha.547. It verified all 257 PTX and 215 SPIR-V files before and after testing. These were existing checkpoints. Hashes below are SHA-256 prefixes. Text digests matched for cold and warm calls and across the corresponding placement variants.

| GGUF | File | Text | Prompt / completion tokens |
|---|---|---|---:|
| Llama 3.2 1B Instruct Q8_0 | `432f310a77f4650a` | `a1b7eb2ee7a6aded` | 40 / 7 |
| Granite 3.0 1B A400M Instruct Q4_K_M | `074f09e13484e54e` | `cebf035d86b664db` | 13 / 9 |
| Qwen3.5 0.8B Q4_K_M | `bd258782e35f7f45` | `80a7a131de6b9a5f` | 17 / 12 |

All arms used an 8,192-token plan, greedy sampling, seed 42 and a limit of 12 completion tokens. Each pair gives cold / warm values. Memory units are MiB. Deltas use free-memory readings taken after preview, then after the cold call and after the warm call. Sampled whole-card peaks include other processes and the CUDA baseline. The per-stage forecast is an allocation budget. The GPU reserve includes workspace and headroom. A large gap on Granite reflects capacity for expert conversions that this short prompt never visited. The warm runs reused weights with zero reused prefix tokens.

| Placement | GPU | Forecast | Cast capacity | Measured delta | Whole-card peak |
|---|---|---:|---:|---:|---:|
| Llama single and Auto | 4090 | 6054.45 / 2045.69 | 2357 | 3934 / 0 | 5890 |
| Llama split, 11 layers | 4090 | 3673.08 / 1544.17 | 1276 | 2026 / 0 | 3982 |
| Llama split, 5 layers | 3060 | 3278.40 / 2044.55 | 1081 | 1339 / 0 | 1553 |
| Granite single | 4090 | 7579.13 / 6241.68 | 4848.01 | 1026 / 0 | 2982 |
| Granite split, 16 layers | 4090 | 5451.62 / 4636.27 | 3168 | 622 / 0 | 2578 |
| Granite split, 8 layers | 3060 | 3635.42 / 3177.87 | 1680.01 | 511 / 0 | 725 |
| Llama single and Auto, 3840 limit | 4090 | 3697.45 / 1544.69 | 0 | 2142 / 0 | 4098 |
| Qwen3.5 single | 4090 | 4650.31 / 2022.53 | 1434.12 | 2760 / 18 | 4716 |

The Llama runs with a 3,840 MiB limit selected on-demand conversion and the backend held zero cast bytes. Roomy runs held 1,856 MiB. The explicit cache request at the same limit refused before loading with a 6,054.45 MiB requirement. The split boundaries matched execution. First-token times below exclude loading. Process wall times include both calls, planning and cleanup. Sample sizes are too small to estimate a speedup. Host RSS, disk reads and expert hits were not sampled for these runs.

| Placement | First token ms | Decode tokens/s | Process seconds |
|---|---:|---:|---:|
| Llama single | 217 / 12 | 126.3 / 116.4 | 6.048 |
| Llama split | 237 / 11 | 111.6 / 120.7 | 6.554 |
| Granite single | 279 / 14 | 73.2 / 76.0 | 5.259 |
| Granite split | 330 / 18 | 70.6 / 89.6 | 5.852 |
| Llama Auto | 227 / 10 | 131.3 / 133.4 | 6.015 |
| Llama capped single | 207 / 11 | 120.4 / 119.6 | 5.927 |
| Llama capped Auto | 243 / 10 | 118.4 / 136.0 | 5.649 |
| Qwen3.5 single | 301 / 35 | 145.7 / 359.3 | 6.027 |

The 3060 MovieRoll retest returned zero readbacks and maximum error 0.002360, below the unchanged 0.0025 threshold. The earlier failure remains in the historical results. The cause of the difference across those runs was not isolated.

## Reusing a capped slot and running Granite experts

On `1032b151e` with the same .547 kernels and devices, five processes completed 11 generations. The first Llama call on the 4090 retained 1,856 MiB of converted projections. Both later calls used a 5,450 MiB cap. Preview projected another 1,544.69 MiB for each call without changing the live cache setting. The first capped generation disabled further growth. The backend kept the same model, slot and 1,856 MiB of converted projections. Changes in GPU memory were +3,934, +64 and 0 MiB over the three calls.

Granite used 40 prompt tokens. The offloaded route limited the expert device cache to 512 MiB and expert copies in RAM to 64 MiB. The cache held 511.90 MiB on the GPU and no copies on the host at sampling time. Cumulative hits rose from 782 to 1,575. The first call used 5,713 resident rows, 2,235 streamed and 116 computed on CPU. Both calls together processed 11,543 resident rows, 4,353 streamed and 232 on CPU. The OS reported zero physical read bytes and major faults. Storage was permitted and the planner reported `StorageBacked=false`. This is a warm filesystem measurement. Cold SSD latency and sustained paging are unverified.

Pairs give first and second call values in MiB. Forecasts for the second call cover incremental needs. Device deltas are changes since the previous reading, so they omit transient peaks. The layer cuts matched the plan on both models.

| Route and GPU | Forecast | Device delta |
|---|---:|---:|
| Granite resident, 4090 | 7580.03 / 6248.77 | 1026 / 0 |
| Granite offload, 4090 | 2577.65 / 1575.99 | 810 / 32 |
| Llama split, 4090, 11 layers | 3673.08 / 1544.17 | 2026 / 0 |
| Llama split, 3060, 5 layers | 3278.40 / 2044.55 | 1339 / 0 |
| Granite split, 4090, 16 layers | 5465.04 / 4615.94 | 662 / 0 |
| Granite split, 3060, 8 layers | 3643.78 / 3175.12 | 515 / 0 |

| Route | Generation seconds | Model first token ms | Decode tokens/s | Process peak RSS MiB |
|---|---:|---:|---:|---:|
| Llama roomy then capped | 2.0463 / 0.0709 | 229.61 / 14.50 | 122.78 / 135.00 | 3676.13 |
| Granite resident | 1.5756 / 0.0421 | 289.24 / 16.21 | 32.94 / 47.89 | 1757.67 |
| Granite offload | 2.0460 / 0.3462 | 305.90 / 56.99 | 3.59 / 3.60 | 1762.71 |
| Llama split | 2.5587 / 0.0722 | 252.86 / 11.38 | 90.79 / 119.13 | 3947.41 |
| Granite split | 2.0575 / 0.0475 | 338.49 / 18.05 | 24.44 / 41.96 | 2009.86 |

The final capped Llama call took 0.0967 seconds with a 20.11 ms first token and 103.17 tokens/s. Each model produced the same decoded output across its tested routes. Logits were not compared. The short offload run traded much lower decode throughput for a smaller GPU footprint.

## CPU expansion and warm CUDA limits

At `eae085937` on the Linux two-card host, cold admission for the same Llama and Granite files forecast 8,927.98 and 6,578.30 MiB respectively. The host had about 58 GiB available and no finite cgroup limit. The planner reserved 49 and 22 KV rows respectively. Each model passed both cold and warm with unchanged decoded output. An intervening 1 MiB limit refused both empty and loaded slots, and the loaded slot was reused afterwards. Warm incremental forecasts were 522.09 and 514.52 MiB. No prefix KV was retained. All physical read and major fault deltas were zero, so the timings exclude cold storage costs. Time to first token here excludes loading.

| Model and invocation | Process high-water RSS MiB | Wall s | First token ms | Decode tokens/s |
|---|---:|---:|---:|---:|
| Llama CPU cold | 8551.50 | 7.973 | 2309.77 | 4.14 |
| Llama CPU warm | 8577.93 | 3.427 | 2021.70 | 4.37 |
| Llama CPU after refusal | 8585.68 | 3.395 | 1976.22 | 4.30 |
| Granite CPU cold | 6172.03 | 5.671 | 958.17 | 9.69 |
| Granite CPU warm | 6175.38 | 1.074 | 403.01 | 10.58 |
| Granite CPU after refusal | 6178.83 | 1.078 | 432.77 | 10.96 |
| Qwen3.5 CUDA Auto | 2257.89 | 2.221 | 223.70 | 99.57 |
| Qwen3.5 CUDA warm with 4522 MiB limit | 2303.33 | 0.100 | 39.44 | 291.66 |

The Qwen3.5 0.8B Q4_K_M route increased device use by 2,760 MiB and then 18 MiB. The second preview kept the live cache intact. Execution disabled further growth, retained 949.125 MiB of casts on the same model and reproduced the first output. An initial harness run used an unsupported byte suffix and was rejected at parsing. The table records the corrected `4522MiB` request.

## SDXL and depth on the Linux GPU host

At `a9b5b74b3`, the Linux host used NVIDIA driver 595.112.07, cuBLAS 13.1 and cuDNN 9.24.
The main control used a byte-equivalent runtime for `d86e44b8c`. DA3 Small and Base each produced
identical cold and warm hashes on each GPU. The RTX 4090 outputs matched the main controls. The 3060
and 4090 hashes differed. Cross-card numerical tolerances were not checked.

SDXL base 1.0 used the local all-in-one `sd_xl_base_1.0.safetensors`, SHA-256
`e6bb9ea85bbf7bf6478a7c6d18b71246f22e95d41bcdd80ed40aa212c33cfeff`. The checkpoint has 2,515
F16 tensors and is 6,938,078,334 bytes on disk. The run used 512 by 512 pixels, two Euler steps,
CFG 5, seed 42 and F32 denoising activations with TF32 enabled.

| Component | Header payload in bytes | Staged F32 bytes from tensor shapes |
|---|---:|---:|
| CLIP-L | 246,121,114 | 492,242,228 |
| CLIP-G | 1,389,319,682 | 2,778,639,364 |
| UNet | 5,134,927,368 | 10,269,854,736 |
| VAE | 167,307,726 | 334,615,452 |

The old preview forecast 6,225,446,408 bytes against 10,342,957,056 usable on the 3060. The 4090
outputs matched main. Its measured resident weight total alone was 10,271,116,304 bytes. Reserved
and used pool sizes were 1,308,622,848 and 102,502,912 bytes. Process VRAM reached 12,392 MiB,
whole-card use reached 13,908 MiB and host RSS reached 21,388,111,872 bytes. The component rows
above are calculations. Telemetry did not separate the components.

The 3060 completed both denoising callbacks, then failed during VAE convolution. A 1,021.5 MiB
allocation found 97.3 MiB free after trimming. Observed whole-card use reached 11,399 MiB.
The crash handler temporarily filled root storage. Its process ended, space recovered and the failed
job's reservations were released. A child-only no-dump guard and a storage check were subsequently
verified on a CPU probe. Storage remained below the launch threshold. Component placement, Flux,
Z-Image and Qwen-Image GPU checks did not run in that batch.

### Correction and remaining uncertainty

At `5e619d27d`, the Windows CPU CLI read the same file size and tensor inventory. The revised
projection charges 10,269,854,736 UNet bytes plus 1,090,519,040 bytes of working space, yielding a
phase peak of 11,360,373,776 bytes. The 512 by 512 VAE allowance is 4,026,531,840 bytes plus
334,615,452 bytes of weights. A forced keep adds the retained UNet during decode. Auto can trim
and release those weights before VAE decode on a shared GPU. On CPU, the CLI preview and generation
both rejected a 1 MiB RAM limit with the same 17,901,883,620-byte requirement, comprising all staged
weights and the largest CPU workspace. Neither command allocated the full checkpoint.

These are corrected forecasts and model-free handoff tests. A new 3060 run is required to establish
output parity and actual peak memory. The forecast does not measure allocator fragmentation, the
UNet activation allowance is generic and the 4090 process peak includes allocations beyond weights.

## Windows DA3 Small on the RTX 3060

The local Windows RTX 3060 ran the DA3 Small checkpoint on the 256 by 256 shapes fixture, with CUDA driver 610.88 and two logical processors exposed to each .NET 10 CLI. Each row used a fresh worker. The control was `431be0949`. The candidate was built with the engine changes in `d4c861da9`, before that commit, so the binary reported the preceding `edd81a4b4` revision. Both runners had 257 PTX files. These are standalone CLI runs with a shared desktop. They do not measure in-process cache retention. Missing NVTX disabled profiling annotations.

| Run | CLI ms | Host free at launch (bytes) | Commit free at launch (bytes) | Peak working set (bytes) | Sampled private (bytes) | GPU free at start (MiB) | Whole-card high (MiB) | Process samples | Longest gap (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Main 1 | 1,577 | 20,956,897,280 | 48,046,845,952 | 770,007,040 | 1,200,742,400 | 11,098 | 1,421 | 7 | 218 |
| PR 1 | 1,812 | 20,794,810,368 | 47,966,642,176 | 815,349,760 | 1,243,693,056 | 11,098 | 1,421 | 8 | 220 |
| Main 2 | 1,930 | 20,547,260,416 | 47,918,080,000 | 803,905,536 | 1,297,485,824 | 11,098 | 1,469 | 9 | 218 |
| PR 2 | 1,707 | 20,666,105,856 | 47,976,579,072 | 815,013,888 | 1,256,648,704 | 11,046 | 1,360 | 8 | 218 |

Before this table, an initial alternating sequence took 6,021, 5,418, 1,629 and 1,602 ms. The two fast workers reported only about 2.7 MiB of working set. The old asynchronous delay could leave the monitor queued behind redirected pipe reads. Those host peaks are unusable. The table repeats the same inputs with the monitor waiting on the cancellation handle between samples. A 1 MiB stop test ended its worker in 46 ms. A separate one-second timeout stopped the CPU DA3 worker after six samples in 1,083 ms, with a longest gap of 218 ms. Sampling can still miss short allocations. The 200 ms NVIDIA samples include desktop activity. The timing lead reversed between the two pairs. No speedup, dedicated VRAM peak or memory-fit guarantee is established.

All eight raw depth arrays held 65,536 finite floats. The arrays and both PNGs were byte-identical across runs. File SHA-256 values were `12cd83baf633bdf77267331ec7c895761025e8a4a69b4a251db17ef6ac387911` for depth.npy, `5094bd67d899e4ea6d8f34fabc632a3188fb872580b7fe543360844628ed24ab` for depth.png and `7a8179c06a64000cf6b63e5d4191d8c7a06fcc6aafd2143d10b2294f753c5557` for image.png. These GPU checks are counted separately from the CPU catalog.

## Two A40s on Linux, December 28 UTC

Three separate workers each saw two NVIDIA A40s with 46,068 MiB each, 45,490 MiB free per card before the tests, and a PXB link. Driver 595.112.13, .NET SDK 10.0.403, CUDA PTX 9.0, cuBLAS 12.8 and NCCL 2.27.3. The CUDA 12 cuDNN library was rejected by the existing runtime compatibility check. These are the repository's tiny fixtures on two ranks. They do not establish full-checkpoint capacity, performance or eight-rank support.

| Worker | Tests | Result | Sampled peak on GPU 0 / GPU 1 |
|---|---|---|---|
| 1 | Qwen4 single versus split, GGUF vision prefill, Kimi | Both floating and packed Q8 split comparisons passed. GGUF image prefill and text service passed. Five separate vision checks lacked their fixture. The process containing Kimi timed out after 150 s. | 521 / 521 MiB |
| 2 | Qwen4 stage pipeline, vision, NCCL AllToAll and Kimi | Serial and pipelined passes agreed. All five vision tests passed. Default AllToAll timed out at 34 s. Kimi passed with NCCL shared memory and timed out on default transport at 36 s. | 553 / 553 MiB |
| 3 | Kimi with peer access disabled in Hartsy, NCCL AllToAll with peer access disabled in NCCL | Both passed with their requested transports. | 489 / 489 MiB |

NVIDIA memory samples were taken every 200 ms. Counts were 791, 591 and 194 per device. The peaks cover each worker's test interval, including initialization and any stalled calls. The sampler can miss brief allocations. No host peak or first-token benchmark was collected in these tests.

The first two workers used LLM tests from `75bb93b32` with Core, CUDA, Engine and Engine tests from `37ed2800c`. The vision rerun included all 32 shards under the Engine test fixture root. The five tests cover dynamic INT8 preservation, single-device prefill, bounded expert cache, two-device split and graph decoding. The GGUF case uses the LLM fixture and an embedded tokenizer. Qwen4 and the NCCL tests ran in separate processes on worker 2.

On worker 2, `NCCL_P2P_DISABLE=1` in a fresh process kept NCCL and selected shared memory in both directions. Kimi's synthetic BF16 and MXFP4 checkpoint matched CPU logits to 1e-3. A fresh default process on the same pair stopped advancing at the first 16-element AllReduce. This isolates a transport-dependent failure. The underlying driver or communication fault remains open. Use a bounded process for testing the default transport on affected hosts.

Worker 3 ran Core and CUDA at `314f6e247` with the Kimi test at `db3ed0ff2`. The test set `vram.p2pDisable=true` **without** the NCCL environment override. It asserted Hartsy's host-staged communicator, logged the throughput warning and matched CPU logits. The independent AllToAll test used `NCCL_P2P_DISABLE=1` with Hartsy's normal policy and verified every chunk over NCCL shared memory. Host staging moves collective data across RAM and performs reductions on CPU. It leaves the sharded model on both GPUs. The switch applies at communicator creation. After changing it on a running engine, preview and execution both refuse to reuse an existing NCCL communicator for that checkpoint. Unload the model and retry. Other models and existing host-staged communicators are unaffected. An already running NCCL collective cannot be rescued by changing the setting.

Reproduction filters for the isolated checks are `KimiK31ShardedCudaTests.TwoRanks_PeerAccessDisabled_UsesHostStagingAndMatchesTheCpuLogits`, `KimiK31ShardedCudaTests.TwoRanks_CudaShardedCheckpoint_MatchesTheCpuLogits` and `NcclAllToAllTests.TwoGpus_AllToAll_DeliversEveryChunk`. Each trial checked the transport log and required actual execution. Hardware skips and early returns do not count as successful runs.

### Active stream cleanup and Kimi rank loading

At `381b50e6a`, a fourth Linux worker had two 46,068 MiB A40s, 45,490 MiB free on each at entry, PXB, driver 595.112.13 and cuBLAS 12.8.4.1. Hartsy declined the CUDA 12 cuDNN library on the CUDA 13 driver. Three isolated test processes executed one case each without a skip. The binary and tiny fixture bundle had SHA-256 `c28bff07b2e73ed63faa41328198d2f03e2f95f02a2ee019d45431f10d0e939c`.

| Case | Compared with CPU | Peak sampled card use in MiB, GPU 0 / GPU 1 | Samples per GPU |
|---|---|---:|---:|
| Magenta RT3 tiny, eight one-frame calls on GPU 0 | Greedy codes identical and maximum absolute sample difference zero after activation sweeps following frames 1 and 4 | 325 / 3 | 166 |
| Kimi synthetic two-rank loader, Hartsy `vram.p2pDisable=true` | Host-staged collectives, logits within 0.001 | 325 / 217 | 30 |
| Same Kimi fixture, process-local `NCCL_P2P_DISABLE=1` | NCCL 2.27.3 reported shared memory in both directions, logits within 0.001 | 553 / 553 | 35 |

The 200 ms whole-card samples include discovery and initialization. Each interval starts at the test command's UTC start second and excludes its end second. Short peaks can be missed. The xUnit test bodies took 560 ms, 937 ms and about one second respectively. There was no host sampler. The Magenta test used `MagentaRtSessionGpuTests.Cuda_GreedySessionMatchesTheCpu`. It verifies a tiny numeric fixture, leaving full-weight LiveMusic execution and the Vulkan sweep unverified.

### Single-process NCCL transport check

The original blocking setup completed on all ranks even when the first exchange never finished. [NVIDIA's communicator guidance](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2273/user-guide/docs/usage/communicators.html) describes nonblocking operation and abort. [Group completion](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/groups.html) can precede submission to CUDA. The binding uses the [2.18.3 config prefix](https://github.com/NVIDIA/nccl/blob/v2.18.3-1/src/nccl.h.in) and the size and version fields expected by [2.27.3](https://github.com/NVIDIA/nccl/blob/v2.27.3-1/src/init.cc).

The factory now initializes nonblocking communicators on each rank's device, then sums one float per rank and checks every result. It polls every rank's asynchronous status before checking streams. The probe allows 10 seconds of polling. Initialization and each later collective allow 120 seconds each. These limits cover progress polling. They cannot interrupt a native call that fails to return.

When the probe stalls, Hartsy aborts the group and checks that every stream is usable before selecting host staging. The model stays sharded. The warning names the operation and pending rank. A device failure, failed cleanup or failure to drain streams stops the request. A failed collective after setup also stops the request without replay. With NCCL older than 2.18.3 or an explicit `NCCL_COMM_BLOCKING=1`, the factory starts with host staging. The separate process-per-rank transport has no new guarantees here. Hartsy changes no NCCL environment settings.

Three isolated Linux runs used .NET SDK 10.0.403, NCCL 2.27.3 and A40s with 45,490 MiB free per card at entry. Each individual xUnit test had to execute, without a hardware skip. The Core tests check gather, reduction and variable-size all-to-all contents. Kimi checks a synthetic BF16 decoder with MXFP4 experts against CPU logits within 0.001.

| Topology and setting | Check | Final transport | Test body | Sampled peak per GPU, MiB |
|---|---|---|---:|---|
| SYS, default | Two-rank Core | NCCL shared memory | 1 s | 489 / 489 |
| SYS, default | Kimi | NCCL shared memory | 2 s | 553 / 553 |
| SYS, peer disabled in NCCL | Two-rank Core | NCCL shared memory | 1 s | 457 / 453 |
| SYS, test process set `NCCL_P2P_LEVEL=SYS` | Two-rank Core | Host after direct probe timeout | 11 s | 481 / 481 |
| SYS, same injected condition | Kimi | Host after direct probe timeout | 11 s | 481 / 481 |
| SYS, peer disabled in NCCL | Two-rank Core | NCCL shared memory | 1 s | 505 / 505 |
| SYS, PXB and PIX, default | Four-rank Core | Host after probe timeout | 12 s | 457 / 461 / 481 / 477 |
| PXB on cards 1 and 2, default | Kimi | Host after direct probe timeout | 11 s | 425 / 517 / 517 / 383 |
| Same PXB pair, peer disabled in NCCL | Two-rank Core | NCCL shared memory | 1 s | 1 / 517 / 517 / 0 |

All nine passed. On the last machine, driver 595.112.13 and PXB reproduced the original conditions. NCCL logged direct pointers in both directions for Kimi. The timeout occurred before model loading. Each affected group logged `Abort COMPLETE` for every rank, then Hartsy selected host staging without changing the sharding or environment. This resolves the engine hang on these workers. It does not restore native peer communication on these links. The shared-memory controls used `NCCL_P2P_DISABLE=1` only in their own processes. The first two machines used driver 595.112.07.

The final worker used the changes in `2bb807c13`, including the four-rank check. Test filters were `NcclAllToAllTests.FourGpus_AutoTransport_ExecutesAllCollectives`, `KimiK31ShardedCudaTests.TwoRanks_CudaShardedCheckpoint_MatchesTheCpuLogits` and `NcclAllToAllTests.TwoGpus_AllToAll_DeliversEveryChunk`. The two earlier workers used interim builds and the corresponding two-rank Auto test. SHA-256 digests of their binary bundles in run order were `1e04635b17b23cc10dd6c867573fd9ffeb3abb04bac37091a63eddc934e46a5f`, `08559fcc1d8bd8df4684cf2cd669941b0198d051805168deadf5fbdd3726b3fd` and `9712d3690249ce2bc86e07590bf3b60e266cc5940a2926a632311d2266bbe877`.

The same 200 ms sampling and UTC boundaries as above produced 164, 35 and 15 samples per card on the first worker, 224, 80 and 20 on the second, and 234, 84 and 20 on the last. Entries cover every physical card, including residual usage around process boundaries. Timings are rounded test-body durations. These are synthetic checks without host peak or model throughput measurements. A healthy native direct link, eight ranks and production checkpoint sizes remain unverified.

### Core GPU integration follow-up

The Windows-built test bundle with Core and CUDA from `2bb807c13` had SHA-256 `0efc5210114bd8572905e71879accaaa4251e725dfa0d7b6cbe69b0884b36c76`. All three Linux jobs used that exact bundle, A40s, driver 595.112.13 and serial execution. `NCCL_P2P_DISABLE=1` selected NCCL shared memory for the two-rank transport tests. Default peer behavior was checked separately above.

* The entire Core `Category=GpuIntegration` filter on two A40s reported 136 passed, 26 failed and 42 skipped. Both two-rank collectives passed. The driver rejected the CUDA 12 cuDNN library. The failures were 22 convolution tests in `CudnnF32ConvGpuTests` and four cases in `AttentionPrefixRewriteGpuTests`. Whole-card samples peaked at 3,573 and 489 MiB.
* On one A40 with CUDA 13 and cuDNN 9.13, all 23 convolution tests passed along with two prefix tests. Four prefix tests still failed. This library version lacks the fused-attention graph operation Hartsy uses. The same 37 Vulkan cases skipped. Peak sampled card use was 2,093 MiB.
* On a single A40, the [CUDA 13 cuDNN 9.21.0.82 runtime](https://pypi.org/project/nvidia-cudnn-cu13/9.21.0.82/) enabled both fast paths. The x86-64 wheel SHA-256 was `f11b5ef83acf79e82c07943c2f2f74830d31943e90050570d6ec9f6a99394cbb`. All 29 tests in those two classes passed, including each of the 26 original failures matched by full case name. Peak sampled card use was 2,105 MiB. No code or assertion changed between runs.

The original 42 skips were 37 Vulkan checks (no compatible driver), three whole-run knob checks (no profile), and the four- and eight-GPU tests on the two-card worker. The four-rank case ran separately as recorded above. These were targeted retries of the failed classes. A complete green category run on one configuration remains unverified.

## December 28 integration suites

Release .NET 10, one project at a time, `Category=GpuIntegration`. The Windows Core run used the sources at `513a4d5b5`. Vision, ThreeD, Audio and the Linux projects used `98833146f`. Engine used `b35a130bc`. The local RTX 3060 had both CUDA and Vulkan enabled except where indicated. The Linux RTX A5000 used driver 595.112.13, CUDA 13 and cuDNN 9.21.0.82. Its bundle contained public binaries and committed fixtures only, SHA-256 `cc23a7ab33903ab6a29804286fc3663861d8fa3edbe2570dbfa9ae93e99c3d82`. Model downloads were disabled. The Linux worker had no usable Vulkan ICD or RAID files.

| Suite | Device | Runner passes | Guard returns within passes | Runner skips | Failures | Minimum free MiB |
|---|---|---:|---:|---:|---:|---:|
| Core | RTX 3060 | 218 | 0 | 6 | 0 | 7,387 |
| Vision | RTX 3060 | 14 | 0 | 0 | 0 | 10,282 |
| ThreeD | RTX 3060 | 33 | 11 | 6 | 0 | 7,116 |
| Engine | RTX 3060 | 60 | 0 | 87 | 0 | 10,323 |
| Audio, Vulkan only | RTX 3060 | 28 | 7 | 39 | 0 | 10,355 |
| Audio | RTX A5000 | 38 | 7 | 29 | 0 | 23,654 |
| Diffusion | RTX A5000 | 161 | 4 | 91 | 1 | 9,852 |

Samples measure free memory across the card. Short peaks can fall between samples. All eleven Linux guard returns reported Vulkan unavailable. ThreeD returned early for missing external inputs. The seven guard returns in the Windows Audio run required CUDA. The Vulkan MusicCoCa test ran the installed encoder and reported matching noise bytes. The Core skips include two profile checks run separately with `numerics.tileFromDevice=true` and four multi-rank tests. Earlier workers exercised two and four ranks. Eight ranks remain unverified.

`WanActivationPeakGpuTests.TheForwardsActivationsFitTheirReserve` completed both calls at 33,390 tokens. The measured activation peak was 5,478 MiB against 6,753 MiB reserved for activations. Keeping converted weights added 3,122 MiB, reaching 8,600 MiB. Both synthetic YuE2 swaps passed. The real YuE2 checkpoint was absent from this worker.

`MovieRollVaeGpuTests.Cuda_PipelineDecode_ReadsNothingBackAndPrintsTheMaxErrorAgainstCpu` had zero device readbacks but failed the frame comparison at flat index 92,187. The largest absolute error was 0.002916 against 0.0025. The earlier Windows checks of main and the branch both measured 0.003169. The assertion remains unchanged.

On a separate A40 with driver 595.112.13 and the same bundle, each arm ran in a new process. The unchanged comparison produced zero readbacks on all five runs.

| Profile change | Maximum absolute frame error | Within 0.0025 |
|---|---:|---|
| Default | 0.002557 | No |
| `numerics.noTf32=true` | 0.000006199 | Yes |
| `numerics.sdpaNoTf32=true` | 0.002557 | No |
| `numerics.convCudnnF32=false` | 0.000004172 | Yes |
| `numerics.highPrecisionGemm=true` | 0.000006199 | Yes |

These controls implicate TF32 rounding on the F32 convolution path. The attention-only control left the error unchanged. For the upcoming released decoder comparison, the expected change is bounded. The same seeded latent must keep the same frame count and dimensions with mean frame SSIM of at least 0.999. This allows rounding after convolution and 8-bit pixel conversion. The tiny CPU comparison must still meet its original 0.0025 maximum error.

### CUDA Diffusion after the decoder change

The full Diffusion suite at `24a8e847a` used a clean Release bundle of compiled code and public fixtures, SHA-256 `ef7795a175bcb0798b0237afb2ec8c523bb5ef40359575a0fc9b3347e8f51ea7`. An RTX A5000 worker stopped making visible progress after four MiniMax H3 attention checks. Device use stayed at 333 MiB and utilization at 100% for over four minutes. We stopped that run. The last completed test does not identify the cause.

A fresh NVIDIA L4 worker on Linux with driver 595.112.13 ran the same bundle with a 90-second inactivity timeout. The runner reported 164 passes, 89 skips and no failures in 154 seconds. Four passing Vulkan cases reported an internal skip, leaving 160 executed checks. Across 442 samples, free device memory started at 22,566 MiB and reached a minimum of 13,036 MiB. The MovieRoll check passed the original no-readback and 0.0025 error bounds with maximum absolute error 0.0002143. The two worker runs cannot establish A5000 reliability or real-checkpoint performance.

With CUDA disabled on the Windows RTX 3060, the same revision and filter ran in 37.28 seconds. Of 253 cases, 63 passed and 190 were skipped with no failures. Another 23 of the passes returned early because CUDA was unavailable, leaving 40 executed checks. Free memory reached a minimum of 8,660 MiB over 73 samples. Cases shared by both platforms count in each run.

### LLM integration on the RTX 3060

The Windows Release build with the LLM sources at `a44d76166` ran the full CUDA and Vulkan category offline on driver 610.88. The 257 PTX and 215 SPIR-V files matched the earlier `f0f702850` reference byte for byte. Of 745 cases, 707 passed with no internal skip messages, 38 were skipped and none failed. Over 554 seconds and 1,067 samples, free VRAM started at 10,593 MiB and reached 5,120 MiB. Free physical RAM reached 13,870 MiB. The samples cover the machine, including other processes.

Of the skips, 29 required absent or unconfigured checkpoints or reference data, six required more GPUs, one required an exclusive device with a driver that refuses allocations past capacity, and two required an explicit run profile. A separate run with `numerics.tileFromDevice=true` passed all four profile checks including the two skipped above. It used the later `3733e4af9` base with the CPU context changes. The main GPU suite predates the streamed CPU final-token optimization. No full eight-rank run is claimed.

## MovieRoll released decoder comparison

A fresh `f0f702850` build alternated with `b35a130bc`. Both used the same 257 PTX files on a Windows RTX 3060, driver 610.88, CUDA 13 and cuDNN 9.21.0.82. This is the released HunyuanVideo 1.5 VAE decoder, 5,042,560,980 bytes on disk, run directly by `MovieRollDecodeLatentsTests`. It bypasses the video recipe and its denoiser. A preliminary main attempt at a 17 × 30 grid was stopped when free VRAM fell to 635 MiB. No output or comparison is claimed at that size.

The paired runs decode the same three F32 latent frames from `TorchCompatibleNoise`, seed 7, at 8 × 12 with one latent per chunk. Each produces nine 192 × 128 RGB frames. The input file SHA-256 is `29d72076afbb1382cfda52deb96cf6c18dc83eb127abe909eafc22dd529c8dc2`. Wall time covers the test run as timed by VSTest. The decoder timer includes device synchronization. Milliseconds per frame divide decode time by nine. The pre-run card reading was 10,639 MiB free. Samples roughly 0.5 seconds apart include the whole card and can miss short peaks.

| Arm | Wall s | Decode s | ms/frame | Minimum free MiB | Mean SSIM vs main |
|---|---:|---:|---:|---:|---:|
| Main 1 | 11.108 | 4.8 | 533 | 5,716 | — |
| Branch 1 | 12.000 | 5.5 | 611 | 6,004 | 0.99999609 |
| Main 2 | 10.764 | 4.7 | 522 | 5,844 | — |
| Branch 2 | 10.868 | 4.9 | 544 | 6,004 | 0.99999609 |

The lowest individual frame SSIM was 0.99999381 using a 7 × 7 uniform window, sample covariance, and a mean across color channels. The maximum difference was one code value. Each arm repeated its own pixels exactly. The branch took 0.7 and 0.2 seconds longer to decode. The corrected F32 convolution path met the predeclared 0.999 floor. On the tiny full pipeline, the RTX 3060 maximum absolute error fell to 0.000008672 with zero readbacks and default settings.

### Streamed decoder tail lifetime on December 28 UTC

The next comparison used the same decoder, seed, latent dimensions, chunk size, driver and matching PTX. Main `f0f702850` alternated with the one-shot decoder change in `bad9d1849` (built from `8200fcfc5` plus the pending edits). Only a private decode can retire a causal tail at its last read. Callers that can roll back still stage tails until commit. The last chunk of a one-shot decode needs no successor state.

| Arm | VSTest s | Decode s | First / minimum free MiB | Samples | Mean SSIM vs main |
|---|---:|---:|---:|---:|---:|
| Main 1 | 47.228 | 8.5 | 10,610 / 5,752 | 93 | — |
| Branch 1 | 12.316 | 5.8 | 10,610 / 6,040 | 26 | 0.99999609 |
| Main 2 | 11.043 | 4.8 | 10,610 / 5,848 | 23 | — |
| Branch 2 | 11.485 | 5.3 | 10,610 / 6,040 | 24 | 0.99999609 |

Both branch outputs matched all nine RGB frames of `b35a130bc` byte for byte (SHA-256 `7917e543e1275ffffdb12283bb023194b7d010b52ba4c3e398351615209efbf0`). Each main run reproduced its earlier digest. The maximum difference from main was one code value. The small pipeline test again returned 0.000008672 maximum absolute error and zero readbacks. Disk traffic overlapped the first round. The second branch decode took 0.5 s longer. Neither the timings nor the 288 and 192 MiB differences in sampled free VRAM isolate the effect of retiring tails.

For this chunk the forecast is 3,485,238,284 decoder weight bytes plus 805,306,368 activation bytes, 2,654,208 output bytes and 2,359,296 history bytes. The attention copy phase was smaller. That is 4,096.56 MiB before headroom. The sampled whole-card change from process launch was 4,570 MiB, **473.44 MiB more**. The runs opened CUDA and cuDNN from cold and both showed a plateau at 9,408 MiB free before the steep drop. Device setup and pooling can contribute to that difference. Sampling at about 0.5 s cannot attribute the difference to specific allocations. Live admission uses the initialized backend after sampling has drained. This standalone decode does not measure that transition or a full video generation.

The installed text sidecar had 1,446 tensor descriptors. Its text weights include 196 FP8 matrices. The F32 token table and 57 widened norms together occupy 2,180,806,656 bytes. The text-only upload totals 8,706,353,152 bytes with the stored matrices and biases. The VAE keeps both halves in host F32 (5,042,536,460 bytes). The summed mandatory host copies are 7,223,343,116 bytes even with a resident GPU. The VAE source closes before the Qwen mapping opens. These are header calculations. Glyph encoding, prompt work and complete pipeline peaks remain unmeasured.
