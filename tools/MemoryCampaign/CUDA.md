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
