# Auto placement review

This work started at HartsyInference `639a1ceb65838de620b1c5d957a6f315b8f861b7`. See the [client controls](../../docs/MULTI_GPU.md), [offline campaign](README.md), [CPU evidence](VERIFICATION.md) and [CUDA results](CUDA.md). An accepted memory forecast is specific to the request, backend and current free readings.

## Reference implementations

| Pinned source | Behavior examined | Hartsy implementation |
|---|---|---|
| llama.cpp [fit.cpp](https://github.com/ggml-org/llama.cpp/blob/3bc92c8914db251f1eab3c01feddd2162ec3a71c/common/fit.cpp) and [multi-GPU guide](https://github.com/ggml-org/llama.cpp/blob/3bc92c8914db251f1eab3c01feddd2162ec3a71c/docs/multi-gpu.md) | Project model and context buffers per device, allow per-device margins and adjust automatic settings within constraints. Separate layer distribution from tensor splitting and expert overrides. | Hartsy already had a GGUF demand reader, a split planner and Qwen4 expert stages. The ordinary transformer loader now accepts the planner's byte-weighted stage boundaries. Qwen35 hybrid execution remains single-device. RAM and Windows commit are additional checks. |
| ComfyUI [model management](https://github.com/Comfy-Org/ComfyUI/blob/3640a9fa3db75e9cfc47a5f6f80e20f0ed6008ed/comfy/model_management.py) and [model patcher](https://github.com/Comfy-Org/ComfyUI/blob/3640a9fa3db75e9cfc47a5f6f80e20f0ed6008ed/comfy/model_patcher.py) | Inference headroom, reuse loaded models, partial loading and unloading, pinned buffers. | Hartsy already had a residency ledger, phase unloading and block streaming. The new process-wide reservations cover pending allocations for participating loaders. Image and video use the requested geometry for activation admission. Warm hybrid text forecasts account for the retained cache separately from the cost of growth. |
| Strata [GPU placement](https://github.com/Niko1221/Strata/blob/464a7bde8c67caf98a65a971fa8bc9856720941c/engine/include/strata/mgpu/placement.hpp) and [RAM copies](https://github.com/Niko1221/Strata/blob/464a7bde8c67caf98a65a971fa8bc9856720941c/engine/include/strata/core/resident_ram_copy.hpp) | Keep useful experts near execution, limit owned host copies and distinguish GPU and host execution. | Hartsy reuses the CUDA expert cache and file-backed GGUF weights. Qwen35 MoE can use a bounded GPU cache, limited pinned copies and mapped misses. Disabling CPU expert computation selects GPU uploads for misses. This is a separate C# implementation. |

These are source comparisons. No upstream timing measurements were made on matched hardware.

## Qwen regression

The [public header](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/tree/a483e9e6cbd595906af30beda3187c2663a1118c) for UD-Q4_K_XL describes `qwen35moe`, 40 blocks, 256 routed experts per layer and top 8 routing. The 22,360,456,160 byte file rounds to 20.8 GiB. The earlier 2.5 multiplier predicts 52.1 GiB. This is a representative file. The original reporter's exact file and GPU configuration remain unknown.

`HybridMemoryTests` reconstructs 733 tensor descriptors, including Q4_K, Q5_K, Q6_K, Q8_0 and F32. Its 11 GiB GPU and 36.4 GiB RAM readings are synthetic. The CPU route widens quantized projections. A packed backend retains supported blocks. The loader and profile share the promotion rules for projections, host vectors, convolutions and embedding gathers. The host check compares conversion with execution, charging copied untiled projections, widening scratch, recurrent state, KV and optional projector copies. An offloaded plan also accounts for missed expert layers and pinned copies. A storage-disabled plan reserves space for the mapped weights. On Windows, commit is checked independently. File-backed reads may fault and the OS still controls page residency.

## Preview and model replacement

Placement probes can reuse parsed GGUF headers through a bounded weak cache. Each open checks the raw header digest of every shard it reads. A cached entry contains no mapped handle, tensor data, user prompt or memory reading. The Qwen3.5 image path shares the generator’s template tail, splice layout and encoder resize. Text-only transformer forecasts use the embedded tokenizer when present. Other paths flag assumed context.

For Windows GPUs the inventory reads [NVML device memory](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlDeviceQueries.html) by CUDA UUID where available. It uses the smaller of free physical memory and the CUDA budget. If NVML is missing the physical reading is null and CUDA still supplies its allocation budget. During hybrid rechecks the backend can reclaim its own unused pool pages. Zero free bytes remains a valid reading.

On a single CUDA slot, the provisional replacement budget includes only weight bytes reported by that slot’s own backend while idle. The engine replans from live readings after release. It does not credit other models’ host allocations, split stages or a global GPU pool. A warm expert request reserves capacity for cache growth after subtracting actual device occupancy and owned pinned copies. A Windows commit shortage can select a smaller automatic GPU expert cache while leaving explicit GPU-only placement intact.

On profiled CUDA text paths a cold Auto plan first selects a route with temporary casts. The engine then checks whether each participating device can retain its converted projections, including the final head on the logits stage. An explicit cache request includes widened weights during split selection. Expert offload uses temporary conversions. On a warm request the CUDA accounting separates live casts from other weights. It reserves the unfilled portion and can stop further automatic cache growth under pressure. Existing casts remain charged. Whole-stack grouped expert calls use the per-expert fallback when their additional temporary scratch would exceed half the standard workspace reserve.

## Executor and coverage limits

| Route | Admission and execution | Evidence still needed |
|---|---|---|
| Qwen35 dense and MoE GGUF | Single CUDA device, profiled CPU expansion, resident Vulkan with the backend's packed format list. Auto can choose an allowed GPU and can fall back to CPU on an unpinned Auto backend. A recoverable CUDA upload failure before generation can retry once with bounded expert offload or a smaller automatic cache. The 35B retry uses synthetic readings and a typed error. | Real 35B and other mixed-quant MoE loads, cache hit ratios, storage bandwidth, sustained concurrent traffic, F16 KV growth and large media prompts. No recurrent multi-device split. |
| Plain CPU Llama, Qwen2, Qwen3 and Granite MoE GGUF | Read all shard lengths and tensor shapes. Charge widened weights, projection copies, F32 KV and the peak of prefill, decode, logits and sampling, and prefix retention. Score buffers and teacher forcing use the effective output length. The loader checks physical memory and Windows commit separately. An unpinned Auto backend may use this slower path. | Mixed-format, tied and sharded synthetic fixtures execute the loader's real weight preparation. Local Granite preview and refusal agree. Additional layouts, fused Granite stacks and attached projectors have no CPU transformer profile. |
| Ordinary CUDA transformers | Single, supported MoE CPU offload and contiguous byte-weighted layer splits. Exact profiles charge the final head, KV and a full prefill per stage. Forced devices and ratios constrain selection. | Two-card Llama and Granite checked on the initial draft. Remaining gaps include live peak sampling, shared memory, peer-link scoring and tensor-parallel forecasts. Conservative packed host guard retained. |
| Qwen4 | Existing per-layer expert, attention and recurrent-state calculations used for CUDA stages. The plan accounts for F32 and untiled projections, skips unaffordable optional embedding uploads and checks physical upload headroom separately from prefill. Under a VRAM limit, a warm slot charges retained CUDA cast copies to their actual stages and stops cache growth. Single-device Auto honors the fixed expert-cache setting on every primary, including zero for host execution. Pinned expert copies share one RAM and commit allowance across stages. Capped text uses the rendered prompt, requested reply and padded attention storage on cold and warm requests. Each stage rechecks unallocated attention and recurrent state, lazy parameter uploads, expert cache growth and prefill workspace. A VRAM cap or reserve keeps uncached experts on the CPU. A prefix miss gets no credit for the previous state until its release is observable. Unsupported per-stage cache overrides or ratios produce a diagnostic. | Multi-GPU execution with this patch, cold image tower and storage traces. |
| Image and video | Profiled recipe phases charge the primary and participating GPUs separately. Shared roles fold into one device peak. CPU previews distinguish host load estimates from generation peaks. The SD 1.5 CPU guard checks mandatory CLIP widening on floating-point, single-file LDM checkpoints. SDXL stages F32 weights and counts a retained CFG replica during VAE decode. A matching plain Wan pair charges both host mappings but only one GPU expert at a time. Qwen-Image v1 standalone F16, BF16 and F32 safetensors support header-based DiT weight ranges without LoRA or ControlNet. These ranges are validated against prepared tensors and reserved before cold preload. A failed sharded Qwen-Image upload releases previously attempted ranges and invalidates incomplete residency. | Qwen-Image activation and transfer peaks remain unknown. Other DiT layouts still use pooled estimates. Per-device caps on sharded recipes, allocator enforcement and sustained concurrency need more work. |
| FastFrames-S training archive | The recipe and host planner select the same EMA envelope. The CPU uses F32 and GPU staging uses F16. Both paths account for conversion scratch, Wan copies, refiner and decoder copies, the local scaled FP8 umT5 and missing position biases. A CPU text encoder also reserves its largest projection cast on every prompt. Failed uploads and prompt encodes release staged weights on the text device. | Other text encoder layouts, frame cache and forward peaks. Hard budgets without a complete profile remain unsupported after known shortfalls are checked. |
| SeedVR2 restoration | Both restore routes enforce the device policy, validate companion paths and preserve explicit target areas. For official ZIP archives, account for the largest live combination of the source, reorder buffer, F16 outputs and subsequent CPU F32 copies. Plain safetensors separate mapped and converted weights. Release the VAE and DiT phases on failure. | No full local checkpoint. The host check is a minimum. Legacy pickles, quantized repacks, optional packing, activation peaks and CPU video buffers need measurement. GPU restoration requires staged host weights. Hard limits remain unsupported. |
| Vision and embeddings | Primary-device services check GPU allowlists, CPU execution and fallback before loading. Generative perception forwards memory settings to its image pipeline. | DINOv3 ViT-L/16 CPU has a single-image profile. Other primary-only encoders lack verified byte profiles. Hard limits that cannot be checked get an unsupported diagnostic. |
| Directory checkpoints and specialized GGUF loaders | Directory preview and load check the same policy before reuse or eviction. DeepSeek retains its dedicated host plan. Unsupported hard limits on unprofiled paths are refused. | Model-specific byte profiles for the remaining directory loaders, tensor parallelism and nonhybrid Vulkan. |
| Batch transcription | Whisper and DistilWhisper use local tensor headers to separate mapped weights, converted weights, tied storage and decoder caches. Admission on warm hits charges missing uploads and another decode window. The native request can narrow the engine policy. | The device credit uses a free-memory delta that other activity can affect. The waveform, alignment and forward workspace are unprofiled. A partial fit remains unknown. Capped GPU jobs reject unprofiled diarization, score checkpoints or missing Whisper inventories. |
| Other audio and services | Duo checks the speech, aligner and Intent devices against the server policy. Known audio runner sizes participate in admission. Existing specialized profiles and fallback paths remain. Unsupported restrictions on participating paths are rejected. | Dedicated profiles and executor integration for the rest of the catalog, real runs per checkpoint and all backends. |

Before the vocabulary and sampler accounting change, a CPU Granite 3.0 1B A400M Instruct Q4_K_M request on Windows had 14 prompt tokens and an 8-token output budget. Preview and a load with a 1 MiB limit reported 6.42 GiB required. This includes the 821,845,024-byte mapping, F32 storage, 23 KV rows, prefill and 512 MiB headroom. The preview saw 4.98 GiB free. This was a real header and an early refusal. No generation was attempted under that limit.

At `3718ae426` the Windows CPU CLI completed that request with greedy sampling and an 8 GiB cap. The guarded worker started with 14.64 GiB free physical RAM and 32.10 GiB available commit. It took 10.537 s with a sampled peak working set of 6,446,485,504 bytes and peak private bytes of 5,592,834,048. Replaying the preview with matching `--temperature 0` at `0543bb3c8` projected 6,899,047,584 bytes (6.43 GiB) in logits and sampling. This exceeds the sampled working set by 0.42 GiB. The forecast includes 512 MiB of headroom. Process samples include runtime allocations and can miss brief peaks. These are separate CLI invocations, without a first-token timer.

The CPU check also read both Qwen2.5 Coder 7B Instruct quantizations on the RAID. Their headers report a single file with `split.count=0`. At 44 KV rows the Q4_K_M file needed 49.14 GiB and Q6_K needed 50.60 GiB. Both copies of the dense Qwen3 4B Q4_K_M checkpoint needed 26.61 GiB for 23 rows. These are CPU projections, including full conversion of the packed weights and copies for fused projections. Live RAM was below each requirement.

The CPU transformer forecast uses the width of the final hidden row and the vocabulary in the GGUF. It includes numeric sampler arrays, the possible raw score copy, speculative verification rows and the retained token IDs. Thread-local sort scratch is priced even if a previous call left buffers on the worker. Actual managed string and tokenizer lifetimes, thread stacks and memory fragmentation are outside those tensor and array counts.

The policy expresses admission limits. It cannot force a driver allocation limit, guarantee that a mapped page stays resident, or make another process release memory. Candidate preference is deterministic and favors resident execution. A calibrated latency model, storage prefetch tuning, automatic context reduction and general allocator recovery remain open. The planner does not intentionally cut a requested prompt or response to fit. The supported projections still depend on backend workspace estimates and incomplete media-token information outside the single-image Qwen35 path.

## Test evidence

Windows, .NET 10 Release, local weights only. The engine also built for .NET 8 without diagnostics. Each test project is counted once per filter using the latest completed run for that project. The CPU lane excludes synthetic smoke, integration, GPU integration, GPU benchmarks, GPU reproductions, slow tests and real network access. The CUDA lane selects GPU integration without real network access. The runs span development builds of this branch. In particular the first CUDA runs preceded later cache, image and switch accounting edits. Skips include unavailable models, GPUs and optional fixtures.

| CPU lane | Passed | Skipped |
|---|---:|---:|
| Core | 1,193 | 2 |
| ModelAssets | 650 | 4 |
| LLM | 2,047 | 15 |
| Engine | 3,700 | 33 |
| API | 330 | 10 |
| CLI | 279 | 9 |
| Diffusion | 1,819 | 19 |
| Audio | 1,179 | 21 |
| ThreeD | 1,457 | 1 |
| Vision | 217 | 1 |
| Vision.Dinov3 | 55 | 0 |
| Voice | 63 | 0 |
| World | 89 | 0 |
| WorldViewer | 34 | 0 |
| WorldViewer.Avalonia | 3 | 0 |
| **Total** | **13,115** | **115** |

With continuous batching enabled, a request with a memory budget uses the fixed pipeline after scheduled work drains. The warm forecast counts both retained prefixes and allocated scheduler buffers against the limit. Freeing the page indices leaves those buffers allocated. A regression grows two unequal layers, returns every page, and checks admission at the exact limit and one byte below it. Host-only directory executors validate the resolved policy before switching models.

The model-free checks include the packed and expanded forecasts, tied Q8 embedding execution with a partial kernel set, replacement of a GGUF shard under the same timestamp, device selection, exact split cuts, warm cache growth, missing telemetry, atomic admission, release, retry selection and retention. The small Q8 file caught a hidden-state path that tried to read a packed table directly. It now uses the same gather as generation. A fake runner retention test originally depended on available host RAM during concurrent jobs. It now injects the ample host reading the test requires. The CPU totals exclude the separate live generation, component and reference checks.

The last engine run used serial collections after one parallel run failed the wall-clock assertion in `DuplexVoiceSessionTests.ASlowFrame_IsLateForNoLead_AndOnTimeWithEnoughLead`. It passed without changes to the assertion. The CPU totals above use the completed serial run.

| GPU integration lane | Passed | Skipped | Failed | Interrupted |
|---|---:|---:|---:|---:|
| Core | 210 | 3 | 0 | 0 |
| LLM | 703 | 36 | 0 | 0 |
| Engine | 59 | 88 | 0 | 0 |
| Vision | 14 | 0 | 0 | 0 |
| ThreeD | 32 | 7 | 0 | 0 |
| Diffusion | 188 | 61 | 1 | 1 |
| Audio | 51 | 13 | 0 | 1 |
| **Total** | **1,257** | **208** | **1** | **2** |

The GPU integration filter includes both CUDA and Vulkan tests. The first parallel diffusion attempt was excluded. The serial diffusion and audio runs hit inactivity limits during `WanActivationPeakGpuTests.TheForwardsActivationsFitTheirReserve` and the real-checkpoint YuE2 LoRA swap. The remaining cases ran separately with the earlier test sequences excluded. The integration counts describe that original run and exclude separate CLI checks, the two-card reference and diagnostic reruns.

The isolated Wan rerun on a 4090 completed all four forwards. The test measured 5,478 MiB of activation memory against its 6,753 MiB reserve at 33,390 tokens. This measurement covers activations only. The isolated YuE2 swap on the 12 GiB RTX 3060 passed in 3.4174 minutes at `a9b5b74b3`. Each of five passes alternated the released int8 checkpoint with or without its instrument LoRA. The cache held 3,026 MiB of weights and casts on base runs and 3,152 MiB with the adapter. Every disposal returned to zero weight bytes and zero retained int8 row-scale buffers. After the final trim 64 MiB remained reserved in the pool, with 11,037 MiB driver free compared with 11,201 MiB at start. This checks the model caches, not reclamation of all driver state.

The GPU failure is `MovieRollVaeGpuTests.Cuda_PipelineDecode_ReadsNothingBackAndPrintsTheMaxErrorAgainstCpu`. Rerunning the same test assembly and tiny fixtures against both the base and the revised runtime produced the same maximum absolute error of 0.003169 at element 92187 of 96768. Both measured 0.124251232 on CPU and 0.12742044 on CUDA. The test threshold remains 0.0025. The later [isolated CUDA tests](CUDA.md#measured-cuda-conversion-choices) passed on a 4090 and a 3060 with the original threshold. The earlier difference remains unexplained.
