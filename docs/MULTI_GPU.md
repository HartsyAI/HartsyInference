# Multi-GPU operation

Inspect `hartsy memory status --json` for host readings and CUDA ordinals. The inventory omits Vulkan adapters.
Confirm physical GPU identity, especially when `CUDA_VISIBLE_DEVICES` changes the order.
[PlacementConfig](../src/HartsyInference.Core/Backends/PlacementConfig.cs) controls execution.
[MemoryPolicy](../src/HartsyInference.Engine/Planning/Memory/MemoryPolicy.cs) constrains plans.

| Purpose | Library settings | CLI |
|---|---|---|
| Fit LM layers across cards | ShardDevices, optional ShardRatios | --device "cuda:0+cuda:1" (text), --lm-shard-gpu |
| Fit diffusion blocks | ShardDevices + EnableDitSharding | --dit-shard-gpu |
| Place text encoder or VAE | TextEncoderDevice / VaeDevice | --te-gpu / --vae-gpu |
| Run CFG branches concurrently | CfgParallelDevice | --cfg-parallel-gpu |
| Split attention context | ContextParallelDevices (primary first) | --cp-gpu |
| Serve independent requests | One InferenceEngine per ordinal | Separate processes or library routing |
| Audio on one card, LLM on another, one engine | Engine on the audio card; TextRequest.Device on every LLM request | --device (text) |

DiT sharding, CFG and context parallelism are mutually exclusive. Explicit choices override
`--parallel auto`. For image/video the primary comes first. Use `--gpu 0` to select GPU 0 explicitly.

## Memory planning in the CLI and API

Use matching model, prompt, output allowance, sampling, geometry and device settings in preview and generation.
Replace the example paths with local files.

```sh
hartsy memory plan -m ./model.gguf "Describe the aurora" --max-tokens 256 --devices cuda:0,cuda:1 --multi-gpu on --json
hartsy text -m ./model.gguf "Describe the aurora" --max-tokens 256 --devices cuda:0,cuda:1 --multi-gpu on
hartsy memory plan -m ./model.gguf "Hello" --devices cuda:0,cuda:1 --split-mode layer --split-ratios 2,1 --verbose
hartsy memory plan -m ./video.safetensors --modality video --width 832 --height 480 --frames 25 --ram-reserve 4GiB
```

| Verdict | CLI exit | Interpretation |
|---|---:|---|
| Resident or Streamed | 0 | Estimated fit. The loader can recheck under the slot lock. |
| Infeasible | 2 | A known requirement exceeds available resources or policy. |
| Unknown | 3 | Missing measurements or unsupported guarantees. A fitting minimum cannot establish peak fit. |

Check `deviceCapacityBytes` for the primary GPU. Zero means exhausted, null means no separate budget.
`capacityBytes` can include pooled memory or a configured ceiling. Inspect each stage. Reserves leave
headroom at planning time. Exclude a GPU to leave it unused. These controls do not enforce OS allocation limits.
See [support](../tools/MemoryCampaign/AUTO_PLACEMENT.md) and [measurements](../tools/MemoryCampaign/COVERAGE.csv).

### Controls

Use `auto`, `on` or `off` for permissions and bytes, KiB, MiB or GiB for sizes.
Listing cards permits selection. A split needs a supported loader and split controls.

| CLI | JSON memory field | Effect on supported paths |
|---|---|---|
| `--devices cuda:0,cuda:1` | `devices` (string array) | Restrict GPU selectors. Use explicit ordinal keys such as `cuda:0` or `vulkan:1`. |
| `--multi-gpu off` | `multiGpu` | Limit a placement to one GPU. |
| `--cpu-offload off` | `cpuOffload` | Disallow weight offload to host memory. Ordinary host allocations are still necessary. |
| `--storage-offload off` | `storageOffload` | Disallow plans that rely on rereading cold weights. Checkpoints may still be memory-mapped. |
| `--ram-reserve`, `--vram-reserve` | `ramReserve`, `vramReserve` | Leave space for the OS or other applications. |
| `--ram-limit`, `--vram-limit` | `ramLimit`, `vramLimit` | Cap the planner's host or per-device budget. |
| `--retention unload` | `retention` | Select `auto`, `keep` or `unload` after generation. |
| `--primary-device cuda:1` | `primaryDevice` | Text primary within the allowed set. Image and video use `--gpu 1`. |
| `--placement split` | `mode` | Text placement. Choose `auto`, `gpu`, `split` or `offload`. |
| `--split-mode layer`, `--split-ratios 2,1` | `splitMode`, `splitRatios` (number array) | Require a text layer split. Give one positive relative weight per device, in device order. |
| `--cpu-compute`, `--cpu-fallback` | `cpuCompute`, `cpuFallback` | Independently permit CPU execution and CPU-only fallback for text. |
| `--expert-cache-vram`, `--expert-cache-ram` | `expertCacheVram`, `expertCacheRam` | Limit GPU and host copies of routed experts on supported MoE paths. |
| `--prefetch off` | `prefetch` | Skip speculative GGUF expert uploads and block lookahead on supported image and video streaming paths. |

- CUDA GGUF Auto can search allowed primaries even with GPU or offload mode fixed. Keep fallback enabled.
  Pinning a primary, explicit shards or a split prevents that search. Inspect `placement.autoCandidates`,
  `deviceBudgets`, `stages`, `assumedContext` and `promptTokens`. The search can stop at a resident fit.
  Loaded slots report `auto_candidates` and `upload_retry_reason`.
- Use `--messages-file` for chat or `--image` for vision input. Match thinking, sampling and graph options.
  On eligible Qwen3.5 CUDA paths check `placement.kvCacheType` near 8,192 prompt tokens including eight
  padding tokens. Loaded `kv_cache_type` can differ from `current_kv_cache_type` after growth.
- If a dense Qwen3.5 CUDA placement cannot fit its extra graph embedding table, automatic placement
  can keep the output weights on the GPU and gather token embeddings on the host. Block-aligned Q8_0
  embeddings are decoded one row at a time without keeping a second F32 host table. The placement reason
  reports eager decode. That slot stays eager for later greedy requests until unload. Explicit graph
  requests and disabled fallback retain the graph budget.
- `--cache-weight-casts auto` retains converted projections when device and commit budgets allow.
  On includes potential projection costs and can conflict with expert offload. Off can slow prefill.
  Native `request.cacheWeightCasts` and compatible `hartsy.cacheWeightCasts` take booleans or omission.
  Unload before changing an explicit slot choice.
- `--prefetch off` disables speculative uploads, preserving hits and required uploads. Required text
  prefetch needs eligible CUDA GGUF expert cache and CPU misses. Each Qwen4 stage must fit a whole local
  expert. Check `storageBacked`, `cpuExperts` and `expertUploadBytes` for temporary misses. A long prompt
  can touch every expert. Budget for rereads even on a warm model.
- CPU Auto can avoid projection copies on profiled GGUFs. Inspect `skipProjectionFusion` and
  `projectionCopyBytesAvoided`. A tighter budget can reload idle models. Use `--retention keep` to preserve one.
- Integrated Vulkan can use a shared heap. For `sharesHostMemory`, allow the larger host/device reserve.
  Without `VK_EXT_memory_budget`, `deviceBudgetEstimated` can overstate free memory.

### Image, video, vision and mesh

Explicit multi-GPU image/video placement cannot guarantee per-card hard budgets. With caps or reserves,
automatic parallelism stays on one GPU. Without an enforceable resident block count, budget the resident peak.
Check supported component roles and actual fallback logs.

| Path | Preview inputs and limits |
|---|---|
| Ming-Image | Match `--text-encoder`, `--vae` and DiT paths (`components.ling`, `components.vae`). Private Ling copies give a host minimum. Denoising and VAE remain unpriced. |
| Qwen-Image v1 | Plain half or F32 safetensors can report `ditPlan`. Half-open block ranges on the same card share its budget. Stage zero owns shared projections. Activation and transfer peaks remain unknown. |
| Wan | Match `--swap-model` or `videoSwapModel`. Plain paired weights need two host mappings and the larger GPU set. Include `--init-width`, `--init-height` and `--video-resolution` for I2V grid snapping. |
| FastFrames | Supply geometry and frames. S training checkpoints can defer cache location. For L CPU place refiner and decoder beside the generator. Count mapped and converted weights separately. |
| DA3 | Supply original dimensions and equal-sized view count as `--batch`. Small/Base allow up to eight views, Mono/Metric Large one. Metric requires focal length. |
| BiRefNet and SAM 3 | Match original size and `--vision-mode` for matting or removal. Match SAM 3 `--confidence` to HTTP `threshold`. Standalone SAM 3 needs CPU fallback. |
| DINO | `host.imageEmbedding` separates conversion, cache and input costs. Single-image CPU estimates do not cover 3D conditioning. |
| Hunyuan3D | `host.load` includes pending reservations in availability. Compare each phase separately. `host.mesh.fieldOnly` covers the scalar grid only. Part's `host.segmentation` excludes full extraction and labelling peaks. See [3D preflight](HOST_INTEGRATION.md#3d-preflight). |

### Restoration

SeedVR2 uses `--restore-device` and stages VAE and denoiser from host memory. Width and height specify
area. Preserve aspect and crop to multiples of 16. Only an omitted target may shrink automatically.
For video pass `--restore-width` and `--restore-height` separately. Verify untiled VAE fit before chaining.
Forced residency, hard limits, forced prefetch, explicit retention and splits lack guarantees here.

### Music and scores

`hartsy memory plan --modality music -m musicgen --backend cpu --duration 1 --cfg-scale 3 --json`
estimates a decoder minimum. Match `duration` and `cfgScale`. MusicGen and AudioGen need decoder KV per request.
Stable Audio Open Small decodes a full latent window before trimming. Text encoding and full workspaces remain
unpriced. Use explicit LM sharding for supported loaders such as YuE. Resumed bundles use fresh device settings.

### Live music

Preview Magenta RT3 with `--modality livemusic`. Use top-level memory for preview and `request.memory`
when opening `/v1/native/live-music/ws`. Sessions pin the runner and retain host history.
Style updates need CPU compute. Opening estimates cannot bound later frames.

### Speech synthesis

Use the same voice and text in preview and synthesis. Match `request.memory` on native routes or
`hartsy.memory` on `/v1/audio/speech`. Piper ONNX loads can overlap source and initializer copies.
For Kyutai supply `speechText` to price conditioning and caches. Pinned synthesizer and duplex sessions
must close before unload. Codec and queue peaks can remain unknown.

### Stem separation

Preview DeFormer with `--modality fx -m deformer:deformer_s --model-path ./deformer_s.safetensors`.
FP32 safetensors map, PyTorch weights copy. The known workspace spans four seconds.
Actual separation checks the recording and encoded stems separately.

### Batch transcription

Use `--modality transcribe -m whisper:tiny` with local files. The preview covers mappings, F32 copies
and one decoder window. Waveforms, alignment and forward workspace can still exceed it. Capped GPU runs
need telemetry and readable weights. Diarization and SheetSage2 lack full device inventories.

### Streaming CPU text from a checkpoint directory

```sh
hartsy memory plan --model-path ./GLM-5.4 "Hello" --backend cpu --text-streaming-budget 18GiB --max-tokens 8 --json
hartsy text --model-path ./GLM-5.4 "Hello" --backend cpu --text-streaming-budget 18GiB --max-tokens 8
```

Allow CPU execution, storage reads and ≥4 GiB free RAM headroom. Smaller limits still apply.
Count chat formatting and reply tokens against GLM-5.4 (512), Ling-3.3-flash (2,048) and streamed
Hy4 Flash (16,384). Cold storage can take minutes per token. Maxwell CPU checks one output row,
then rechecks cache growth, residuals and actual batch. Its full peak remains unknown.

Set `HartsyInference:TextStreamingBudget` at startup or use `EngineOptions.ForMemory(policy, "18GiB")`.
Requests cannot enable disabled directory loaders. Ordinary GGUF offload uses a different path.

### Server policy and requests

Set `HartsyInference.Memory` in appsettings.json at startup. Requests may restrict devices or permissions,
lower limits or raise reserves. For `POST /v1/native/memory/plan` and `POST /v1/native/text` use the same body.

```json
{
  "model": "./model.gguf",
  "request": {
    "messages": [{"role": "user", "content": "Describe the aurora"}],
    "maxTokens": 256,
    "memory": {"devices": ["cuda:1"], "multiGpu": "off", "ramLimit": "24GiB"}
  }
}
```

Use top-level `memory` for deployment and geometry previews, `request.memory` for native generation and
`hartsy.memory` for compatible chat, image and embedding routes. Decisions require CPU head computation.
Live MOSS-VL runs on one device. Pending reservations can yield retryable HTTP 503 before streaming.
A limit violation (400) requires a policy or workload change.

Inspect `GET /admin/memory/policy`, `/admin/memory/devices` and `/admin/memory/models`.
Loaded-model fields use snake case and include load-time forecasts.

## Routing requests across cards

Call `IInferenceEngine.MemoryEstimation.AssessAsync` with actual request geometry.
Use one engine per GPU for independent work or set `TextRequest.Device` on every generation and stream
to separate text from audio. Omission selects the engine card. Audio leases use that backend. Gate their
calls via `DeviceGate.Acquire(engine.ComputeBackend)`. Same-GPU engines serialize by default.

## Contracts and limits

- Layer splits pool weight capacity with transfers at contiguous boundaries. KV follows local layers.
  The last stage owns final norm, head and sampler. Ordinary staged LM decode excludes graphs,
  speculation, SSM/Mamba and Gemma-4 per-layer embeddings. Qwen4 has its own staged execution.
- Most diffusion splits use two stages. Qwen-Image supports more. Check graph, step cache and streaming
  exclusions. CFG needs replica headroom on both GPUs. Wan context parallelism needs two ranks without
  dual experts or step cache. Confirm execution rather than inferring it from accepted flags.
- Verify peer, NCCL or staged transport. PCIe results cannot predict NVLink. Repeated ordinals cannot
  establish physical multi-card coverage. Match numerical regimes across SM generations.

### Qwen4 (`qwen4exp`): the context a load reserves

K/V, indexer pages, waiting rows and recurrent state compete with hot experts on each stage.
Allow active state, four conversation marks and a temporary prefill/replacement copy on recurrent layers.
Each of ten full-attention layers needs 4,096 B/token for F32 KV, 640 B/token for indexer keys
and about 16 MiB waiting rows. Approximate totals before other costs follow.

| context | K/V | indexer | waiting rows | all 10 layers |
|---|---|---|---|---|
| 32,768 | 1,280 MiB | 200 MiB | 160 MiB | 1,640 MiB |
| 65,536 | 2,560 MiB | 400 MiB | 160 MiB | 3,120 MiB |
| 131,072 | 5,120 MiB | 800 MiB | 160 MiB | 6,080 MiB |

With a VRAM cap or positive reserve, size the rendered prompt, full output allowance and padding.
Recheck every stage before prefill. Unload and replan when constrained context is insufficient.
The vision tower lacks a hard GPU bound. Offloaded stages can run misses on CPU in bounded batches.

Otherwise `vram.textContextTokens` sets the initial context at construction. Zero estimates one token
per three prompt characters, up to 32,768 reply tokens, minimum 8,192 total. Matching prefixes can reuse
and grow a held conversation past the initial size. Check the per-stage log for growth or dropped reuse.
Extra room (4,096 tokens or a quarter prompt) can remain allocated. Without `PrefixCacheKey`, callers
sharing a tenant can observe prefix reuse through latency. Disable with `vram.textPrefixReuse=false`.

## Recorded evidence

August 2026, RTX 4090 + 3060 over PCIe without P2P. Historical figures only. The original local campaign
report and rerun script are absent from this checkout.

| Workload | Observed result |
|---|---|
| Qwen3-32B Q4_K_M | 11.8 tok/s split 16.7 + 10.2 GB. OOM on the 4090 alone. |
| Qwen-Image 20B FP8 | 13.4 + 6.2 GB. Same-device SSIM 1.0000 (>0.99). Matched `numerics.fp8Native=false` 0.9929 (>0.95). Default cross-SM ~0.18 is diagnostic only. Earlier 0.9734 withdrawn. |
| MiniMax-H3 FP8 | Same-device SSIM 1.0000, cross-device 0.9597 (>0.90). Warm 30.7 s split, 30.8 s single. |
| Chroma HD, Wan TI2V-5B TE, LTX-1 TE+VAE | Split vs baseline seconds 39.0/49.8, 32.7/43.7, 10.2/16.4. |
| Wan context parallel | Mechanism byte-exact. Real SSIM 0.9616 (>0.90). Small 35.7 vs 22.4 s. At 832×480×25, 249 vs 72 s. |
| Collectives | Exact AllReduce, 4.79 GB/s staged AllGather. |
| Oasis VAE overlap | 3.85 vs 5.20 s warm, SSIM 0.9999. |
| YuE stage 1 BF16 | 8.7 + 4.3 GB. Whisper checked lyrics. |
| mllama, Qwen2.5-VL | Exact text. mllama 10.6 vs 14.8 tok/s from per-token vision transfers. |
| SDXL CFG | SSIM 0.9984, denoise 2.6× slower. |
| Same-device split | Flux bit-exact over 262k values. Llama-3.2-1B exact tokens. |
