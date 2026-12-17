# Engineering roadmap

Cross-cutting open work only. Model-specific work belongs in [model status](MODEL_STATUS.md).
Implementation is not verification: recheck the named code path before starting an inherited item.
Measurements live in [scoreboards](../../benchmarks/scoreboards/); historical investigations are in git.

## 1. Multi-GPU / model sharding

Existing placement, layer/block sharding, CFG/context parallelism, tensor-parallel primitives, and
collectives are described in [MULTI_GPU.md](../MULTI_GPU.md). Remaining work:

- [ ] Tensor parallel: threaded driver and broader real-model/hardware verification; do not rebuild existing primitives.
- [ ] Expert parallel: on-device MoE routing and per-device expert placement. Topology contracts exist ([MOE_ARCHITECTURE](../MOE_ARCHITECTURE.md)); placement and execution are open.
- [ ] Context parallel: >2 ranks, NCCL exchange, Ulysses/head parallelism, CP×CFG composition, broader video families.
- [ ] Validate datacenter P2P/NVLink and ≥3 physical GPUs; same-device multi-rank tests do not establish that coverage.
- [ ] Disaggregated prefill/decode serving.
- [ ] Longer same-GPU concurrency soak before changing its opt-in default.
- [ ] `DeviceGate` does not serialize engines loaded in separate assembly load contexts (SwarmUI's image, audio and
  LLM extensions); `LtGemmExecutor` teardown still drains with `cuCtxSynchronize`, which fails during another
  engine's capture on the same GPU.
- [ ] Placement budgeting: charge lm_head bytes to the final stage; review audio eviction across all shard backends.
- [ ] Cache mllama vision features per stage instead of copying each token; avoid uploading CosyVoice's unused final head.
- [ ] GameCraft BF16-cast/cache policy validation when its checkpoint is available.
- [ ] CrossAttentionBlock cache pinning/teardown if components become shared or mid-loop activation eviction is introduced.

## 2. GPU kernel performance

Benchmark infrastructure already exists in [benchmarks](../../benchmarks/README.md).

- [ ] Refresh matched baselines across consumer, Ada, A100, and Hopper hardware.
- [ ] Flux-family presets without a pooled vector (LongCat-Image, Ovis-Image) run the F32 block loop because the damped F16 loop goes non-finite on the released LongCat weights at sigma 0.85 and below (finite at 0.9 and above, deterministic, about 1.6x faster per forward when it works); the overflowing tensor is not found ([TROUBLESHOOTING](TROUBLESHOOTING.md)).
- [ ] General/packed variable-length attention; audit existing attention paths before designing another kernel.
- [ ] `flash_attn_f16` at head dim 256 runs 122 TFLOPS on a 4090 (2.93 ms at Ideogram 4's 18×4400² shape) against
  FlashAttention-2's 143: every warp stalls through its softmax phase at once. Next rung is a warp ping-pong (FA3-style)
  or FA2's own hdim-256 forward compiled to PTX. Its template builds D=64/128 as well; measure one against cuDNN before
  instantiating and routing it.
- [ ] QKV/gate-up/norm/activation fusion where full-model profiling shows launch or bandwidth cost.
- [ ] Extend memory reuse and graph capture only on measured eligible paths; both mechanisms already exist.
- [ ] F16/BF16 coverage and Hopper FA3/WGMMA experiments with numerical gates.
- [ ] Winograd conv only if VAE/UNet 3×3 stride-1 convolution is a measured bottleneck.
- [ ] Backfill source for legacy handwritten PTX opportunistically; preserve intentional handwritten MMA kernels.
- [ ] GPU marching cubes and DINO fusion. Video-specific primitives belong in the video status checklist.
- [ ] CPU-referenced OpParity checks for `shuffle`, `rotary`, `qkvdecode`, `normmod`, `gating`, `guidance`, `point` and `neighborhood`. 128 of their 131
  cases compare a backend only with its own recorded run ([VERIFICATION.md](../VERIFICATION.md#op-parity-hartsy-opparity)), so they do not show that two backends agree.

## 3. AMD / ROCm + cross-vendor (Vulkan) support

- [ ] Real AMD/Intel validation; llvmpipe is useful for small-subgroup correctness, not hardware/performance proof.
- [ ] gpt2-medium Q4_K_M segfaults on Vulkan and runs on CUDA. Not the quantization: Qwen3-4B Q4_K_M is fine, so
  it is specific to the GPT-2 architecture. Per-model verdicts are in [VULKAN_STATUS.md](VULKAN_STATUS.md).
- [ ] SDXL's Vulkan output diverges from CUDA's from the same seed, and the gap grows with step count. The
  batched convolution, the batch-independence of GroupNorm/Silu/Linear/SDPA, `GuidedEulerStep` and TF32 are all
  ruled out; attention and the GEMM dtype path are untested. A cross-backend SSIM gate cannot be set until this
  is understood — for scale, toggling TF32 inside CUDA alone costs ~2% over 20 steps.
- [x] Subgroup-size pinning (to the device default; `sdpa_flash` passes no spec constants and is not pinned),
  descriptor-pool reuse waits on the timeline, and the int64/int16 shader features are enabled. im2col past
  2^31 elements is refused on the host rather than indexed in 64 bits.
- [x] Real-model Vulkan decode parity/throughput for the text-LLM step graph: five models equal `origin/main` over 128 greedy
  tokens and 1.17x to 2.4x faster ([VULKAN_MOE_PLAN.md](../VULKAN_MOE_PLAN.md), step 6). It is gated by
  `LlmGraphDecodeSupported`; `GraphDecodeSupported` itself stays off for the SSM, CSM and MusicGen paths, which have no Vulkan capture evidence.
- [ ] INT8 loading policy, end-to-end quality gate, cached quantized-weight lifetime, and shape-specific tuning.
  The opt-in Linear primitive already exists; that alone does not establish model support.
- [ ] Measure actual GPU time with VulkanGpuTimer before attributing full-model latency to a specific op.
  Host recording time and time collected at Sync are not interchangeable with GPU timestamps.
- [ ] Improve GEMM/attention throughput, fused dequant, epilogues, and tile selection where measured.
  Coopmat2 and partial-M support already exist. Do not restart the superseded engagement investigation.
- [ ] Review empty dedicated-block eviction for VRAM headroom; earlier claims that allocator cost explained
  the throughput gap were retracted. Profile missing EnterOp scopes before trusting an op breakdown.
- [ ] Verify reused-output CacheActivation ownership; historical diagnostic reported a replaced buffer leak.
- [ ] Graph capture: account for retained transient/cast buffers; measure a single-block benefit before
  building a reuse arena. Capture OOM with clean eager fallback is not itself a leak.
- [ ] Barrier scoping only after isolated measurement justifies it.
- [ ] Model-driven domain fill: volumetric conv, grid-sample/MSDA, and audio fused ops.
- [ ] RCCL collectives on AMD hardware.

References: [Vulkan scoreboard](../../benchmarks/scoreboards/VULKAN.md),
[Troubleshooting](TROUBLESHOOTING.md), [Vulkan research](../Research/VULKAN_OPTIMIZATION.md).

## 4. Quantization

- [ ] Broaden native FP8 end-to-end validation and document default policy per GPU/model; existing paths are built.
- [ ] W8A8: meet the existing end-to-end quality gate (SmoothQuant previously failed SSIM 0.95).
  Investigate grouped-K, mixed-precision layer selection, or timestep-aware calibration; do not weaken the gate.
- [ ] Ideogram 4.6 weak edits at 1024x1024 are unmeasured. At 512x512 the horse edit came out fully white in both our output and Ideogram's code (49.4 dB); the partly white horse with a dark mane, tail and lower legs was seen only at 1024x1024, seed 4201. At 512x512 both codes share the small lake and the missing mountains of the two-reference edit (45.4 dB). Run the 1024 case through both (about 40 minutes of the RTX 3060, under its own ticket).
- [ ] Ideogram 4.6's magic prompt loads the Qwen3-VL-8B for every image and takes the transformer off the device first. Keep it open between
  images where memory allows, under the same planner as `vram.keepModels`.
- [ ] Extend low-VRAM GGUF to unsupported formats/models; basic diffusion GGUF wiring already exists.
- [ ] The CPU Linear kernel applies `Tensor.Fp8ScaleFactor` to fp8 and int8 weights but not to dense or GGUF ones, and the
  fused CUDA GEMVs for GGUF weights (8 rows or fewer, F32 in and out) ignore it too. Only an F16 loop sets it on such a
  weight, and none is known to reach these routes. A LoRA beside a dense weight does follow the damp, so on the CPU such a layer's delta would be
  32 to 64 times too weak. Read from the code, not run.
- [ ] Ideogram 4 INT8 in F16 is still far from F32 after the damp fix (#1764): mean pixel difference 2.9 and 7.3 of 255 on two prompts, up to 243 on
  single pixels ([numbers](PARITY_VERIFICATION.md)). The cause is not bisected. Start with a per-step latent comparison of F16 against F32.
- [ ] Quantized KV beyond existing F16 storage; distinguish storage precision from paged-cache integration.
- [ ] MMQ-style quantized prefill and missing fused dequant/GEMV variants; several common variants already ship.
- [ ] IQ1/IQ2/IQ3 codec coverage: inspect the registry for the exact missing formats.

## 5. LLM decode / serving throughput

- [ ] On-device MoE routing and non-greedy sampling; remove per-token host synchronization on affected paths.
- [ ] FP16 activation coverage, projection fusion, and large-model GEMV tuning against measured bottlenecks.
- [ ] Integrate/validate continuous batching and paged KV through Engine/API. DynamicBatchScheduler and
  PagedKvCache exist in LLM, but TextService does not currently use the scheduler.
- [ ] Extend and measure existing speculative decoding; it is already exposed by TextService.
- [ ] Reproduce the inherited model-swap VRAM-leak report before assigning a cause; audit all placement backends.
- [x] Streaming lifetime: cancellation before worker startup, consumer abandonment and error completion
  (`TextStreamPump`, alpha.220). Buffering is unbounded by decision: the sink runs on the decode thread inside
  the slot lock and device gate, so a blocking writer would stall decode while holding the GPU.
- [ ] SSM recurrence profiling and long-context/quantized quality checks; per-architecture gaps are in LLM status.
- [ ] Qwen4-35B-A3B (`qwen4exp`) open items (figures in [MODEL_STATUS_LLM.md](MODEL_STATUS_LLM.md)): decode and prefill speed against llama.cpp on 2 x RTX 4090 (the decode bar is not met); the series' exact-knob logits are not byte-identical to the pre-series main (cause not isolated); a turn past the reserved context prefills in full without a log line; the host RAM held after an unload (fixed by #1799; the planned 10-cycle pod run and a two-card re-measure are open); the evidence is in [MODEL_STATUS_LLM.md](MODEL_STATUS_LLM.md) and
  [PARITY_VERIFICATION.md](PARITY_VERIFICATION.md): the llama.cpp comparison re-run on the series head with all four prompts, and the
  Hugging Face comparison (the runbook's `hf-reference`); the `split` and `offload` stages and the CLI and API stages as one gated pod
  run; speed on a split and under expert offload on the 4090 + 3060 pair and on consumer cards; first-image latency and VRAM with the lazy tower; the 4090 + 3060
  pair for the stage pipeline; MTP and speculative decoding, Vulkan, LoRA (refused by name).
- [ ] Unlimited-SVG (`unlimited-svg`) open items ([Unlimited-SVG](../Research/UNLIMITED_SVG_ARCHITECTURE.md)): speed against upstream on a
  card where upstream's 2048 px attention fits, a repeated-20-gram guard (upstream's `no_repeat_ngram_size=20`), the released decoder in
  F32, Vulkan end to end, repeated requests on 12 GB, and a reply that reaches the token limit.
- [ ] Voice session (`HartsyInference.Voice`) follow-ups: partial transcripts need a streaming recognizer
  (`PartialTranscripts` is rejected until then); after a barge-in the history keeps the generated text rather than
  what the caller heard.
- [x] KV reuse across turns (`perf/llm-voice-prefix-reuse`, #217): opt-in prefix-KV reuse in
  `TextGenerationPipeline`/`TextService` (`TextRequest.PrefixCacheKey`, `RetainedSequence`/`RetainedSequenceStore`),
  wired into the voice session per call plus a call-start priming request. 4090 VRAM also addressed
  (`TextRequest.CacheWeightCasts`, `TextRequest.PreloadRedundantWeightSplits`, `ITextService.TrimMemoryPool`) —
  the ≤ 6 GB target is met. Since #234 the retained KV is bounded for shared GPUs: shrunk to the conversation's
  length plus `vram.prefixCacheHeadroomTokens`, grown by device copy, hard-capped by `vram.prefixCacheMaxBytes`.
  Measurements in PRs #217 and #234.
- [x] Phone voice host and gateway (formerly `HartsyInference.VoiceHost`/`.PhoneGateway`/`.PhoneLink`, built
  from this engine through alpha.238): moved to a separate app,
  [HartsyPhone](https://github.com/HartsyAI/HartsyPhone); its own roadmap and follow-ups live there now.

## 6. Diffusion / acceleration

- [ ] Calibrate step-cache profiles per remaining family, including late-window limits; generic thresholds
  can silently collapse output. Preserve already verified per-model profiles.
- [ ] SDXL/SD1.5 UNet step-cache design remains deferred unless requested; extend CFG late-band work where useful.
- [ ] F16 input/output Sage attention and loadable few-step accelerators, subject to quality gates.
- [ ] LoRA extraction/checkpoint-diff utility.
- [ ] PAG/SAG attention hooks and per-pipeline regional-tag handling.
- [ ] Declare variant catalogs (`ENGINE_PATTERNS.md#model-variants`) for the families still ignoring theirs: SD3.5
  Large-Turbo gets its own defaults. Flux.1 Kontext/Fill/Depth/Canny and HiDream-Edit get an explicit refusal until
  those paths exist. LTX-Video 0.9.5/13B still mixes its key probe with a filename check.
- [ ] FLUX.2 Klein 9B runs the reference-edit pipeline (`Flux2EditPipeline`), which streams its blocks but has no strength-based
  image-to-image or inpaint, so both are refused. Add them there (a noised start and the packed-mask blend, both already in
  `Flux2Pipeline`), then regions, prompt scheduling, seamless tiling, variation seed and the refiner.
- [ ] Trace the one-pixel light frame on one FLUX.2 Klein Base 9B picture (cat-sign prompt, seed 1, 50 steps, CFG 4, 1024²): the outermost row
  and column on all four sides are 20 to 60 grey levels lighter than the next. The base portrait (28 steps) and the distilled pictures have none.
  Decode the same final latent through diffusers' VAE: a frame there too means the model drew it, otherwise the fault is in our decode.
- [ ] A/B FLUX.2 Klein 4B on diffusers' schedule, prompt-padding mask and BatchNorm eps. It still runs the plain `Flux2Pipeline`, which
  differs in all three ([parity row](PARITY_VERIFICATION.md#image-diffusion--see-model_status_imagemd-for-build-detail)); FLUX.2 Dev shares the first and third.
- [ ] Real-weight check of Qwen-Image-Edit v1 through its own template, and of the Auto-mode edit path.
- [ ] Wan 2.2 TI2V-5B to ComfyUI parity (warm 6.6 s vs 4.5 s at 512×320, 25 f, 20 steps on a 4090). The gap is the
  denoise: GEMMs already run near the card's F16 rate, and ~1.5 s per generation is per-op glue across ~330 ops per
  block forward. `WanVideoTransformer` has no step-graph capture yet; that is the next rung.
- [ ] Bernini-R: the live memory peak of the A14B pair at 848x480 on 24 GB (it fills the card and retries allocations), a block comparison of the released pair,
  a SwarmUI class, and the reference's motion-edit sentence ([status](MODEL_STATUS_VIDEO.md#bernini-r)).
- [ ] Bernini-R's memory estimate (`BerniniRecipe.DescribeMemory`) counts the target's tokens only, because the planner's request carries no
  reference media. A video edit about doubles them. The denoise loop reserves for the real count, so only the planner's own choices are low.
- [ ] Plain Wan 2.1 decodes its VAE in F32, which takes 11.0 GB at 848x480 and spills on a 12 GB card, and
  `WanVideoPipeline.WanDecodeReserveBytes` expects 5.0 GB. Bernini-R already decodes in BF16 (`Wan21VaeDecoder` `computeDtype`).
- [ ] H3-Image-to-Splat past ring 1: the orbit preset (`hartsy video --preset h3-splat-orbit`) runs, but the VGGT-1B
  camera solve, a splat rasteriser, 3DGS training, guided rings 2 to 4 and the Stage 2 polish are not ported
  ([H3_IMAGE_TO_SPLAT.md](../Research/H3_IMAGE_TO_SPLAT.md)). On hold: the DA3 camera-pose check failed on 2026-12-09
  ([plan and result](../Research/H3_SPLAT_HALF_PLAN.md)).
- [ ] Pixel-space tiled VAE encode: reproduce the documented BF16 CUDA crash at 1536² SDXL img2img.
  VaeTiledEncoder exists but production wiring was reverted; a source-only dtype fix is not a working feature.
- [ ] One VRAM reserve for a streamed model on Windows: `BlockStreamingScope` plans with the model's own activation reserve, and the CUDA preload
  separately keeps `vram.preloadHeadroomMb` (2 GB) free. Where the first is smaller, weights the plan calls resident stay on the host and
  upload per operation (FLUX.3 Klein BF16 on a 12 GB RTX 3060, 2026-12-10: 8 to 15 s a step for an edit; BFL's Python takes 7.3 s).
- [ ] FLUX.3 Klein on real weights: Vulkan, LoRA, layout boxes and inpainting have not run.
- [ ] Ideogram 4.6 magic prompt: its stages (encoder load, prefill, decode) are not logged; on a 12 GB RTX 3060 a 512x512 edit with the magic prompt took 854 s, of which the image part was 468 s.
- [ ] Wan 14B fp8 on a 12 GB RTX 3060 (848x480, 81 frames, synthetic weights, #1798): after one forward of 4 blocks the converted fp8 weights keep 1,412 MiB on the card, growing with each converted block, while the activations (5,478 MiB) stay within the 6,753 MiB reserve. The cache, not the activations, crowds the card. The full 40-block model was not measured.
- [ ] Tiled VAE decoding shifts the colours. FLUX.2 Klein 4B at 768², RTX 3060, 2026-12-10: the same latent decoded whole and in tiles
  (`vram.vaeFullres` true and false) differs by 6.98 levels on average, mean RGB 104.3/164.4/133.3 against 110.6/164.0/127.9. `VaeDecoder` picks
  by free memory, so a loaded model can change colour from one run to the next: the third of three identical requests did. GroupNorm and
  the mid-block attention see one tile instead of the picture. First step: free a kept denoiser and decode whole when that makes room. Then, for pictures
  that cannot be decoded whole, share the GroupNorm statistics and the attention between tiles.

TensorRT support requires a separate architecture decision: it is not an approved pure-C# inference implementation.
Model-specific SDXL refiner/segment gaps belong in [image status](MODEL_STATUS_IMAGE.md).

## 7. Robotics models

- [ ] Scope a target model and request/result contract before creating a new modality package or checklist.

## 8. SwarmUI extensions

- [ ] Recipe defaults on real weights: the GPU passes and live SwarmUI checks in
  [RECIPE_DEFAULTS_GPU_HANDOFF.md](../Research/RECIPE_DEFAULTS_GPU_HANDOFF.md).
- [ ] Recipe contract follow-ups ([RECIPE_CONTRACT.md](../Research/RECIPE_CONTRACT.md#open)): make variant
  resolution refuse an unresolved variant and a filename guess where variants differ in defaults (today both fall
  back), snap image sizes in planning, a structural ACE-Step variant catalog, music descriptors on
  `IInferenceEngine.Recipes`, speech and transcription recipes.

- [ ] 3D and world-model UI extensions, thin over Engine.
- [ ] Swarm surfaces for vision outputs (geometry, pose, matting, face, tracking) and frame
  interpolation. These were deferred on 2026-11-01: the [Comfy-Org rollout](COMFY_ORG_ROLLOUT.md) ships them through
  CLI and HTTP API first. Metric depth is the one exception (2026-12-03): the extension's `HartsyInferenceMetricDepth`
  route runs Depth Pro 2 on one image (extension PR #63); multi-view and video depth stay CLI and API.
- [ ] Validate package/extension compatibility for newly exposed features; H3 gates live in video status.

## 9. CLI / API

- [ ] VideoAudioReference/VideoAudioInput capability bits and rejection on unsupported recipes.
- [ ] HTTP API reference and stability review against actual endpoint/request types.
- [ ] T5/seq2seq generation in TextService; implementation inside a model is not catalog/CLI reachability.
- [ ] Audit catalog assets, hashes, and real consumer-path coverage against per-model evidence; avoid stale entry counts.
- [ ] Per-provider audio unload endpoint.
- [ ] Typed decisions (`POST /v1/systemone`, Clef and Nemotron 3.5 Decision): take `DeviceGate` and evict a cached decision model when another model loads (`DecisionService` keeps its own cache and has neither).
- [ ] Nemotron Decision: the packed layouts (`state_sees_no_questions`, `state_sees_all_questions`), reads past 16,384 tokens (`llama_4_scaling_beta`), and a measured native-FP8 run on SM 8.9+ (its 99 FP8 projections are kept off that route until then).

## 10. Release / production hardening

- [ ] Graceful shutdown/draining and per-request timeout/size policy across modalities. Native video already
  has MaxVideoRequestBodyBytes; fast/long queues and per-caller rate limiting already exist.
- [ ] /metrics and multi-hour soak: memory plateaus, cancellations, OOM recovery, repeated model swaps.
- [ ] Model-level readiness: /ready currently checks BackendDescription, not loaded-model worker health.
- [ ] Verify decode faults and native-process recovery under load through the real Engine/API path.
- [ ] `FreeActivations` drops device buffers without a read-back, so a tensor whose only copy was there later reads as zeros or stale host
  bytes, silently (Iris-Z, FLUX.3 edits, regional prompts and Wan S2V, December 2026). Leave a "swept" marker in the tensor's device
  binding instead: the next op that writes the tensor clears it; a host read or a re-upload reports the tensor and the sweep. A knob throws in
  tests and debug builds and logs once in release; throwing becomes the default after a clean full GPU run. The same gap exists one level up:
  nothing tells a cached pipeline that `FreeAllDeviceMemory` swept its weights, so after an out-of-memory failure it may skip its upload.
- [ ] Complete applicable real-weight release gates; use missing-weight-fails campaigns when claiming completion.

## 11. NuGet publication

Publication already exists in publish-nuget.yml. Directory.Build.props owns version/metadata.

- [ ] Fresh-consumer build/pack and dependency-boundary verification before stable release.
- [ ] Alpha→beta→stable criteria and public API compatibility policy.
- [ ] Symbols/SourceLink only when the current closed-alpha policy changes; they are intentionally disabled.

Dedicated CPU/GPU CI was removed by project decision; do not recreate it as routine checklist cleanup.

## 12. Cleanup follow-ups

- [ ] Plain `qwen35` / `qwen35moe` GGUFs whose value heads may be stored tiled (converter-version dependent, 9B-class and Clef): decide the detection signal, then un-tile at load or refuse. Until then the output is suspected wrong for those files (TROUBLESHOOTING).
- [ ] Qwen3.5-VL image input squashes every image to the tower's fixed 768x768 (`VlmImagePreprocessor`) where transformers uses `smart_resize`; the M-RoPE grid is already read from the encoded pixels, so only the preprocessor needs an aspect-ratio path. A non-Qwen3-VL mmproj on the SSM backbone is refused at load (text-only).
- [ ] `Qwen3VlEncoder` widens every mmproj tensor to F32 on load (`LoadDequantized`), so the 614 MB Q8_0 Qwen4 tower takes about 1.7 GB of weights on the device it encodes on. No existing owner runs this encoder on packed or BF16 weights; reading them packed (the CUDA quantized GEMM the trunk uses) would cut that, and needs a parity check against the F32 tower.
- [ ] Re-run analyzer diagnostics before acting on the historical snapshot; judge config/API mirrors individually.
- [ ] LtGemmExecutor consolidation only after Fp4 block-scale attributes are supported.
- [ ] GPU convolutions that read an operand without checking its dtype, as the CPU kernels did before #1768: the bias in CUDA
  `Conv3d` and `ConvTranspose2d`; every operand in Vulkan `Conv1d`; input, weight and bias in Vulkan `Conv2dDepthwise`. Read in the source, not run.
- [ ] The SD 1.5 and SDXL UNet runs the tanh GELU where diffusers runs the exact one. On one SD 1.5 forward it is 3.0e-4 relative RMS.
- [ ] Vulkan spec/push-constant builders only if parameterization improves the actual differing contracts.
- [ ] QwenImageVaeOps.FlattenGamma: clarify borrowed-vs-owned return behavior across dtypes.
- [ ] VocosConfig.AdaNormNumEmbeddings/Padding: unused options must not imply supported behavior.
- [ ] WeightNormFusion.LoadFused: remove or deterministically dispose redundant outer F32 conversions.
- [ ] Review remaining MixContract/SplitContract, CFG-step, and interleaved-RoPE duplication with numerical gates.
- [ ] CLI repeated settings/runner helpers only where behavior actually matches.
- [ ] VideoRequest.VideoModel/VideoFormat: check extension consumers before altering public DTOs.
- [ ] XML doc generation: `dotnet build -p:GenerateDocumentationFile=true` fails repo-wide (CS1570 in `EngineKnobs.Numerics.cs` and others, CS1573 across several attention files). The repo does not generate docs, so this is not a build break; fix the comments, then consider enabling it.

## 13. Comfy-Org rollout shared infrastructure

These are the shared blocks the [Comfy-Org rollout](COMFY_ORG_ROLLOUT.md) needs before its consumers. Each one lands
with its first consumer and is removed here once it ships.

- [ ] Vision contracts. All of these are additive:
  - a `VisionBatchRequest` for multi-view input, and for frames with timestamps or fps;
  - new `VisionMode` values with per-mode validation;
  - structured `VisionResult` outputs: depth kind, point map, normals, camera, poses, faces, intrinsic maps, tracks;
  - bounded per-frame streaming with cancellation and cleanup;
  - the OpenCV camera convention;
  - `.npy`/JSON for the CLI and base64 arrays for the API.
- [x] Layered image output: `ImageFeatures.LayeredOutput` plus a nullable `ImageResult.Layers` (Qwen-Image-Layered, #1677 and #1681; run status in `MODEL_STATUS_IMAGE.md`).
  - Layers run back to front with straight alpha; `Rgb`/`Alpha` stay the composite.
  - Resize and crop apply to every layer.
  - Background removal, refiner, recomposite and crop-to-mask are refused.
- [x] A ByT5-small text preset and a byte tokenizer: Hunyuan-Image-2.1 glyphs (`infra/byt5`; real-weight check
  pending). Hunyuan-Video-1.5 reuses them in P8.
- [x] A Stable Audio CFG path, a v-prediction EDM sampler and the `seconds_start` timing token: Open 1.0 (#1743, `MODEL_STATUS_AUDIO.md`).
- [ ] Stable Audio 3 on the same owners, with its T5Gemma2 conditioner.
- [ ] Stable Audio Open Small: the listening check after the 2026-12-10 prompt fix (#1769). To judge, `stableaudio` at its defaults on
  an RTX 3060, 11 s, seed 1: "128 BPM tech house drum loop" (md5 `6e423351ccac8f55d3e1c2bc6e91ade6`) and "glass bottle breaking on a
  stone floor" (`e7fadff33c2ab026260d5504231d1082`). On approval, `MODEL_STATUS_AUDIO.md`, `PARITY_VERIFICATION.md`, the catalog status
  and `StableAudioCatalogTests` move together.
- [ ] A generalized `ControlNetBaseModel`/`DetectMode` (the extension mirror included) and a ComfyUI `model_patches`
  loader: SD3.5 ControlNet, DiffSynth, USO, T2I-Adapter, MiniMax-H3 Fun ControlNet.
- [ ] An SD2 path: SD2.1, unCLIP, Lotus and SDPose.
  - `UNetConfig` presets for 768-v, 512 and 512-inpaint.
  - An OpenCLIP-H text preset.
  - v-prediction in the SD pipelines.
  - `.ckpt` loading through the safe-pickle parser.
- [ ] Generalize `AnimaConfig`/`AnimaTransformer` into a Cosmos MiniTrainDIT with an optional `llm_adapter`, a T5-11B
  path and 14B: Cosmos-Predict2 and Anima-LLLite.
- [x] `IBackend.GridSample2D` (bilinear; zeros/border padding; align_corners or pixel positions), with host and CUDA paths. First
  consumer: BiRefNet's deformable convolution. Planned consumers: RIFE, FILM, RAFT/void-model and the Hunyuan3D-2.1 paint stage.
- [x] BiRefNet on CUDA close to PyTorch's speed: the Swin window moves, the deformable sampling and every bilinear resize are device ops (#1759;
  it took 18 to 20 s an image before). Still open: `GridSample2D` and the bilinear resize on the device in Vulkan, which runs both on the host (12 to 22 s for v1, 7 to 12 s for v2, depending on the host's load), and a 16-bit MLP path for BiRefNet-v2's backbone, which upstream's bf16 autocast has.
- [ ] ViT 2D RoPE, QK-norm and view-grouped alternating attention, consumed by Depth-Anything-3 and DINOv3.
  - DINOv3 ViT-L/16 patch RoPE is in `Vision/Dinov3` (a 448 px encoder with real-weight parity). Still open: QK-norm,
    view-grouped attention and Depth-Anything-3.
  - "Local" means per view and "global" means across views; neither is spatial windowing.
  - Tests: a reshape-equivalence test with identical positions, and a test of the real paths against the official code.
- [ ] A causal frame KV cache for Causal-Forcing (MatrixGame2 after it). This starts as an investigation, because
  `ReferenceKvCache` holds a fixed prepass reference.
  - Settle append/eviction, positions across chunks, masks, timestep validity and request isolation.
  - Gate it on cached-vs-uncached parity.
- [ ] A Jina-CLIP-v2 tower (XLM-R with RoPE, 250k Unigram tokenizer) for NewBie.
- [ ] DINOv3 on the ViT RoPE block: TRELLIS.2, Pixal3D and sam-3d-body (Idol's ViT-H+ is done).
- [ ] Comfy `comfy_quant` w4a8/w6a8 as W4A16/W6A16 first, plus AWQ `pre_quant_scale` folding: Qwen3.8-27B, the
  Ming-Image text encoder, MiniMax-H3.
- [x] A BailingMoeV2 safetensors config factory for `GenericTransformer` + `MoeFeedForward` (the Ming-Image text
  encoder).

### ACE Music V1 Flash: left out of the first version (`MODEL_STATUS_AUDIO.md`)

- [ ] Covers, and a given or edited ABC score. The engine refuses both by name.
- [ ] LoRAs, refused by name.
- [ ] Streaming playback while the song is made.
- [ ] The drafter (speculative decoding) that speeds up the language model.
- [ ] Vulkan: an attention kernel for heads of 256. The tiny models are correct there, but a song is not usable.
- [ ] General names for the midpoint solver, the Threefry noise and the pinned-tensor holder that YuE2 and this model share.
- Cleanup of generated music: parked, see #1836.

### Magenta RealTime 3: left out of the first version (`MODEL_STATUS_AUDIO.md`)

- [ ] Audio input: the SpectroStream encoder and MusicCoCa's audio tower (`music_encoder.tflite`), for audio style prompts, prefill from a
  recording and playing along.
- [ ] Real time on a 12 GB card: a BF16 depthformer file (made ahead with the existing repacker and published; needs the user's yes), and
  fewer kernel launches per frame. The F32 checkpoint takes 84.4 ms per 40 ms frame on an RTX 3060.
- [ ] Vulkan, the 4090 and a listening check.
- [ ] One pacer for the live music and duplex speech WebSocket routes.

## 14. Audio front ends

- [ ] Cohere Transcribe 2 follow-ups: compare the nano's word times with upstream's nano output; run the 2B stages on CPU and on Vulkan; Thai/Lao/Khmer windows;
  the aligner against real torchaudio; move pre-emphasis, dither and per-bin standardisation into the shared mel config; put IndexTts on the shared `ConformerLayer`.

- [ ] Universal Brain ([note](../Research/UNIVERSAL_BRAIN_ARCHITECTURE.md)): the MEG, iEEG, fMRI and fNIRS tokenizers, EDF and FIF readers, an electrode-name to position table, and a comparison with upstream's CUDA BF16 flash attention. EEG runs; the rest is refused by name.
- [ ] Re-run Chatterbox and IndexTTS-2 reference-conditioning parity on real weights. Their recorded `soxr_hq` stand-in figures ([PARITY_VERIFICATION](PARITY_VERIFICATION.md))
  predate the 2026-11-26 filter, which was measured at the resampler only ([KIM_VOCAL2_SEPARATOR](../Research/KIM_VOCAL2_SEPARATOR.md)). The parity tests and dump
  scripts they cite are no longer in the tree. `AudioClipCodec.DecodeStereoSoxrHq`, the separator's input resampling from any source rate, uses the same filter and
  was likewise measured at the resampler only.
