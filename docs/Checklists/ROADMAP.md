# Engineering roadmap

Keep shared work here. Check [model-specific gaps](MODEL_STATUS.md), [measurements](../../benchmarks/scoreboards/)
and [diagnostics](TROUBLESHOOTING.md) before picking up a report. Reproduce suspected defects first.

## 1. Multi-GPU / model sharding

- [ ] Extend [placement](../MULTI_GPU.md) coverage to NVLink/P2P and ≥3 physical GPUs.
  Exercise tensor-parallel threaded execution and per-device expert placement with real models.
- [ ] Evaluate >2 context ranks, NCCL exchange, Ulysses, CP×CFG, wider video support and disaggregated prefill.
- [ ] Soak same-GPU concurrency before changing defaults. Check `DeviceGate` across assembly load contexts
  and `LtGemmExecutor` teardown during another engine's graph capture.
- [ ] Account for final-stage LM head, audio eviction across shards, per-stage mllama vision caching,
  unused CosyVoice head uploads and GameCraft BF16 casting. Revisit cross-attention cache pins if sharing changes.

## 2. GPU kernel performance

- [ ] Refresh matched baselines on consumer, Ada, A100 and Hopper devices. Profile launches before
  extending fusion, graph capture, memory reuse or Winograd 3×3 convolution.
- [ ] Locate LongCat-Image's damped F16 overflow at sigma ≤0.85 (finite at ≥0.9) before moving
  no-pooled-vector presets off F32.
- [ ] Extend packed variable-length [attention](../ATTENTION_SUPPORT.md). Compare D256 softmax overlap
  against FA2 (4090, Ideogram 4, 18×4400², 122 vs 143 TFLOPS). Gate Hopper FA3/WGMMA and half paths.
- [ ] Add CPU [reference checks](../VERIFICATION.md#op-parity) across shuffle, rotary, qkvdecode,
  normmod, gating, guidance, point and neighborhood where fixtures only compare to their own backend.
- [ ] Profile GPU marching cubes and DINO fusion.

## 3. AMD / ROCm + cross-vendor (Vulkan) support

- [ ] Test real AMD and Intel devices, including RCCL on AMD. See [Vulkan runs](VULKAN_STATUS.md).
- [ ] Reproduce GPT-2 medium Q4_K_M's Vulkan crash. Isolate SDXL drift with matched attention
  and GEMM precision before setting a cross-device SSIM gate.
- [ ] Verify INT8 loading, quality and cache lifetime. Investigate reused activation buffers, empty
  dedicated blocks and retained casts under capture. Verify eager fallback on allocation failure.
- [ ] Use GPU timestamps and check profiling scopes before changing barriers, GEMM tiles, fused dequant,
  attention or epilogues. See [LLM measurements](../VULKAN_MOE_PLAN.md).
- [ ] Check remaining volumetric convolution, grid sampling, MSDA and audio coverage. Validate capture
  separately for SSM, CSM and MusicGen.

## 4. Quantization

- [ ] Validate native FP8 by family and GPU. Preserve W8A8 SSIM ≥0.95. Try grouped K, mixed layers
  or timestep calibration where SmoothQuant fell short.
- [ ] Check whether CPU dense/GGUF or small CUDA GGUF GEMV can receive `Fp8ScaleFactor` on damped
  weights with LoRA. Reproduce before treating the suspected 32–64× delta error as confirmed.
- [ ] Bisect Ideogram 4 INT8 F16 vs F32 per-step latents. Compare 4.6 edits against upstream at
  1024², seed 4201. The 512² horse and two-reference results do not settle this.
- [ ] Check missing low-memory GGUF loaders, IQ1/2/3 codecs, fused dequant/GEMV, quantized prefill
  and KV formats beyond F16.

## 5. LLM decode / serving throughput

- [ ] Validate opt-in `vram.continuousBatching` through Engine and HTTP with paged KV, cancellation
  and mixed traffic. Check scheduler eligibility under request-level memory admission.
- [ ] Profile remaining host synchronization in routing and sampling, FP16 projections, GEMV,
  recurrence and [draft selection](../SPECULATIVE_DECODING.md). Soak swaps and long contexts.
- [ ] For Qwen4, complete the [pod gates](QWEN4_POD_RUNBOOK.md), including four-prompt llama.cpp
  and HF comparisons, split and offloaded consumer runs. Measure two-card stage execution,
  first-image costs, MTP, Vulkan and unsupported LoRA behaviour.
- [ ] For [Unlimited-SVG](../Research/UNLIMITED_SVG_ARCHITECTURE.md), compare at 2048 px,
  exercise the 20-gram guard and token limit, F32, Vulkan and repeated 12 GB requests.
- [ ] Voice sessions need streaming recognition for partial transcripts and history that reflects
  speech actually heard before interruption.

## 6. Diffusion / acceleration

- [ ] Calibrate cache profiles and CFG late bands by family. SDXL/SD1.5 UNet caching stays deferred.
  Check F16 Sage, few-step accelerators, LoRA extraction, PAG/SAG and regional tags.
- [ ] Audit [variant resolution](../Agents/ENGINE_PATTERNS.md#model-variants) for SD3.5 Large-Turbo,
  Flux.1 Kontext/Fill/Depth/Canny, HiDream-Edit and LTX-Video 0.9.5/13B. Refuse unsupported variants.
- [ ] FLUX.2 Klein — compare 4B schedule, prompt padding and BatchNorm eps with diffusers.
  For Base 9B replay the cat-sign latent in both VAEs (seed 1, 50 steps, CFG 4, 1024²) to locate
  a light border. Check 9B edit strength, inpainting, regions, scheduling, tiles, variation and refiner.
- [ ] Run Qwen-Image-Edit v1 template and Auto mode. Check FLUX.3 Klein Vulkan, LoRA, boxes and
  inpainting on real weights. Time Ideogram 4.6 magic-prompt stages and evaluate encoder retention.
- [ ] Profile Wan TI2V-5B denoise launches (4090, 512×320×25, 20 steps, 6.6 s vs ComfyUI 4.5 s).
  Verify Wan 2.1 VAE reserve vs F32 peak and Wan 14B FP8 converted-weight retention beyond four blocks.
- [ ] Bernini-R — account for reference tokens in forecasts. Check A14B peak at 848×480 on 24 GB,
  block parity, motion-edit prompt and Swarm class. See [video](MODEL_STATUS_VIDEO.md).
- [ ] Keep H3 splat reconstruction on hold pending [camera pose validation](../Research/H3_IMAGE_TO_SPLAT.md#pose-check).
- [ ] Investigate the 1536² SDXL BF16 tiled encoder crash. For tiled decode colour drift, compare the
  same FLUX.2 Klein latent (768², mean gap 6.98 levels). Try full decode after freeing the denoiser,
  then share normalization and attention across tiles.
- [ ] Reconcile streaming reserve with Windows preload headroom. Test resident-weight upload counts.

## 7. Robotics models

- [ ] Define a target model and request/result contract before creating a modality.

## 8. SwarmUI extensions

- [ ] Check [recipe defaults](../Agents/ENGINE_PATTERNS.md#recipe-contract) on real weights and live Swarm.
  Audit ambiguous variants with different defaults, size snapping, ACE-Step variants and music,
  speech and transcription descriptors.
- [ ] Verify extension version compatibility. Check 3D, world, geometry, pose, matting, face,
  tracking and interpolation coverage beyond CLI/API. Separate Depth Pro 2 single-image from views and video.

## 9. CLI / API

- [ ] Audit endpoint and request stability, catalog hashes, T5/seq2seq reachability and per-provider audio unload.
  Check `ReferenceAudios` and `DrivingAudio` refusals on unsupported video recipes.
- [ ] Test decision-cache eviction across model changes. Check Nemotron packed layouts, scaling above
  16,384 tokens and native FP8 on SM 8.9+ before routing its projections there.

## 10. Release / production hardening

- [ ] Exercise shutdown, request limits, timeout and recovery under multi-hour cancellation, OOM and swap loads.
  Check metrics and readiness beyond [text deployment state](../../src/HartsyInference.API/Endpoints/HealthEndpoints.cs).
- [ ] Detect stale reads after activation sweeps and cached weights lost to `FreeAllDeviceMemory`.
  Test marker clearing on rewrite and pipeline re-upload after OOM. Gate stricter behaviour on a full GPU run.
- [ ] Complete mandatory [real-weight gates](../CODE_STYLE.md#testing) with missing assets treated as failure.

## 11. NuGet publication

- [ ] Test fresh consumers and package boundaries. Define promotion and API compatibility criteria.
  Keep symbols and SourceLink disabled while closed-alpha policy applies.

## 12. Cleanup follow-ups

- [ ] Detect tiled value heads in affected Qwen3.5/Clef GGUFs and untile or refuse.
  Check Qwen3-VL packed/BF16 tower memory and parity against F32. See [resize evidence](../Research/QWEN_VL_IMAGE_RESAMPLE.md).
- [ ] Audit operand dtypes in CUDA Conv3d/ConvTranspose2d bias and Vulkan Conv1d/Conv2dDepthwise.
  Compare exact and tanh GELU in SD1.5/SDXL.
- [ ] Review FP4 block scales before consolidating Lt GEMM, Vulkan parameter builders, Mix/Split
  contracts, CFG steps, interleaved RoPE and repeated CLI settings.
- [ ] Check ownership in `QwenImageVaeOps.FlattenGamma` and `WeightNormFusion.LoadFused`.
  Check consumers of Vocos padding/AdaNorm and VideoRequest model/format fields before API changes.
- [ ] Refresh analyzers and reproduce CS1570/CS1573 with `-p:GenerateDocumentationFile=true`.

## 13. Comfy-Org rollout shared infrastructure

Use the [rollout](COMFY_ORG_ROLLOUT.md) and existing [vision contracts](../Agents/ENGINE_PATTERNS.md#vision-contracts).

- [ ] Stable Audio 3 needs T5Gemma2. For Open Small check the 11 s RTX 3060 clips, seed 1,
  “128 BPM tech house drum loop” (`6e423351ccac8f55d3e1c2bc6e91ade6`) and “glass bottle breaking on a
  stone floor” (`e7fadff33c2ab026260d5504231d1082`). Align catalog, tests, status and evidence after review.
- [ ] Generalize control and model-patch loading for SD3.5, DiffSynth, USO, T2I-Adapter and H3 Fun.
  SD2.1/unCLIP/Lotus/SDPose need UNet variants, OpenCLIP-H, v-prediction and safe checkpoint parsing.
- [ ] Check Cosmos MiniTrainDIT, optional LLM adapter, T5-11B, Jina-CLIP-v2 and remaining DINOv3 consumers.
  Validate per-view vs cross-view attention with identical positions. Check BiRefNet Vulkan sampling
  and 16-bit MLP coverage.
- [ ] Investigate causal frame KV for Causal-Forcing and MatrixGame2. Gate append, eviction, positions,
  mask, timestep validity and isolation against uncached runs.
- [ ] Audit Comfy W4A8/W6A8 loading through W4A16/W6A16 and AWQ pre-scale folding.

## 14. Audio front ends

- [ ] Compare Cohere nano word times and torchaudio alignment. Check 2B CPU/Vulkan, Thai/Lao/Khmer
  windows, shared mel preprocessing and IndexTTS Conformer reuse.
- [ ] [Universal Brain](../Research/UNIVERSAL_BRAIN_ARCHITECTURE.md) — non-EEG tokenizers, EDF/FIF,
  electrode positions and upstream CUDA BF16 comparison.
- [ ] Recheck Chatterbox, IndexTTS-2 and separator conditioning on real weights after
  [resampler changes](../Research/KIM_VOCAL2_SEPARATOR.md). Prior filter measurements cover only resampling.
- [ ] For ACE Music and Magenta check the [audio gaps](MODEL_STATUS_AUDIO.md), shared midpoint/noise
  utilities and live music/duplex pacing.
