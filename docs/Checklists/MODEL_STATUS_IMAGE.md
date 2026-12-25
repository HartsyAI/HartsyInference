# Image Models — status

Concise status for every image-generation (diffusion / DiT T2I) model. Open work is in the
[Remaining work](#remaining-work) section below; bring-up debugging notes live in
[TROUBLESHOOTING.md](TROUBLESHOOTING.md). Parity evidence lives in
[PARITY_VERIFICATION.md](PARITY_VERIFICATION.md). Legend is defined in [MODEL_STATUS.md](MODEL_STATUS.md).

## Current performance vs ComfyUI

Canonical scoreboard (all models, both GPUs, dates and sources): **[`benchmarks/scoreboards/IMAGE.md`](../../benchmarks/scoreboards/IMAGE.md)**.

## Step-cache opt-in (2026-07-23, H1.5 — RTX 4090)

Additive to the baselines above — **not** a replacement, and the ComfyUI comparison table is
unaffected (default is OFF; this is an internal accelerator, opt-in only). Per-model calibrated
First-Block-Cache profile behind `vram.stepCache` — the knob resolves each model's own
calibrated threshold/gate (raw / polynomial-rescaled / late-window, picked per model from its
drift-signature calibration; mechanics in
[ROADMAP.md §H1](ROADMAP.md)). SSIM is vs the uncached baseline image at
the shipped gate point; acceptance bar is SSIM ≥ 0.95 + eyeball. Swarm/production end-to-end
verification (via `/API/GenerateText2Image`, engine `2.0.0-alpha.2` (packed as alpha.64 during the pass, renumbered same-day)) covered
Krea2-Turbo, Ideogram 4, Flux.2 Dev, and Z-Image-Turbo (Qwen-Image was NOT included in that pass — its
numbers below are standalone-harness only); standalone warm A/B measurements are the primary numbers
below. The dated per-model write-ups these numbers were originally measured in have since been retired
(consolidated here and in the scoreboard above).

| Model | Baseline warm | Cached warm | Speedup | SSIM @ gate |
|---|---:|---:|---:|---:|
| Flux.2 Dev (50 st) | 97.5 s | **39.1 s** | **2.49×** | 0.958 |
| Ideogram 4 (20 st) | 19.5 s | **14.1 s** | **1.39×** | 0.953 |
| Qwen-Image (20 st) | 40.2 s | **33.0 s** | **1.20×** | 0.950 |
| Krea2-Turbo (8 st) | 4.43 s | **3.91 s** | 1.13× | 0.974 |
| Z-Image-Turbo (8 st) | 2.74 s | — **NEGATIVE** | — | — |

Z-Image-Turbo: no calibrated profile ships — residual-drift floor (0.44–0.51) is too high for any
quality-safe reuse at this model's 8-step schedule, so `vram.stepCache` resolves to a harmless
0-reuse no-op.

Fleet standings at each model's shipped gate (all opt-in, all SSIM≥0.95 + eyeball-verified): **Flux.2
Dev 2.49× / Ideogram 4 1.39× / Qwen-Image 1.20× / Krea2-Turbo 1.13× / Z-Image-Turbo negative** — wins
scale with schedule length and drift-valley depth; short distilled schedules have little left to skip
(Wan is separately negative for per-seed identity — see `ROADMAP.md` §H1.5).

## Verified end-to-end (✅)

These produce clean visual output on real weights, confirmed end-to-end. Rows marked 🔧 in this table are catalog validation pending (SUPPORTED_MODELS.md), and the catalog word governs.

| Model | Status | Notes |
|---|---|---|
| **SD 1.5** | ✅ | Clean astronaut-on-horse output. **CLI catalog-path verified 2026-07-21**: `hartsy image -m sd15` (Comfy-Org/stable-diffusion-v1-5-archive fp16 single-file), `CliDrivable=true`. |
| **SDXL** | ✅ | Clean 1024×1024. Perf round 1 2026-07-09 (`alpha.44.24-local`): warm 1024²/20 steps **3.69s vs ComfyUI 3.7s (TIED)** — THE find was `Tensor.Reshape`/`.To()` on GPU activations forcing D2H sync + H2D re-upload (~457 multi-MB misses/step across the attention stack + skip clones); fixed by passing un-reshaped tensors to dim-explicit ops, allocating outputs in final shape, and device skip clones. ([details](#sdxl)) |
| **SD3.5 Medium** | ✅ | Clean photorealistic output; 5 pipeline bugs fixed (PHASE_3_DEVIATIONS #31-35). **CLI catalog-path verified 2026-07-21**: `hartsy image -m sd3` (Comfy-Org/stable-diffusion-3.5-fp8, all-in-one bundle), `CliDrivable=true`. |
| **Flux Dev / Schnell / Krea** | ✅ | Photoreal across all three. ([details](#flux-dev--schnell--krea)) |
| **Z-Image Turbo / Base** | ✅ | Clean photoreal; 8 plumbing bugs fixed (PHASE_3_DEVIATIONS #25-30). **CLI catalog-path verified 2026-07-21**: `hartsy image -m zimage` (mcmonkey/swarm-models FP8Mix repack), `CliDrivable=true`. **Variant detection 2026-08-11**: Base vs Turbo is resolved from a filename token; the official Base single-file (`Comfy-Org/z_image` → `z_image_bf16.safetensors`) carries NO token and is positively matched via its bare family name — previously it fell through to Turbo's F16 policy, which overflows Base's >83k V range into Inf (silent black/garbage image). Ambiguous names default to the safe Base policy (F32 attention, shift 6) with a warning; only an explicit `turbo` token selects the F16 fast path. Both variants re-verified with real 1024² generations (Base 50st/cfg5 from the official bare-name file, Turbo 8st/cfg1 from the sha256-pinned FP8Mix). **INT8** (`z_image_turbo_int8_convrot.safetensors`, RTX 3060, CUDA, 2026-12-10): with the default F16 loop every latent value was NaN from the first step and the black frame was refused, because the INT8 routes ignored the F16 damp factor. Fixed in #1764: 512x512, 8 steps, seed 42, the F16 latent is 2.2e-3 relative RMS from the F32 loop at the first step and 1.0e-1 at the last, and the image is good. With a random LoRA-shaped delta it is 1.8e-3 and 7.2e-2 (delta beside the weights) or 2.9e-3 and 6.2e-2 (merged). No real LoRA file was run. |
| **Flux.2 Klein 4B** | 🔧 (catalog: validation pending) | Clean astronaut. ([details](#flux2-klein-4b)) |
| **Flux.2 Klein 9B** (distilled, and the undistilled Base 9B; FLUX Non-Commercial) | 🔧 CUDA (catalog: validation pending) | `flux2-klein-9b` (8 steps, CFG 1) and `flux2-klein-base-9b` (50 steps, true CFG 4). 1024² text-to-image on both and a one-photo edit on the distilled build, RTX 3060 12 GB with the DiT block-streamed, 2026-12-10. Real-weight layer diff against diffusers ([parity](PARITY_VERIFICATION.md#image-diffusion--see-model_status_imagemd-for-build-detail)). Not for commercial hosting. Fewer features than Klein 4B. ([details](#flux2-klein-9b)) |
| **FLUX.3 Klein** (5.6B, distilled and Base; FLUX Kommunity License) | 🔧 CUDA (catalog: validation pending) | `flux3` (16 steps, CFG 1) and `flux3-klein-base` (25 steps, CFG 3.5). 1024² text-to-image on both and one- and two-reference edits, RTX 3060 12 GB, 2026-12-10. The int8 file fits whole; the BF16 one fits for text-to-image and streams 13 of 43 blocks for an edit. On an RTX 4090 everything is resident and a step takes 0.27 to 1.4 s ([timings](../Research/FLUX3_KLEIN_ARCHITECTURE.md#real-weights-2026-12-10)). The distilled DiT matches BFL's own code on real weights ([parity](PARITY_VERIFICATION.md#image-diffusion--see-model_status_imagemd-for-build-detail)). Not run on real weights: LoRA, layout boxes, inpainting, Vulkan, the nvfp4 files, and Base against BFL's code. ([details](#flux3-klein)) |
| **AuraFlow v0.3** | ✅ | Pictures checked by eye @1024 (`calcuis/aura` fp8); conditioning compared with diffusers on the CPU (2026-12-16); full DiT never compared, two block-norm differences open. ([details](#auraflow-v03)) |
| **Qwen-Image** (20B MMDiT) | ✅ | Clean photoreal astronaut-on-horse @1024 (Q4_K GGUF + Qwen2.5-VL fp8 TE). ([details](#qwen-image)) |
| **Qwen-Image 2.1** (7B single-stream DiT) | ✅ | Clean on-prompt apple @512 text-to-image (bf16 DiT + Qwen3-VL-8B bf16 TE + RGBA VAE). Reference-image editing and LoRA not wired. ([details](#qwen-image-21)) |
| **Qwen-Image 2.1 Turbo** (7B, 8-step distilled) | 🔧 | Built from Comfy-Org's single fused file `diffusion_models/qwen_image_2.1_turbo_bf16.safetensors` (Qwen's diffusers release is two shards and is no longer the catalog source). Fixed 8-step sigma schedule, CFG pinned to 1. Not yet run on a GPU. ([details](#qwen-image-21-turbo)) |
| **Qwen-Image-Layered** (20B MMDiT, image to RGBA layers; Apache-2.0) | 🔧 | Variant `layered` of the Qwen-Image recipe (`-m qwen-image` on the Comfy-Org `qwen_image_layered_fp8mixed.safetensors`, proved by the header; RGBA VAE and Qwen2.5-VL text encoder as side models); `--init-image` is the input, `--layers N` (4) and `--layer-resolution 640|1024`, layers written as `layer-NN.png` beside the composite. **Ran on a 12 GB RTX 3060 (2026-12-09, engine = #1681 branch, Debug CLI), block-streamed:** one probe on a 480x272 frame of a red ball on a wooden table, 864x480, 2 layers, **4 steps** (not the card's 50), cfg 4 with cfg_normalize, seed 7, prompt describing the scene: 23.8 min total, text encode 49 s, about 330 s per step (8100 + 1620 tokens, two forwards per step), VAE decode of both layers 1 s. Layer 0 came out as the background with the ball removed, layer 1 as the ball; layer 0 is fully opaque (alpha 250-255) and layer 1's alpha is 89.6% below 128 (mean 29 of 255, about the ball's share of the frame); the RGB of both is visibly noisy at 4 steps, and no quality claim is made. **Same card, same day, full settings:** a 640x480 COCO photo (a hiker in front, a monk behind a railing), 736x544, **4 layers, 50 steps**, cfg 4 with cfg_normalize, seed 7, 640 bucket, block-streamed fp8 DiT: 4 h 26 min total (15,979 s), text encode 45 s, about 306 s per step on average (9384 tokens, two forwards per step), VAE decode of the 4 layers 1.2 s. Peak GPU memory sampled every 20 s was 9.3 GB used on the card (2.1 GB of that was already in use by other programs before the run), and the run asked for about 22 GB of host memory. Layer 0 is the background with the monk and railing left in, layer 1 is the railing alone, layer 2 is a narrow strip of the lower body and the rock under the hiker, layer 3 is the hiker with backpack and stick, with a soft rectangular halo of rock texture around him (the transparent areas show a brownish texture in the PNG viewer). This was looked at by eye on one image, not scored. **On the RTX 4090 (24 GB), reported by the box session; results not yet pushed to a branch** (engine at the #1681 head `58c4431a4`, same hiker photo): two 10-step runs with `numerics.fp8Native=false` and with the default both exited 0 with no warnings; the 50-step run (4 layers, 640 bucket, 736x544, cfg 4 with cfg_normalize, seed 7) exited 0 in 279 s wall, about 3.3 s per step at the end, peak 23,582 MiB used of 24,564 MiB. A 1024-bucket run was started and its result is not reported yet. No picture-quality statement is made for the 4090 runs (the images are only on the box and in that session's chat). Not run: more than 4 layers, the bf16 build, SwarmUI, the HTTP API, any comparison with diffusers on real weights. Gaps: an empty prompt is encoded as is (upstream captions it with Qwen2.5-VL generation, not in the engine; a warning is logged), no LoRA, img2img/inpaint/ControlNet refused. DiT math is checked against the upstream transformer at tiny size ([PARITY](PARITY_VERIFICATION.md)). |
| **Qwen-Image-Edit 2511** (20B, Q5 GGUF) | ✅ | Full edit conditioning e2e (`44.39-local`, 2026-07-10): suit-recolor + background-swap edits verified with subject identity preserved. ([details](#qwen-image-edit-2511)) |
| **Anima** (Cosmos-Predict2 2B) | ✅ | Clean on-prompt anime @512 on the 3060 (Qwen3-0.6B embeds). ([details](#anima)) |
| **Lumina-Image 2.0** (2B NextDiT) | ✅ | Clean on-prompt mountain-lake @512 (53s). ([details](#lumina-image-20)) |
| **Chroma** (8.9B fp8) | ✅ | Clean on-prompt astronaut-on-horse @512 (painterly/ink style). ([details](#chroma)) The **BF16** file with a prompt of 7 tokens or fewer (usually the empty negative one) used text 32 times too large in F16 until #1764. With the fix one step matches F32 at 48.5 dB, without it 24.3 dB (Chroma1-HD, RTX 3060, 2026-12-10); no full-length image was compared. Chroma Radiance shares the code; see its own row for run status. |
| **Krea 2 Turbo** (12.9B MMDiT, fp8) | ✅ | Sharp photoreal astronaut-on-horse @1024, 8-step (std 66.5, grid 0.042). ([details](#krea-2-turbo)) |
| **Kandinsky 5.0 Lite** (BF16) | ✅ | Sharp on-prompt snow-leopard-on-peak @512 (std 90, grid 0.084), 64s on 4090. 3 fixes: OOM (12GB BF16 cast to F32 → cast to **F16** instead, fits 24GB), then BLANK (F16 fixed weights-not-applied), then NOISE = **`CudaBackend.LayerNorm` F32-input path didn't cast F16/BF16 affine weights** → text_proj/pooled_proj collapsed to ~0 → conditioning dead (same dtype-mismatch class as GroupNormSilu; GENERAL fix). ([details](#kandinsky-50-lite)) |
| **Boogu-Image 0.1 Base** (10B, fp8) | ✅ | Sharp photoreal astronaut-on-horse @1024-cfg (std 97.8, grid 0.038), **~6 min** (under the 10-min bar). ([details](#boogu-image-01-base)) |
| **Boogu-Image 0.1 Turbo** (10B, fp8) | ✅ | Sharp photoreal astronaut-on-horse @1024, 4-step tg=1.0. Shares Base's config/TE/VAE/converter. ([details](#boogu-image-01-turbo)) |
| **ERNIE-Image** (8B fp8) | ✅ | Sharp full-contrast astronaut-on-horse @512-cfg (std 60.9, grid 0.069). ([details](#ernie-image)) |
| **HiDream i1 Dev** (17B fp8, quad-encoder + MoE) | ✅ | Sharp photoreal astronaut-on-horse @1024, verified full 25-step. ([details](#hidream-i1-dev)) |
| **OmniGen 2** (fp16, Qwen2.5-VL-conditioned MMDiT) | ✅ | Coherent astronaut-on-horse @512-nocfg AND @1024-CFG. ([details](#omnigen-2)) |

## Numerically verified, full e2e pending (🔬)

| Model | Status | Notes |
|---|---|---|
| **Ideogram 4** (9.3B DiT) | ✅ | e2e coherent + prompt-faithful (structured-JSON prompt), visually verified. ([details](#ideogram-4)) |

## Built, validation-pending (🔧)

Rows with ✅ in this section are catalog Verified (`flux2`, `chroma-radiance`, `zeta-chroma`, `f-lite`, `hunyuan-image`); the other rows are catalog validation pending or structural. All implemented end-to-end (pipeline + converter + tests), green and structurally tested; each awaits a
checkpoint download + a Python layer-diff pass (and several are gated on VRAM). See the Remaining work section for the
per-model architecture notes and build plans.

| Model | Notes |
|---|---|
| **Flux.2 Dev (32B)** | ✅ **FIRST E2E 07-10** (`44.48-local` + extension): sharp on-prompt astronaut @1024²/20st, warm **52.6s** (peak 23.3GB; step-graph capture OOMs → eager fallback; **ComfyUI baseline 54.37 s (07-18, via city96 GGUF node) → 0.97× ~tied/faster**, `image_python_baselines_2026-07-18.md`). ([details](#flux2-dev-32b)) |
| ~~ChromaRadiance~~ | ✅ **PERF PASS 07-18 (working-tree on `1.0.0-alpha.51`) — 21.46 s fp8; honest fp8-vs-fp8 = 1.02× MATCHED** (Comfy's best fp8 21.07 s; within run-noise). F32 31.18→F16 backbone 30.27→fp8 22.53→CopyInto-fix 22.37→**F16 NeRF head 21.46** (F32 BatchedMatMul hypernetwork+GLU→F16 tensor cores; param_generator un-damp GEMM+L2-normalize stay F32 for F16-overflow safety; coherent). peak VRAM 22→14 GB. Progression: the "2.20×/54.4 s" was STALE (already 31.18 s F32) → F16 backbone opt-in (deferred Radiance-head audit: img damped at ForwardCore F16 cast, un-damped at NeRF param_generator GEMM alpha — coherent+exact) only −1 s → **fp8 weight requant** (`numerics.radianceFp8`: `QuantizeDitBlocksToFp8` on block Linears in `ChromaCheckpointConverter`; a SYNC profile showed Linear=58 %, BF16-weight-HBM-bound → fp8 halves that traffic; native fp8 tensor-core GEMM consumes the F16 acts + absorbs the damp scale) → **22.53 s**. **Honest bench** (both fp8; Comfy = `--fp8_e4m3fn-unet --fast fp8_matrix_mult`): Comfy **21.07** vs ours **22.53** → gap closed 1.23×→1.07× but not beaten. (Comfy fp8 *without* fp8_matrix_mult = 26.37, i.e. slower than its own BF16 24.68.) Follow-ups to beat it: persist fp8 repack (load = ~76 s host absmax loops), + profiled H2D_MISS_BIG 1.3 s / CopyInto 0.67 s / fp8 the NeRF head. (`image_python_baselines_2026-07-18.md`). **warm 54.4s @1024²/20st/cfg3.5 (2.65 s/step)**. The cost was NOT the pixel-space token count (4096 img tokens = classic Chroma @1024²) — it was the NeRF head's host tile loop (~50k tiny Linears + host normalize/silu/scatter per forward, ×2 CFG). GPU port with existing ops: embed Linear folded into a stride-16 conv at load, hypernetwork GLU batched via BatchedMatMul (batch=patches, 1024-patch tiles to fit beside the 19 GB BF16 resident DiT), RmsNorm-as-L2-normalize, device UnpatchifyTokens; + ForwardPaired (shared modTable/patchify/embed per CFG pair), prompt cache, context trim (mask-free SDPA), DiT residency, drain-free ToVelocityDevice+GuidedEulerStep loop. **Parity corr 0.99996** vs pre-port engine (4-step seed-42 A/B); 20-step astronaut VIEWED coherent. Dark/backlit + heavy vignette look matches this WIP checkpoint's known character (Swarm rates it "Bad Quality (WIP)") — pass with caveat. Next levers: F16 head/backbone (damp-kit audit), Radiance step graph, fp8 requant of the 19 GB BF16 file. **CLI catalog-path wiring 2026-07-21**: `hartsy image -m chroma-radiance` (`Comfy-Org/Chroma1-Radiance_Repackaged`, `chroma-radiance-x0.safetensors`, 19GB) reproducibly gets killed partway through the host-side `ChromaCheckpointConverter.LoadAndConvert` (observed growing to 25GB+ resident RAM before disappearing, 3 attempts, up to a 900s timeout) — this box has only 62GB RAM / 2GB swap, consistent with an OOM-kill rather than a hang (CPU pegged at 100%, GPU stayed at 0% the whole time, i.e. it never got past host-side load). Not the same checkpoint variant this doc's perf-pass rows were verified against (those used an fp8-requantized load path, `numerics.radianceFp8`, "~76s host absmax loops" — much cheaper than a full-precision load). Not resolved here (a real fix needs either a leaner host-side conversion path or more RAM than this box has); `CliDrivable` left `false`. |
| ~~ZetaChroma~~ | ✅ **VERIFIED CLEAN 07-11** (`44.70-local`, carried in `44.71`): coherent astronaut-on-horse, confetti gone, visually comparable to the ComfyUI baseline. The periodic tile artifact was **BF16 `dec_net` in_ln weight/bias read as host float*** in `ZetaChromaDecoderHead` (garbage per-channel affine in all 4 AdaLN res blocks → 32-px RGB confetti); root-caused via `diagnostics.zetaDump` stage dumps vs a torch replay (`dec_h_block0` relL2 1.24, BF16-reinterpret replay matched the engine at 3.5e-3). Fix = `EnsureF32HostReadable` at load. Sampling recipe (x0, uncond-anchored CFG, dynamic shift) was already correct. Same bug class as F-Lite `register_tokens` — audit host float* weight reads for BF16. Split-attention fuse (to_q/k/v→qkv) shipped `44.53`. |
| ~~F-Lite~~ | ✅ **CORRECT + BENCHED 07-11** (`44.67-local`): **Python baseline 122.98 s (07-18, diffusers `f_lite` sequential CPU offload — 10B+T5-XXL≈29 GB > 24 GB so resident/model-offload OOM; memory-bound not compute) → 0.50× faster** (`image_python_baselines_2026-07-18.md`). coherent reference-quality astronaut @1024²/30st/cfg6, **warm 61.5s** (prompt-cache hit skips T5; peak 23.8GB). Byte-oracle campaign vs fal-ai found 4 real bugs: register_tokens + lambda_param are **BF16 read as host float*** (bytes reinterpreted → garbage registers + broken V-residual), alpha from the LATENT grid (4 @1024², not 2), and reference T5 conditioning = NO attention mask + zeros-tensor negative. Plus the GPU-residency port (90→1.9s/step, 47×, host-glue AV gone) and TE⇄DiT staging + prompt cache. Old note: ⚠️ BLOCKED ON THE KNOWN HOST-GLUE CRASH 07-10: loader fully works (`f-lite` model class registered in the extension — diffusers-folder shards scan architecture-less otherwise), TE+DiT+VAE load, denoise runs @1024²/30st — but **90s/step, GPU 11%** (glue scan: FLiteBlock cpu=24, FLiteAttention cpu=13, FLiteRope cpu=19 HOST rope, FLiteTransformer cpu=40) and dies ~step 6 with the documented `cpu-glue-async-race` AccessViolation. Fix for BOTH stability and speed = the GPU-residency block port (perf-pass queue #1). **CLI catalog-path re-verified 2026-07-21**: 1024² reproducibly OOMs on this 24GB 4090 (even in total isolation, even inside the tiled-VAE-decode recovery path) — the "peak 23.8GB" figure above leaves only ~700MB headroom on a 24564MB card, which real allocator/context overhead now eats into; this is a genuine ragged-edge memory ceiling, not a regression (same class as zeta-chroma's 1024 ceiling). **768×768 succeeds cleanly**: clear on-prompt astronaut in full white spacesuit/helmet on a brown horse, no artifacts. `CliDrivable=true` with 768 as the practical default until this gets a real memory-budget pass. |
| **Hunyuan Image 2.1** | ✅ **FIRST E2E 07-10** (`44.52-local`): sharp 2048²/20st/cfg3.5 astronaut, warm **~50.0s** (**ComfyUI baseline 48.08 s → 1.04× MATCHED**; 07-18 A/B on `alpha.61`: F16 50.1 s ≈ F32 49.9 s. ([details](#hunyuan-image-21)) |
| **F-Lite (Freepik / Fal.ai)** | T5-XXL layer-17 encode; ~29.4 GB checkpoint. |
| **Iris-Z** (small 9.1B, big 32.2B; image + depth) | 🔧 Built 2026-11-12 as two variants of the FLUX.2 recipe. Prompt to image, prompt to image + depth, image to depth and depth to image. CPU tests on tiny random weights pass; no real-weight or GPU run, and no parity against the reference yet. FLUX non-commercial licence. ([details](#iris-z)) |
| **Open Vision Banana** (FunAILab; FLUX.2 Klein Base 4B and 9B fine-tunes; segmentation, depth, normals by editing) | 🔧 `open-vision-banana-4b` / `-9b` variants of the FLUX.2 recipe: the photo is a reference the DiT reads, true CFG, 28 steps, the task prompt verbatim. **4B verified on real weights (2026-12-02):** against diffusers with matched noise, person IoU 0.994; 40-image COCO sample mIoU 0.803 (our protocol). **9B verified on an RTX 4090 (2026-12-02):** mIoU 0.736 on the same sample with the FP8 Qwen3-8B text encoder that is now its default (0.683 with the fp4-mixed file; diffusers with the bf16 encoder scores 0.725 on its own noise). It also runs on a 12 GB card by block streaming, and through SwarmUI (one depth generation, 2026-12-02). Instance segmentation ran on real 4B weights and the FLUX.2 LoRA mapper maps the real file (intended effect unverified; 2026-12-02). Weights FLUX non-commercial. ([details](#open-vision-banana)) |
| **Fibo 2.0** (Bria, 44-layer DiT + Qwen3-VL-4B, `fibo2-dev`, `fibo2-edit-turbo-int8`) | 🔧 2026-10-22: dev bf16 text-to-image ran on the real checkpoint (sha256 `2a09866f…`, header read: injection layers 6/14/22/30/38, FFN 9728, 512 queries) through SwarmUI on the RTX 4090 and produced a coherent 1024×1024 image that matches its caption (50 steps, CFG 5, seed 42). Speed: about 4.0 s/step before the F16 self-attention change, against ComfyUI 87ed5a066d9c at 1.09 s/step and 17.7 GB peak VRAM on the same card (bf16, CFG 5), so the engine was about 3.7× slower; re-measure after that change. Not yet compared with ComfyUI on the same noise and tokens (the baseline artifacts are saved); the other features (img2img, mask inpaint, LoRA, reference/masked editing) are covered only by CPU tests on tiny fixtures and have not run on real weights or a GPU. The Fibo 2.0 int8 ConvRot dev build (`fibo2-dev-int8`) ran once on real weights on a GPU, below the proposed floor: on the RTX 4090 at CLI `1ce13303a` (run 2026-11-26; reported by the peer session; evidence `/home/hartsy/evidence/peer-job-av-2026-11-26/`, not re-verified here), 1024×1024, 50 steps, CFG 5, seed 42, prompt "A red bicycle leaning against a white wall in a sunlit courtyard, photorealistic.", int8 against the bf16 dev build gave 23.53 dB PSNR, below the proposed floor of 25 dB. Both runs exit 0, with no OOM, and both images show the prompt. int8 took 117 s (1.231 s/step), engine peak 12,902 MiB, GPU-wide 13,704 MiB (baseline 836 MiB, INT8 attention off); bf16 took 211 s (1.599 s/step), engine peak 20,394 MiB, GPU-wide 21,180 MiB (baseline 785 MiB). Whether the 23.5 dB is expected from quantization or is an engine fault is not established; the 2026-11-27 GPU pairs that split it (encoder, DiT weights, engine path) are in `docs/Research/FIBO2_INT8_DIAGNOSIS.md`. The Fibo 2.0 int8 edit-turbo build (`fibo2-edit-turbo-int8`) ran once on real weights on a GPU: on the RTX 4090 at CLI `1ce13303a` (reported by the peer session; evidence `/home/hartsy/evidence/peer-job-aw-2026-11-26/edit-turbo-int8/`, not re-verified here), "Make it snowing, with snow on the ground and the trees.", init image `000000032887.png` at 640×480, output 1024×1024, 4 steps, CFG 1, seed 42. rc 0 in 68 s, no OOM or NaN, GPU-wide peak 13,847 MiB (baseline 820 MiB), about 1.49 s/step over three timed steps, per-channel std 74.9/76.2/81.2. The session saw snow added and the hiker, the figure in yellow, the railing, the sign and the stone wall kept; the background is re-rendered; the square output differs in aspect from the 4:3 input (grey correlation 0.44, informational only). No bf16 edit-turbo reference ran: the catalog has no id for it, so there is no parity or PSNR claim. The square output comes from a single-image crop to the requested 1024×1024; whether that is the intended behaviour is open. The only int8 GPU run is `rmbg3-int8` (the RMBG 3.0 matte on a Fibo 2.0 edit path, see `MODEL_STATUS_VISION.md`), which uses the same encoder file but a different transformer and the RMBG instruction; it is not evidence for the Fibo 2.0 int8 dev or edit-turbo builds. The int8 builds carry ComfyUI attention hints (`comfy_kitchen_int8`): the engine runs float attention by default, INT8 attention is an opt-in knob (`numerics.int8AttnV2`), numerically unverified against Comfy, and the loader warns. Glyph text images are refused (the rasteriser needs ComfyUI's Aileron font). CC-BY-NC-4.0. (details in the GPU handoff doc deleted in e9474bb06: `git show e9474bb06^:docs/Research/FIBO2_GPU_HANDOFF.md`) |
| **Ovis-Image** (AIDC-AI 7B, Flux-layout DiT with gated MLPs + Qwen3-1.7B text, Apache-2.0) | 🔧 Built 2026-12-09; real-weight runs at the model's own 50 steps: 1024x1024 on the RTX 4090 (resident DiT, 83 s) and 512x512 on the RTX 3060 (7.4 min). The rendered text reads correctly by eye in all three 50-step images ("OVIS-IMAGE" in paint, "OPEN 24 HOURS" in neon); no reference image to compare against. Text-to-image with a negative prompt only (no LoRA, ControlNet, img2img). ([details](#ovis-image)) |
| **MOSS-Image** (5B DiT + Qwen3.5-9B, Base + SFT) | 🔧 Built 2026-10-16; real weights on CUDA 2026-10-20 (text-to-image, reference edits, colorize LoRA, inpaint; no A/B or speed run yet). Text-to-image, img2img, inpaint, the native layout JSON, two- and three-pass skip-layer guidance, LoRA (PEFT, ComfyUI, kohya names), reference-image edits in the Ostris / ai-toolkit layout (up to 3, cached or joint), every weight format through `CheckpointSource` and GGUF, a one-launch CUDA step graph and Vulkan kernels. Tiny-config parity passes on CPU and Vulkan, edits included; no speed run yet. ([details](#moss-image)) |
| **LongCat-Image** (Meituan, 6B, Apache-2.0; base, Dev, Edit and Edit-Turbo; `longcat-image`, `longcat-image-edit`, `longcat-image-edit-turbo`) | 🔧 Built 2026-12-09, text-to-image and reference editing. The Flux block structure (`FluxTransformer`, `FluxConfig.LongCatImage`: 10 double + 20 single blocks, no pooled-text vector, no guidance embedder, LongCat position ids) with the Qwen2.5-VL-7B encoder (the fp8 file Qwen-Image reads; post-norm last hidden state, quoted text tokenized per character, 512 rows with masked padding at rotary position 1) and the Flux.1 VAE; flow-match Euler with diffusers' dynamic shift and a per-token CFG renorm. Reads the Comfy-Org repack (`longcat_image_bf16.safetensors`, 12.5 GB bf16, BFL keys) and Meituan's diffusers-named transformer (read by the same converter, but only the Comfy repack has been run); `ModelArchitectureDetector` detects a single file from its header (a 3584-wide text input plus the layout), and never a sharded diffusers folder, which has to be named (`-m longcat-image`). Defaults are SwarmUI's (20 steps, CFG 4, 1024²); upstream's are 50 steps at 4.5. **Real weights, RTX 3060 (2026-12-09, CLI, `-m longcat-image --model-path` the Comfy bf16 file, fp8 Qwen2.5-VL, Flux ae):** 1024², 20 steps, CFG 4, seed 1, a prompt with a quoted sign text: a coherent photoreal fox holding a sign that reads HELLO. On the head with `BlockStreamingScope` (9 of 30 blocks resident, the rest streamed): 284 s (text encode 47 s, denoise 185 s, VAE 2 s), peak about 10.5 GB sampled; the first run, with every block streamed, took 385 s and gave the same picture. **At the model's own settings (2026-12-09, same head):** text-to-image 1024², 50 steps, CFG 4.5, seed 7, a rainy-market prompt with a quoted sign: coherent and the sign text correct, 467 s (encode 44 s, denoise 368 s, VAE 2 s), peak about 10.6 GB sampled; Edit-Turbo, 8 steps, no CFG, on a real COCO val2017 photo (640x480) with "Change the hiker's red jacket to a blue jacket, keep everything else the same": the jacket is blue and the scene is kept, output 1184x896, 179 s (encode and vision 52 s, denoise 80 s, VAE 2 s), peak about 10.5 GB sampled. The DiT runs the F32 block loop: the damped F16 loop gives an all-non-finite velocity at sigma 0.85 and below on these weights (finite at 0.9 and above, finite in F32, cause not found, F16 about 1.6x faster per forward), so `FluxConfig.LongCatImage` sets `AllowF16Loop = false`. Not yet run: the catalog-id path without `--model-path`, Vulkan, the 4090 or a speed comparison. **Edit (2026-12-09):** the reference is resized to diffusers' working size (1 MP, sides rounded up to 16), VAE-encoded and appended behind the target tokens with modality-2 position ids, and its half-size copy goes through the Qwen2.5-VL vision tower inside the edit prompt (masked padding rows at rotary position 1 through the M-RoPE entry); plain CFG, Edit at 50 steps and 4.5, Edit-Turbo at 8 steps without CFG and a fixed shift of 1.15. Edit-Turbo on the RTX 3060, CLI, `--init-image` the fox picture, "Turn the red fox into a husky dog, keep the wooden sign and the snow unchanged": 1024², 8 steps, 584 s (encode 45 s, denoise 524 s streamed, VAE 2 s), the fox became a husky with the sign and snow kept; the render is more saturated and sharper than the original, and there is no reference to say whether that is the model. Edit (non-distilled, CFG 4.5) on the fox picture at only 8 steps: 1228 s, peak about 10.8 GB sampled, blurry and blue-tinted, i.e. under-converged. At its own settings (2026-12-09), 50 steps and CFG 4.5 on the same real COCO photo and instruction as the Turbo run: 1184x896, 918 s (encode and vision 48 s, denoise 824 s, VAE 2 s), peak about 10.8 GB sampled; the jacket is blue and the scene is kept, with colours closer to the original than the Turbo output. **Text encoder checked against diffusers (2026-12-10, text-to-image prompt only):** the template ids are equal and the prompt rows have cosine 0.9993 against a bf16 encoder (the engine runs fp8), the padding rows 0.9969 with transformers 4.57.1; transformers 5.x changes the padding rows, which the engine does not follow ([PARITY_VERIFICATION](PARITY_VERIFICATION.md)). **Variants share one structure, so a renamed file is read as its name:** when the build comes only from the file name or the default, the engine logs one warning naming the build chosen and how to override it (`-m longcat-image:base`, `:dev`, `:edit`, `:edit-turbo`, or the catalog ids). Edit-Turbo asked for CFG above 1 runs it as 1 with a warning. **Not built:** the LLM prompt rewrite (diffusers turns it on by default; here it is off), LoRA, img2img, the SwarmUI class. Evidence in [PARITY_VERIFICATION.md](PARITY_VERIFICATION.md#image-diffusion--see-model_status_imagemd-for-build-detail). |
| **Ideogram 4.6 dev** (9.3B, text-to-image and editing with reference images; Ideogram 4.6 Non-Commercial licence; `ideogram4.6-dev`) | 🔧 Built 2026-12-09, run on real weights 2026-12-10 (RTX 4090 and RTX 3060). 12 steps without guidance: 1024x1024 in 14 to 15 s with the files in memory on the RTX 4090, 370 ms a step on the INT8 file. Whole 512x512 edits match Ideogram's own code at 45 to 49 dB. ([details](#ideogram-46-dev)) |

## Edit / image-conditioned variants (🔧 — to download + e2e test)

Instruction/edit models reuse the base transformer with image-conditioning slots. These need their own e2e tests + weights:

| Model | Notes |
|---|---|
| **Boogu-Image 0.1 Edit** | ✅ **07-16 e2e (engine main + extension fix)**: instruction edit verified on the real fp8_scaled checkpoint (apple → yellow pear, scene identity preserved; 768², 28 steps, tg=4/ig=1, seed-exact repro of the live failure then the fix). `InstructPix2PixCfg` → `imageGuidanceScale` re-wired natively 2026-08-07 (`BooguImageRecipePipeline`, default 1.0, drop-all embedding supplied when ig>1). ([details](#boogu-image-01-edit)) |
| **Flux.1 Kontext** | ✅ **07-16 e2e (`49.6-local`)**: clean instruction edit (apple recolor, composition/identity preserved). ([details](#flux1-kontext)) |
| **Flux.1 Fill** | 🔧 (catalog: validation pending) **07-16 e2e (`49.1-local`)**: engine 384-ch conditioning implemented ([noise 64 \| masked latent 64 \| packed mask 256], diffusers-parity pack order unit-tested), FluxLoader detects 384-wide x_embedder + requires Init+Mask (strength defaults 1.0). Swarm verify: masked apple → photoreal strawberry bowl, surroundings preserved. Mask-edge seam fixed by binarizing the pixel-zeroing mask (Comfy parity); re-verify after next deploy. |
| **Flux.1 Canny** | ✅ **07-16 e2e (`49.1-local`)**: full pipeline (edge map → VAE → 128-ch concat) verified — marble apple following the reference contour exactly (guidance 30, BFL-recommended). ([details](#flux1-canny)) |
| **Flux.1 Depth** | ✅ **07-16 e2e (`49.4-local`)**: depth-faithful gens (synthetic-map ball test + cropped-reference apple, both clean). ([details](#flux1-depth)) |
| **Flux.1 Redux** | ✅ **07-16 e2e (`49.1-local`)**, regressed by the DTO refactor (`a688dc4` deleted the extension `ReduxResolver` call site; the engine resolver was ported but nothing called it), **restored 2026-08-07 engine-side**: `Flux1RecipePipeline` now calls `Features/ReduxResolver.ResolveAsync` from the `redux.stylemodel`/`redux.multiply`/`redux.merge` (number 0..1, was mis-doc'd as string)/`redux.apply_start` Extra keys + `IpAdapter.PromptImages`; extension maps Comfy's `usestylemodel` + strength params onto those keys. Resolver math still parity-valid (07-17 corr 1.000000); the new call-site path needs one fresh e2e run. ([details](#flux1-redux)) |
| **Microsoft Lens / Lens-Turbo / Lens-Base** | 3.8B dual-stream MMDiT + GPT-OSS MoE encoder + Flux.2 VAE. ✅ **07-16 e2e VERIFIED on the 3060**: photoreal on-prompt corgi-in-top-hat @1024², turbo 8 steps cfg=1 seed=42 (`lens_turbo_gpu_1024x1024_s8_seed42.bmp`, neighbor-corr 0.993; TE encode 84.5s + ~25s/step host-glue-bound — perf grind is the follow-up). **Correctness reconciliation vs the ComfyUI reference** (`comfy/ldm/lens/` + `comfy/text_encoders/gpt_oss.py`): DiT real-weight layer parity vs `lens_turbo_bf16` — all 48 blocks + final layers corr ≥0.999 (sampled stages corr 1.0000000), `dump_lens_reference.py` (the C# layer-diff test was removed 2026-08-06). 4 bugs fixed: (1) `norm_out` AdaLN-Continuous chunks **[scale, shift]** (scale FIRST — opposite of Flux/SD3/Qwen; engine had [shift, scale] → uniform noise); (2) chat template was NOT the Harmony render (missing "You are ChatGPT…" system preamble + developer block + `<|channel|>final`) while still stripping txt_offset=97 → conditioning was garbage; (3) `GptOssTokenizer` couldn't emit the o200k_harmony specials (exported vocab lacks added tokens) + no o200k split regex/byte-level remap + ML.Tokenizers' default pre-tokenizer breaks punctuation merges — rewritten, byte-exact vs HF `tokenizers` oracle incl. the full template (wrapper = exactly 97); (4) prompts were right-padded to 512 with `<|return|>` and fed to the DiT unmasked — now true-length, cond/uncond as separate forwards (mathematically identical to the reference's pad+mask batch-of-2). TE architecture (YARN rope θ=150000/factor 32, sinks, alternating sliding-128/full, MoE top-4-then-softmax, interleaved gate/up clamp-7 GLU) verified line-by-line vs the reference; memory-bounded NVFP4 path intact (`LensTeMemoryBoundedLoadTests` green). **CLI catalog-path verified 2026-07-21**: `hartsy image -m lens` (`Comfy-Org/Lens`, `diffusion_models/lens_turbo_bf16.safetensors`), sharp on-prompt astronaut-on-horse @1024, turbo 4-step. `CliDrivable=true`. ⚠️ **REGRESSION FOUND 2026-07-26**: the SwarmUI `/API/GenerateText2Image` path (not the CLI path verified above) produces **solid-black output, 16/16 times** across both variants (`lens_turbo_bf16`, `lens_bf16`) and 2 independent param sets (official defaults incl. turbo 4-step/cfg1 AND an off-default 8-step/cfg1) — no error or warning logged, generation "completes" successfully with a black PNG. ComfyUI produces correct, sharp, on-prompt output from the **identical checkpoint files** via the same SwarmUI routing, 0/16 failures — ruling out a bad checkpoint. Either this is a regression since 07-21 or the API path never exercised the same code as the CLI verification. See `docs/Checklists/TROUBLESHOOTING.md` (P0 #1) for full repro. ✅ **RESOLVED 2026-07-27** (PHASE_3_DEVIATIONS #48): not an API-vs-CLI divergence — the CLI reproduced the black output identically, so the 07-21 CLI verification simply predates the trigger. SageAttention's INT8 flash path (default-on for no-mask F32 MHA at `head_dim ∈ {64,128}`) casts V to F16 in its `LaunchSageVF16T` prologue, and Lens is the one arch whose V is un-normalized (Q/K are RMS-normed, V is not) with a residual stream hot enough — reference-confirmed, block-2 image max_abs 3.09e7 ours vs 3.16e7 ComfyUI — that `max|V|` crosses F16's 65504 from the third denoise step on (18940 → 31281 → 71583). One INF V column NaNs the entire joint sequence through `softmax·V`, and NaN maps to byte 0 in `TensorToRgbBytes`. `allowF16: false` was already passed and is silently ignored by both Sage branches. Fixed then in `LensTransformerBlock` by scaling V by 1/256 into the SDPA and back out of its output (exact — attention is linear in V; peak `max|V|` measured at 139264 over the 4/20/50-step schedules); Re-verified 2026-07-27 on that damped F32 path: `lens_turbo_bf16` @ 4 steps/cfg 1 and @ 20 steps/cfg 5, plus `lens_bf16` @ 20 steps/cfg 5 — all sharp and on-prompt, `quality_gate.py` 4/4 unflagged. The attention now takes the BF16 grant by default (`numerics.lensBf16`), whose range is F32's, and the damp is gone; that default was judged by the #534 SSIM gate and denoiser probe, not by this run. |
| **Lance (ByteDance) image** | Unified multimodal 3B-active (MoT dual-stream); shares backbone with Lance video. **07-16 real-checkpoint reconciliation + backbone parity**: first released `Lance_3B` (11.8GB BF16) exposed 4 port bugs — guessed head keys (`vae_in/vae_out` → real `vae2llm [2048,48]`/`llm2vae`, latent patch is **(1,1,1)** not (1,2,2), 16× total downscale), QK-norm ships ON (`q_norm/k_norm [128]` + `_moe_gen`), `max_latent_size=64` with the frozen `latent_pos_embed [4096,2048]` table loaded from the ckpt (not recomputed), and **MaPE does NOT apply to T2I** (only `full_noise`/`full` edit splits) — positions are plain Qwen2.5-VL `get_rope_index` over the ChatML template (`< | video_pad | >` slots even for images; noise split includes the vision sentinels). ([details](#lance-bytedance-image)) |

## Conditioning adapters (ControlNet / IP-Adapter) — ✅ 07-16 (`49.7-local`)

| Feature | Status |
|---|---|
| SDXL ControlNet | ✅ canny (strong adherence), depth mode, 2-net stacking, start/end step window. LDM (`control_model.*`) + diffusers layouts both load (new `ControlNetCheckpointConverter`, 340/340 key parity vs the diffusers pair). `diffusers_xl_depth_full` is weak — prefer `xinsir/controlnet-depth-sdxl`. |
| SDXL **Union** ControlNet (xinsir controlnet-union-sdxl ProMax) | ✅ LIVE-VERIFIED 07-17 via SwarmUI (canny + depth types, contour/depth-faithful; plain-CN regression clean). Engine union path landed 07-16: `ControlNetUnionFusion` (task_embedding row add + `transformer_layes` fusion transformer + zero-init `spatial_ch_projs` per-channel bias + `control_add_embedding` multi-hot control-type sinusoid MLP into temb), loader auto-detect via `task_embedding`/`control_add_embedding` keys → `ControlNetConfig.UnionControlTypeCount`, type ids `SdxlUnionControlType` (0 openpose, 1 depth, 2 softedge, 3 canny/lineart, 4 normal, 5 segment, 6 tile / 7 repaint = ProMax-only), plumbed via `ControlNetConditioning.UnionControlType` through `ForwardStacked` (stack the same union adapter with different images/types = diffusers MultiControlNetUnion). **Parity vs diffusers `ControlNetUnionModel` on the real ProMax checkpoint: all 9 down + mid corr ≥0.9999998, maxAbs ≤5.4e-4 relative to each residual's peak** (canny B=1 + depth B=2; `dump_sdxl_controlnet_union.py`; the C# test was removed 2026-08-06). Checkpoint: `Models/controlnet/controlnet-union-sdxl-promax.safetensors` (2.5GB F16, 8-type ProMax — drop-in superset of the 6-type standard union). Extension wiring deployed 07-17 (union-type dropdown routed to `SdxlUnionControlType`). |
| SD1.5 ControlNet | ✅ pipeline wiring landed 07-16; canny + depth verified e2e (watercolor apple / vase). |
| Flux DiT ControlNet (union + single-mode) | ✅ LIVE-VERIFIED 07-17 via SwarmUI on the real 4.3GB Union-Pro-2.0 checkpoint (`flux-union-pro2-instantx`, flux1-dev-fp8 base, strength 0.8): contour-locked glass-apple sculpture following the reference shape/position (also verified 07-16 evening). Engine adapter landed 07-16: `FluxControlNet` (diffusers `FluxControlNetModel` port — reduced double/single block stacks reusing the Flux blocks, zero-Linear per-block residuals, `controlnet_x_embedder` over the packed VAE latent, union `controlnet_mode_embedder` prepend), `FluxTransformer` interval-mapped additive injection (F16-damp-compensated, host path), `FluxPipeline` `fluxControlNets` param (multi-CN stacking + start/end windows), loader auto-detect (`ControlNetFile.FluxConfig` — depths/union/guidance from the header; Union-Pro-2.0 = 6 double + 0 single, NO mode embedder — verified vs the real checkpoint). **Parity vs diffusers `FluxControlNetModel` maxAbs 3.7e-9** (union 2+2 w/ mode token AND plain 2+0 variants, tiny synthetic weights, CPU; `dump_flux_controlnet.py` + `FluxControlNetParityTests`). Extension wiring deployed (`FluxControlNetResolver`). |
| IP-Adapter SDXL std/Plus + SD1.5 std | ✅ verified e2e (subject/style transfer; Plus = near-identity). THE black-output root cause: checkpoints store the per-layer K/V list in diffusers **enumeration order (down → up → mid LAST)**, engine consumed traversal order → wrong weights/NaN. Also fixed: Plus misdetection via `image_proj.norm.weight` (standard files have it too), SDXL Plus resampler dims (1280/20-heads, not 1024/12), IPA cache entries evicting the base pipeline at MaxCachedPipelines=1. **FaceID** (ArcFace IR-50, cosine 1.000000) live-verified 07-16/17. **FaceID-Plus/PlusV2** (SD1.5+SDXL): projection parity corr 1.000000 vs torch on all 3 real checkpoints + SDXL plusv2 e2e identity cosine 0.3456, live-verified 07-17 (see PARITY_VERIFICATION). Standard SDXL/SD1.5 + Plus + plus-face all re-verified live 07-17 after the shared ResamplerLayer GELU tanh→erf parity fix. |
| Preprocessors | Canny (fixed: no pre-blur + L1 magnitude — old maps were near-empty), Depth-Anything-V2 (in-engine, parity 2.9e-7), OpenPose (engine `OpenPosePreprocessor`: YOLO11-pose reuse + BODY-18 render; SD15 openpose CN verified e2e), HED/softedge + scribble + Lineart + NormalBAE (in-engine annotators, parity ≤8e-6; extension wrappers in ext commit 40545d1), **Segmentation** (in-engine `UperNetSegPreprocessor`, UperNet-ConvNeXt-Small ADE20K, class agreement 100% vs transformers + byte-exact `ade_palette()`; `control_v11p_sd15_seg_fp16` load-verified through the LDM converter; extension `segment` wiring deployed + LIVE-VERIFIED 07-17: watercolor street follows the bus photo segment layout). Raw-map passthrough pending. |

## How to promote a 🔧 to ✅

Download the checkpoint, point the test paths at it, run the model's generation test, then iterate with
its `*DebugDump` hooks against the Python `dump_*_full_forward.py` + `diff_*_layers.py` harness until the
first layer with `avg_err > 1e-3` is fixed. Step-by-step unblock recipes per model are in the
[Remaining work](#remaining-work) section below.

## Remaining work

### SDXL 8 GB Auto-policy failure (reported 2026-09-06)

RTX 3070 Laptop (7842 MiB usable), fresh SwarmUI 0.9.8.3, official SDXL base, 1024²,
20 steps, CFG 7, LowVram=Auto: both initial request and retry failed during PreloadWeights
after 1133 weights (10 MiB requested, 3.1 MiB free). Before preload and after rollback,
7649 MiB was free. Those measurements occur at different lifecycle points and do not prove
allocator-accounting disagreement. Exact engine/extension revisions were not captured.

- [ ] Reproduce on 8 GB hardware; inspect residency estimates and component/cast lifetime at preload.
- [ ] Compare explicit low-memory policy where the recipe supports it; do not assume SDXL supports streaming.
- [ ] Verify whether Auto/retry adapts after capacity failure instead of repeating an infeasible placement.

The original cloud instance is gone. No root cause or fixed verification is established by this report.


Distilled from the retired PHASE_4_MODEL_BREADTH / PHASE_3_DEVIATIONS plans. Models already ✅ above
(Ideogram 4, Lens, ERNIE-Image, Chroma, AuraFlow, Hunyuan Image 2.1, Flux.2 Dev 32B, Lance) are omitted.
See [ROADMAP.md](ROADMAP.md) for cross-cutting infra (multi-GPU, kernel perf, quant, serving).

### Numeric validation
- [ ] Run a first real-checkpoint layer-diff for each 🔧 built-but-validation-pending model to promote it to verified-e2e.
- [ ] GPU-check the sampling defaults changed in alpha.352 (no generation ran with them): Anima base 30 steps at CFG 4,
  HiDream Dev CFG 1 (one conditional pass), SD3.5 Medium 40 steps at CFG 4.5, Qwen-Image 1328² on the Q4_K_M GGUF
  (24 GB fit), Flux.2 Klein 4 steps, Boogu Turbo with `lcm`. An explicit Sigma Shift now reaches the flow-matching
  families; A/B Flux.2 Dev at HartsyWeb's 2.02 and Krea 2 base at 1.15, which those presets send. Zeta-Chroma's shift
  is unresolved: A/B 1.88 / 3.0 / 8.0 ([research item 9](../Research/CHROMA_RADIANCE_ARCHITECTURE.md)).

### Not yet built (more-model support)

Families both upstreams already recognise and this engine has no recipe for, newest first. Verified
2026-09-22 by diffing `RecipeRegistry` against SwarmUI `T2IModelClassSorter.cs` (`33dc3397`) and the bundled
ComfyUI `supported_models.py` (`b0f4b7b2`) — not from memory. The extension's `ModelSupport.cs` maps a compat
class to a family id, so an unmapped class reports "architecture not supported" rather than failing at load.

- [ ] **SenseNova U1.5** — ComfyUI 2026-08-31, SwarmUI 2026-09-01. Standalone `BASE` class upstream
  (`shift` 3.0, `noise_scale` 1.0), so a full port rather than a variant of something built.
- [ ] **JoyImage / JoyImageEdit** — ComfyUI 2026-07-15. ComfyUI only; SwarmUI registers no class.
- [ ] **HiDream-O1** — ComfyUI 2026-05-11, SwarmUI 2026-05-12. `HiDreamRecipe.Matches` takes `hidream`
  only and the extension maps `hidream-i1`, so the O1 checkpoints have no route. Also a standalone `BASE`
  class upstream (`shift` 3.0, `noise_scale` 8.0), not a flag on I1.
- [ ] **NVIDIA PixelDiT and PiD** — both upstreams 2026-05-26. A pixel-space DiT family, new to this tree.
- [x] ~~LongCat-Image Edit and Edit-Turbo~~ — built with the text-to-image build, see the table above.
- [ ] Krea 2 non-turbo base/CFG path (researched, not built; Turbo is ✅).
- [ ] F-Lite Freepik / Fal.ai variant (T5-XXL layer-17, ~29.4 GB checkpoint).
- [x] ~~Flux.2 Klein 9B~~ — runs on its real weights, see the table above.

Older families both upstreams carry that this engine has never had: Stable Cascade, SD2, PixArt-Σ,
NVIDIA Sana, Segmind SSD-1B, Cosmos-Predict2 T2I. No demand recorded; listed so the diff is complete.

Neither upstream supports it, so there is no reference pipeline to layer-diff against: **NVIDIA Cosmos 3**
(open weights under OpenMDW-1.1, 2026-07-20) currently leads the open-weight text-to-image and
image-to-video arenas. The ranked entry is the *agentic* harness over the 64B `Cosmos3-Super`, which no
consumer card here can hold; whether the 8B/32B variants ship their own distills is unchecked.

### Pipeline / plumbing
- [ ] Quality-preset per-pipeline constructor wiring.
- [x] **Regional/bbox-prompting plumbing on Flux.2 and Krea2 — DONE 2026-08-11 (Tier 3.7).** Both
  `Flux2Transformer.Forward`/`ForwardWithTemb` and `Krea2Transformer.Forward`/`ForwardPatched`/`ForwardCore` now
  accept an `attnBias` tensor threaded down to each block's `ScaledDotProductAttention` call, mirroring
  `FluxTransformer.Forward`'s existing slot. `Flux2Pipeline`/`Krea2Pipeline.GenerateFromTokens` gained a
  `regionalPlan` param + an `EncodeRegionText` method (Flux.2: same multi-layer text-encoder taps the base
  prompt uses; Krea2: wraps the existing `EncodeTapped`), and `Flux2RecipePipeline`/`Krea2RecipePipeline` gained
  a `BuildRegionalPlan` mirroring `Flux1RecipePipeline`'s. Both recipes now declare `ImageFeatures.Regional`.
  Krea2-specific risks (GQA head-repeat-before-SDPA, token concat order) were confirmed safe by reading the code
  before wiring, not assumed by analogy — real-weight verified on both architectures with a two-region
  red/blue prompt (clean per-half color split, visually confirmed on Flux.2's local GGUF Dev build and Krea2's
  local fp8 checkpoint). CUDA-graph capture and Flux.2/Krea2's own DiT-sharding routes are excluded when a
  regional plan is active (mirroring `FluxTransformer`'s cache/graph exclusions) — Krea2's sharded route has no
  bias parameter at all, so this is a real correctness requirement, not just a perf trade-off; a warning logs
  once per generation when sharding was configured but overridden, rather than silently dropping the
  conditioning.
- [ ] **Recipe/pipeline embedding-delegate boundary** (blocks regional/bbox prompting on Flux.1, Z-Image,
  Ideogram 4 even though all three pipelines already have the attention-bias hook and
  `RegionalPromptResolver.Resolve` exists and is tested) — recipes own the tokenizer, pipelines own the text
  encoder and compute the base-prompt conditioning tensor internally, and `Resolve` needs both. No current
  recipe/pipeline API shares a base-prompt embedding tensor or an arbitrary-text-encode delegate across that
  boundary. Needs a design decision on the restructure before this is wiring work rather than architecture work.

- [x] **SwarmUI prompt-tag parity + real per-step prompt scheduling — DONE 2026-09-10.** SwarmUI's 2026-09-01
  parser change (`LegacyPromptParser.Convert`, run from `T2IParamInput.PreparsePromptLikes`) stopped handing
  backends Comfy-native prompt syntax and started handing them Swarm tags instead: `(word:1.5)` arrives as
  `<weight[1.5]:word>`, `[a|b]` as `<alternate:a,b>`, `[a:b:N]` as `<fromto[N]:a,b>`. Every engine prompt
  consumer was parsing those as prose, so **SD1.5/SDXL prompt weighting was silently inert** and the tag text
  was BPE-tokenized into the conditioning. `PromptTagFlattening` now converts `<weight[N]:>` back to the
  `(text:N)` grammar `PromptWeighting` already implements and collapses `alt`/`fromto` to their step-0 value,
  running in `ImagesService`/`VideoService`/`MusicService` upstream of every pipeline and of region/segment tag
  parsing. `PromptTagScheduling` + `WeightedConditioning.Build{Single,Dual}ClipScheduled` additionally give
  SD1.5/SDXL (the two recipes that declare `ImageFeatures.PromptScheduling`) a real multi-variant
  `ConditioningSchedule`, one encode per distinct (positive, negative) variant pair rather than the full cross
  product. `fromto` thresholds are a 1:1 port of `SwarmText.py`'s `when < 1 ? when * steps : when` float
  comparison — rounding to an int first moves the boundary a step on odd step counts, and a `when` above 1 is an
  absolute step index even when it has a decimal point. The old `PromptScheduling` (Comfy `[a|b]` bracket
  grammar, never wired into a live pipeline) is deleted, and `WeightedConditioning.HasWeightingSyntax` no longer
  counts a bare `[`: brackets carry no grammar now, and counting them dragged bracket-bearing prose onto the
  schedule path, which on SD1.5 forfeits the fused Euler loop and makes a non-default sampler selection throw.
  Real-weight verified on SD1.5 (512², 8 steps, seed 1234): `<weight[1.5]:orange>` is byte-identical to
  `(orange:1.5)`, and `<weight[0.5]:orange>` differs, so the weight is applied rather than ignored;
  `<fromto[99]:cat,dog>` lands 0.15 mean-abs-pixel from the plain `cat` baseline and `<fromto[0]:cat,dog>` 0.07
  from the plain `dog` baseline, against a 22.51 baseline-to-baseline separation, while `<fromto[0.5]:>` and
  `<alternate:>` are distinct from both and from each other. The flatten-only path was verified on Anima, which
  declares no `PromptScheduling`: `<alternate:a photo of a cat, a photo of a dog>` is byte-identical to the
  plain `a photo of a cat`. SDXL verified on real `sd_xl_base_1.0` weights (768², 10 steps, seed 4242):
  `<fromto[99]:cat,dog>` is 0.44 mean-abs-pixel from the plain `cat` baseline and `<fromto[0]:cat,dog>` is 0.13
  from the plain `dog` baseline, against a 21.40 baseline separation; `<weight[1.5]:orange>` is byte-identical
  to `(orange:1.5)`.
- [x] **HunyuanImage 2.1 and MiniMax-H3 weight prompts — DONE 2026-09-19 (alpha.133).** The unwired ledger goes
  from 4 registered families to 2, both LTX-2. Both are CondScale, and in both the ledger's own prediction was
  wrong in a useful direction. HunyuanImage returns the weights at the sequence's REAL length rather than padded
  to 1034, so right-alignment gives offset −34 and the template weights fall off the front exactly as intended;
  the padded array would have given `keep − 1034` and silently scaled nothing. H3 needed no full-length array
  with non-text runs forced to 1: `MiniMaxH3TextEncoding.Build` appends the user prompt LAST, so it is
  contiguous at the tail and a prompt-length array right-aligns onto those rows alone. **Real-weight gate:
  HunyuanImage at 512², seed 1, on `svjack/HunyuanImage_gguf` Q4_0 — `(fox:1.0)` byte-identical to plain
  (`4fa0f250`), `(fox:0.5)` and `(fox:1.5)` both differing and differing from each other. MiniMax-H3 is NOT
  gated**: its load was OOM-killed three times (exit 137), the last with 42 GB of host RAM free, so the
  footprint is the family's own. Writing the CPU test in the same commit is what found the tokenizer defect
  below — the first prefix check asserted 34 and every test failed at 33.
- [ ] **HunyuanImage 2.1 loads only from GGUF, and its catalog asset is dead — found 2026-09-19, PRE-EXISTING.**
  Two separate problems, both surfaced while gating prompt weighting. (1) The declared asset
  `QuantStack/HunyuanImage-2.1-GGUF` **no longer resolves on HuggingFace** — the API returns
  `Invalid username or password`, its answer for a repo that is gone or newly gated — so
  the catalog's default pointed at nothing. **Resolved 2026-11-03:** the default now pulls
  `calcuis/hunyuanimage-gguf`'s `hunyuanimage2.1-q4_k_m.gguf`, an ungated Q4_K_M repack of
  `tencent/HunyuanImage-2.1`, pinned by its LFS SHA-256. (2) The safetensors build cannot be loaded at all:
  `Comfy-Org/HunyuanImage_2.1_ComfyUI`'s `hunyuanimage2.1_fp8_e4m3fn.safetensors` names its tensors
  `model.model.double_blocks.0.img_attn.norm.query_norm.scale` — a `model.model.` prefix with DOTTED
  sub-modules — while `HunyuanImageCheckpointConverter` detects the Tencent layout by the fused underscore form
  (`double_blocks.0.img_attn_qkv.weight`) and strips only `model.diffusion_model.`. The remap never fires and
  construction dies on the first key it would have produced, `x_embedder.proj.weight`. The SwarmUI-named local
  copy has the identical layout, so this is the format, not one bad file. Supporting it is a new mapping over
  856 tensors — checkpoint-container work, not weighting — so it is recorded rather than attempted here.
  A surviving 2.1 GGUF is `svjack/HunyuanImage_gguf` (`hunyuanimage2.1-q4_0.gguf` / `-q8_0.gguf`);
  `calcuis/hunyuanimage-gguf` and `sanyixiansheng/hunyuanimage-gguf` publish "hunyuanimage-lite", a DIFFERENT
  model, and should not be substituted.
- [x] **AuraFlow's Pile-T5 special ids — FIXED 2026-12-16.** The engine ended the text with 1 and padded with 0,
  and fed the encoder's padding rows to the DiT. diffusers (fal/AuraFlow-v0.3 tokenizer, `prompt_embeds * mask`)
  and ComfyUI (`aura_t5.py`: end 2, pad 1, `zero_out_masked`) end with 2, pad with 1 and zero the padding rows;
  the engine now does the same. Conditioning compared with diffusers' `encode_prompt` on the CPU (prompt,
  negative, empty: max diff ≤2.5e-5, zero rows equal).
- [x] **AuraFlow DiT block norms — FIXED 2026-12-16.** `AuraFlowJointBlock` and `AuraFlowSingleBlock` used LayerNorm
  eps 1e-6 for the AdaLN norms where diffusers' `FP32LayerNorm` uses 1e-5, and RMSNorm for the QK-norm where
  AuraFlow's is a non-affine LayerNorm; a tiny random model's step differed from diffusers by 1.6e-2 of 0.83. Both
  now follow diffusers (no other model uses these blocks). The tiny step matches diffusers to 9e-7
  (`AuraFlowTinyStepParityTests`), and the real v0.3 checkpoint, one CPU step at 256², matches diffusers block by
  block (`tools/parity/auraflow_layerwise_reference.py`, each block fed the engine's input): every one of the 4 joint
  and 32 single blocks, norm_out and proj_out within 1.5e-6 relative RMS.
- [x] **Chroma-Radiance UnpatchifyTokens shape failure fixed in alpha.351 (2026-10-11), CPU-tested only.**
  `chroma-radiance-x0.safetensors` (2026-09-19, 512² and 1024²) and prod Swarm's
  `chroma1-radiance-1_0-chroma-radiance-base-bf16.safetensors` (2026-10-11, alpha.348/349, 1024²) both failed
  with `UnpatchifyTokens input shape must be [4096, 4096, 16384]; got [4096, 256, 64]`. The NeRF head carries its
  pixel stream as `[B·N, P², nerfHidden]` and handed that tensor to `UnpatchifyTokens`, whose contract reads
  dim 0 as the batch and wants `[B, N, nerfHidden·P²]`. The bytes were already in the right order
  (`innerChannelFastest`); only the declared shape was wrong. It went unnoticed because the strict shape check
  arrived with `c7d6d1a4` (2026-08-11), five days after the head's CPU tests were removed in `e18ec7e4`. The final
  RMSNorm (or the F16 to F32 cast) now writes straight into the token shape, so no reshape and no D2H; the
  batch>1 path, which passed a rank-2 slice and could never pass the contract either, is gone because the
  contract handles B natively. `ChromaRadianceNerfHeadTests` reproduces the prod message at tiny dims on the CPU
  backend and checks the fold: batch 2 equals two batch 1 forwards, and with the linear final layer a single
  input pixel moves only that output pixel (flipping `innerChannelFastest` fails it). No other
  `UnpatchifyTokens`/`PatchifyTokens` caller shares the bug: each builds its tokens as `[B, seq, feat]`.
- [ ] **Chroma-Radiance GPU check outstanding.** The local GPU has a driver/library mismatch, so nothing above
  ran on CUDA. Generate one 1024² image (30 steps, CFG 3.5, euler/beta) with
  `chroma1-radiance-1_0-chroma-radiance-base-bf16.safetensors` on alpha.351 and view it, on the default
  `numerics.ditF16` path (the CPU tests run F32 only, because the CPU backend has no F16 BatchedMatMul). Its
  ComfyBlend wiring (alpha.130) stays ungated until that image is seen.
- [x] **Flux.1, Anima and SD3 weight prompts — DONE 2026-09-19 (alpha.131).** Both are dual-encoder families where
  only ONE arm is blendable, and the judgement is the substance: Flux.1's CLIP-L contributes its pooled vector and
  its hidden states are disposed right after the EOS extraction, and Anima's T5 side is an `embed[t5_ids]` lookup
  inside the adapter rather than an encoder output. Wiring either would have been a no-op that looked like
  coverage; both arms instead get the grammar stripped so the parens never reach them as prose. Real-weight
  verified on `flux1-dev-fp8` (512², seed 1): `(fox:1.0)` byte-identical to plain, `(fox:0.5)` and `(fox:1.5)`
  each differing from plain and from each other. Flux.1's regions weight per leaf and the base-plus-region
  combination is refused. **SD3 is the only wired family that blends all three arms** — elsewhere CLIP is
  pooled-only — and its CLIP halves reuse `EncodeWeightedPenultimate`, whose chunk-0 pooled is unweighted by
  construction, matching the reference's `first_pooled` read before the blend loop. Verified on
  `sd3.5_medium_incl_clips_t5xxlfp8scaled` (512², seed 1): `(fox:1.0)` byte-identical, `(fox:0.5)` and
  `(fox:1.5)` each differing from plain and from each other.

  **A gate-config note worth keeping:** the first Anima gate reported `(fox:1.0)` as byte-different and
  reproducible, while a same-code control showed the model was perfectly deterministic — which reads exactly like
  a logic bug. It was a stale `bin/Release` CLI, built before the recipe change; a `dotnet build` of the Engine
  project alone does not refresh it. A control run proves determinism, not freshness. The gate scripts now echo
  the engine DLL's mtime beside the recipe source's.
- [x] **Seven more families weight prompts — DONE 2026-09-19 (alpha.132): HiDream, OmniGen2, Lumina-2,
  Kandinsky5, Kandinsky5-Video, HunyuanVideo and the SDXL refiner.** The unwired ledger goes from 11 registered
  families to 4. **OmniGen2, Lumina-2 and HunyuanVideo are the first variable-length ComfyBlend baselines** —
  every family wired before them padded to a fixed window, which makes one empty encode valid for any prompt;
  these three rebuild it per prompt, at that prompt's length, for one extra encoder forward. HiDream blends its
  Llama arm ONCE before the 48-way layer slice, because ComfyBlend broadcasts across the last dimension.
  **Two baselines were wrong and are corrected here:** `gen_empty_tokens` emits `start + end + padding` from each
  model's declared `special_tokens`, and OmniGen2's and Anima's declare only a pad — so each is padding alone,
  not the family's template with an empty prompt. Anima shipped in alpha.131 with the wrong one, so **its
  weighted output changes**; `w=1.0` does not, because a baseline is never read when nothing is weighted.
  The general rule, now written down: ComfyBlend only rewrites rows whose weight is not 1 and pad rows always
  weigh 1, so a baseline's padding is never read — but row 0 is. **Kandinsky5 and Kandinsky5-Video declare the
  mode to apply NOTHING**, which is parity rather than a gap: `Kandinsky5TEModel.encode_token_weights` discards
  the blended hidden states, so all three gate runs must be byte-IDENTICAL; what they owe is the strip, without
  which the parens would reach Qwen as prose. The SDXL refiner needed `EncodeBatchWeightedPenultimate` — the
  existing weighted CLIP entry concatenates along the SEQUENCE axis as chunks of one prompt, so a
  (negative, positive) batch would have spliced the negative onto the end of the positive. Real-weight verified
  at 512², seed 1: `(fox:1.0)` byte-identical to plain for HiDream, OmniGen2, Lumina-2 and the refiner, with
  `(fox:0.5)` differing; Kandinsky5 identical across all three as its no-op contract requires. **Two checkpoints
  were downloaded for this and sha256-verified against the catalog: the SDXL refiner and the Kandinsky5 T2V
  transformer.** HunyuanVideo's unweighted path is pinned by a CPU test rather than only sampled by the gate —
  its hard-coded 95-token crop is now checked against the tokenized template, and that check runs on every
  generation.
- [x] **AuraFlow, Chroma and Chroma-Radiance weight prompts — DONE 2026-09-19 (alpha.130).** The first image
  families on the ComfyBlend mechanism rather than CondScale: their ComfyUI tokenizers keep weights, so the blend
  runs on the encoder OUTPUT against the same encoder's empty-prompt baseline. `T5WeightedConditioning` is the
  shared piece. **The three needed two opposite caching strategies and the trim is what decides it:** AuraFlow has
  none, so its cached conditioning still shares the baseline's shape and it caches the plain encode, blending a
  per-request copy; Chroma and Chroma-Radiance trim to the kept tokens before caching, so they blend before the
  trim and carry the weights in the cache key instead. Getting that backwards produces a bug that only appears on
  the SECOND generation of a weighted prompt. AuraFlow's gate also caught a disposal bug — the baseline was being
  freed in the cache-eviction block right after being encoded, which only a weighted run reaches.
- [x] **Six more families weight prompts — DONE 2026-09-19 (alpha.129): Z-Image, Boogu, Zeta-Chroma, Lens,
  ERNIE-Image, Ideogram 4.** All six disable weights in their ComfyUI tokenizer, so the mechanism is `CondScale`.
  The shared piece is `TemplatedPromptTokens`: a chat-template renderer usually BPEs the prompt together with the
  text before it (`Qwen3Tokenizer` concatenates `"user\n"` with the prompt in ONE call, so a whitespace-leading
  prompt merges its newline), and tokenizing the prompt alone puts a boundary there. SwarmUI accepts that where a
  weight exists — splicing template ids around a separately tokenized leaf is what `calc_leaf` does — but an
  UNWEIGHTED prompt keeps the family's own encode, so wiring weighting moves no existing generation. Each family
  scales a per-request copy; four cache conditioning keyed on token ids, which are identical with and without
  weights once the grammar is off. **The gate found a bug no test had:** the unweighted path was byte-identical
  before and after the change, but `(fox:1.0)` was NOT byte-identical to plain `fox` — it reached the encoder as
  literal parens, because flattening rewrites SwarmUI's `<weight[N]:>` tag while a literal `(word:N)` typed at a
  CLI arrives untouched. Real-weight verified per family at 768², seed 1 — `(fox:1.0)` byte-identical to plain
  everywhere (same md5), `(fox:0.5)` moving 5.18-17.78 mean-abs-pixel; Z-Image also on its true-CFG path with a
  weighted negative. Lens' `ChatTemplateIds` assertion caught a second wrong
  assumption on its first run — `DefaultTxtOffset` counts the stripped PREFIX alone, not the whole wrapper.
  The region-weighting paths are gated too: for both Z-Image and Ideogram 4 a weighted region at `(fox:1.0)` is
  byte-identical to the unweighted region and `(fox:0.5)` differs, and weighting the base prompt alongside a
  region is refused by name. (Ideogram 4's region runs were still outstanding when alpha.129 merged — they were
  waiting on a long-running SwarmUI service holding 16 GB of the 24 GB card — and passed once it freed.)
- [x] **Krea 2 prompt weighting, both mechanisms — DONE 2026-09-19 (alpha.128).** Krea 2 is the only family whose
  SwarmUI workflow inserts `SwarmAttnTokenWeights` (`WorkflowGenerator.cs:965-972`) on top of the ordinary cond
  scaling, so `CondScaleWithAttention` is not two alternatives but two things applied together; the mode ledger
  refused the `CondScale`-only declaration that was tried first. The cond-scale half right-aligns each token's
  weight onto the conditioning rows that survive the template trim and scales them on a per-request COPY (the
  prompt-embedding cache is keyed on token ids, which are identical with and without weights). The attention half
  splits by direction as `SwarmText.py:281-312` does: `w < 1` multiplies that token's VALUE rows post-projection,
  `w > 1` adds `(w-1)*2` to every query's logit for that KEY position. Cond slots only — Krea 2's negative pass is
  a separate forward that already runs unbiased, so passing the scale on the cond call alone *is* the patch's
  `cond_or_uncond` filter. Real-weight verified on `krea2_turbo_fp8_scaled` (768², 6 steps, seed 1, cfg 1):
  `(fox:1.0)` is **byte-identical** to the plain prompt (same md5, 0.0000 mean-abs-pixel), `(fox:0.5)` sits 17.93
  from plain and `(fox:1.5)` 14.34. The control that makes this non-vacuous is `--no-model-enhancements`, which
  disables the attention half alone: `(fox:0.5)` moves **21.72** when it is re-enabled and `(fox:1.5)` **9.23**,
  both larger than the 11.70 / 11.67 that cond scaling alone contributes — so the attention slot is doing more
  than the half that was already there, not nothing. `(fox:0.5)` vs `(fox:1.5)` is 25.14, confirming the two
  directions are genuinely different operations rather than one scaled. All outputs are coherent foxes; at a 6-step
  turbo checkpoint and a single weighted word the *visual* direction is subtle, and the numbers above are what the
  gate rests on. The true-CFG branch — where the cond-only filter and the weighted NEGATIVE first matter — is
  unreachable on the turbo checkpoint (`Krea2RecipePipeline` pins `cfg` to the turbo default), so it was gated on
  the **non-turbo base** build instead (`krea2-raw-1_0-krea-2-base-fp8`, 768², 12 steps, seed 1, cfg 3.5,
  negative `blurry, low quality`): `(fox:1.0)` + `(blurry:1.0)` is byte-identical to the plain pair, and
  `(fox:0.5)` + `(blurry:1.5)` sits 28.36 from it. A weighted REGION works and takes the cond-scale half
  (`<region:…>a red (fox:1.0)` is byte-identical to the unweighted region at 0.0000, `(fox:0.5)` sits 6.55 from it);
  weighting the base prompt AND a region in the same request is refused by name, because the base encode covers
  the region tags and the two sets of weights would land on the same rows. img2img and masked inpaint with
  attention weights are refused for a different reason — the pixel-space route has no attention-bias surface.
- [x] **The SDXL pooled/ADM vector follows the prompt schedule — DONE 2026-09-11.** `SdxlPipeline` switched the
  hidden-state tensor per step but kept handing every UNet and ControlNet call the one pooled encode, so a
  scheduled prompt paired (for example) a later step's "dog" hidden states with variant 0's "cat" ADM
  conditioning. Measured: before the fix `<fromto[0]:cat,dog>` sat **5.26** from the plain `dog` baseline while
  the mirror-image `<fromto[99]:cat,dog>` sat 0.44 from plain `cat` — an asymmetry that should not exist. After,
  5.26 → **0.13**, and `<fromto[99]:>` is byte-identical to its pre-fix output, so only the mismatched case
  moved. `ConditioningSchedule.PooledVariants` carries one pooled tensor per variant, indexed identically to
  `Variants`; null keeps the single encode (the unscheduled path, and SD1.5, which has no pooled conditioning at
  all). Each variant's pooled comes from a plain CLIP-G encode — the same call the pipeline already makes — so
  variant 0 reproduces the unscheduled result exactly rather than substituting a weighted pooled.
- [x] **`<weight[N]:>` collapses to its inner text on architectures with no token weighting — DONE 2026-09-11.**
  Converting it to `(text:N)` is only right where a tokenizer applies per-token weights. Emitting those parens to
  an LLM-conditioned DiT fed the literal digits to Qwen/T5/Gemma as prose: on Krea 2 Turbo (768², 8 steps, seed
  99) the leftover parens moved the image **40.27** mean-abs-pixel away from the correct prompt. SwarmUI's own
  reference never round-trips a weight back into text (`join_text(leaves, False)` in `SwarmText.py`; the
  `weighted: True` branch is dead code there), applying weights at the token level instead. `ImageFeatures.`
  `PromptWeighting` now gates the parens form and only SDXL/SD1.5 declare it; video and music strip
  unconditionally. Verified: `a photo of an <weight[1.5]:orange> cat` on Krea 2 is now byte-identical to the
  plain `a photo of an orange cat`, and `<alternate:cat,dog>` is byte-identical to plain `a photo of a cat`.
- [~] **Per-token prompt weighting for LLM-conditioned architectures — PARTIAL.** SwarmUI uses two mechanisms and
  picks between them with one runtime probe, `use_attn_token_weights = not token_batches_have_weights(
  clip.tokenize("(x:2)"))` (`SwarmText.py:553`): a family is CondScale only when EVERY tokenizer arm sets
  ComfyUI's `disable_weights`, and one weight-keeping arm puts the whole family on ComfyBlend. Which one each
  family needs is pinned with file:line evidence in `PromptWeightingModeLedgerTests` — 38 of 41 registered
  families, with `f-lite`/`lance-*` unresolved because ComfyUI has no support for them to read it off.
  A recipe declares its `PromptWeightingMode`, `ImageFeatures.PromptWeighting` / `VideoFeatures.PromptWeighting`
  derive from that declaration, and both services flatten through `PromptFeatureFlattening.Prepare`.
  Wired so far: **Qwen-Image, Mage-Flow, Flux.2** (CondScale — `CondTokenWeights.ScaleRightAligned`, applied
  AFTER the template trim, on a per-request copy because the conditioning caches are keyed on token ids and
  CondScale does not change them) plus SD1.5/SDXL, which keep their existing CLIP blend. The rest are listed in
  the ledger test's `NotYetWired` and roll out with the plan's E2/E3 phases; a family may not declare a mode its
  pipeline cannot act on, because the declaration is what keeps the `(text:N)` parens in the prompt.
- [ ] **ComfyBlend on the LLM/T5 encoders is the remaining half.** `ComfyBlend.Apply` exists and is pinned
  against `EmphasisMath.ApplyComfy`, but each family still needs its own `gen_empty_tokens` baseline
  (`comfy/sd1_clip.py:15-25`: `[start?] + [end?] + pad × (len − n)`), encoded at the SAME length and the SAME
  layer tap as the real prompt — per-encoder facts that must be read off ComfyUI's tokenizer, not guessed.
  **Kandinsky5 is a special case:** its TE model returns the Qwen cond plus CLIP-L's pooled vector and discards
  the blended hidden states (`kandinsky5.py:39-43`), so SwarmUI's weighting is a no-op there and parity is to
  strip the emphasis and blend nothing.
- [ ] **Per-step prompt scheduling for LLM-conditioned architectures.** Only SDXL/SD1.5 declare
  `ImageFeatures.PromptScheduling`, so `<alternate:>`/`<fromto[N]:>` collapse to their step-0 value everywhere
  else. Their pipelines would each need to consume a multi-variant `ConditioningSchedule` in their denoise loop.
- [ ] **Embeds still beat prompt scheduling on SDXL.** A prompt carrying both a textual-inversion embed and an
  `<alternate:>`/`<fromto[N]:>` tag takes `EmbeddingResolver.BuildDualClipSchedule`, which has no per-step
  variant slot, so the tag collapses to its step-0 value. Same precedent as weighted-prompt syntax, which an
  embed-bearing prompt has always won outright; giving `EmbeddingResolver` real per-step resolution is the fix.

### SDXL — open items found during the tiled-VAE-encoder / textual-inversion work (2026-08-09)
- [ ] **F16 VAE "black output" bug also affects SDXL**, not just Flux Schnell as previously documented —
  confirmed via A/B (identical failure with and without an unrelated in-flight code change) at 1536x1536
  with the checkpoint's native F16 VAE weights; forcing F32 VAE weights sidesteps it. Root cause not yet
  investigated for the SDXL case specifically.
- [ ] **ClipSkip is ignored whenever SDXL's dual-CLIP conditioning goes through a `conditioningSchedule`
  override** (weighted-prompt `(word:1.2)` syntax or a textual-inversion embed both build one) —
  `SdxlRecipePipeline` hardcodes `SdxlLayersFromEnd` (2) on that path regardless of `request.ClipSkip`; the
  plain no-override path does honor it correctly. Only visible when a request combines a non-default
  ClipSkip with either feature.

### Deferred deviation follow-ups
- [ ] Gemma-2 attention logit soft-capping @50 + alternating local/global sliding-window + per-query sqrt(head_dim) scalar.
- [ ] Conv2D BF16 branch (if a future model needs it).
- [ ] Migrate `ExtractPooledOutput` to `backend.Linear`.

## Details

Verification evidence, bugs found, and caveats for the rows above. Moved out of the status
tables on 2026-08-06 so the tables stay scannable — no content was dropped.

### SDXL

Clean 1024×1024. Perf round 1 2026-07-09 (`alpha.44.24-local`): warm 1024²/20 steps **3.69s vs ComfyUI 3.7s (TIED)** — THE find was `Tensor.Reshape`/`.To()` on GPU activations forcing D2H sync + H2D re-upload (~457 multi-MB misses/step across the attention stack + skip clones); fixed by passing un-reshaped tensors to dim-explicit ops, allocating outputs in final shape, and device skip clones. Plus batched-CFG single forward, drain-free `GuidedEulerStep` loop (Euler/epsilon only), cached ADM embedding, dual-CLIP prompt cache, KEEP_MODELS. Seed A/B corr 0.9990. SD1.5/Refiner/Inpaint inherit the block fixes. Round 2 (`44.26-local`): **2.93s (1.26× faster than Comfy)** — cuDNN conv forward (new `CudnnConv`, default-on, fleet-wide), cuBLASLt bias-epilogue promoted to standard profile, VaeAttention Reshape purge (VAE 377→235ms), cross-attn K/V cache. GPU-bound at 100% util ≈63% of F16 peak; **sub-2s needs fp8 UNet GEMMs (output-changing — a quality decision) — see the benchmark log round-3 menu**. Remaining F16 levers: GroupNormSilu grid (~−0.15s), fused QKV (~−0.1s), cold TE 4.4s (ClipTextEncoder Reshape audit). **Multi-GPU (2026-08-05)**: TE + VAE placement (`PlacementConfig.TextEncoderDevice`/`VaeDevice`, extension `TextEncoderGpuId`/`VaeGpuId`, CLI `--te-gpu`/`--vae-gpu`) verified on the 4090+3060 box — `SdxlComponentPlacementEngineTests`, SSIM 0.9998 vs single-GPU. **Seamless tiling (2026-08-11)**: `ImageFeatures.SeamlessTiling`, real-weight verified — edge discontinuity (opposite-edge mean abs diff) 33.55→5.84, 2x2-tiled mosaic visually confirmed seam-free; see ROADMAP.md for the wiring.

### Flux Dev / Schnell / Krea

Photoreal across all three. **CLI catalog-path verified 2026-07-21** for Dev (`hartsy image -m flux1`, Comfy-Org/flux1-dev fp8) and Krea Turbo (`hartsy image -m krea2`); both `CliDrivable=true`. **Multi-GPU (2026-08-05)**: TE + VAE placement verified (`FluxComponentPlacementEngineTests`, SSIM 0.8126 — the fp8 T5 drifts across dissimilar SMs on the mixed 4090+3060 pair; matched cards are expected bit-identical); DiT block-range sharding (`DitShardGpuId` / `--dit-shard-gpu`, VRAM pooling not latency) verified on the plain path — `FluxDitShardingVramTests` (same-device split BIT-EXACT over 262k values; cross-device 30/57 byte-weighted split pools 7.7+3.7 GB) + `FluxDitShardingEngineTests` (e2e SSIM 0.9075); ControlNet/Kontext/inpaint/regional fall back to unsharded with a log; CFG-parallel fallback observability green (`FluxCfgParallelFallbackTests`; `Flux1Recipe`'s missing `CfgParallelBackend` forwarding fixed 2026-08-04).

### AuraFlow v0.3

Clean on-prompt horse+rider @1024 (`calcuis/aura` fp8). Two fixes: Pile-T5-XL attn scale 1.0 + correct `pile_t5xl_spiece.model` tokenizer. See PARITY §Bugs. **CLI catalog-path bug found + fixed 2026-07-21**: `AuraFlowRecipe.Construct` had regressed to constructing `T5Tokenizer` with the embedded Google-T5 vocab (the TODO(E-IMG-5) "correct tokenizer" fix from the note above was never actually landed in the shipped recipe, only proven in the AuraFlow generation test, since removed) — produced coherent-but-garbled-text, off-prompt output. Fixed by resolving `SideModels.PileT5XlSpiece` (new entry, `EleutherAI/pile-t5-xl/spiece.model`) and passing its path to `T5Tokenizer`. `hartsy image -m auraflow` now verified end-to-end (clean painterly scene, no garbled text); `CliDrivable=true`. **Prompt-adherence follow-up (re-verified after initial under-testing)**: at the catalog default cfg 3.5 with no negative prompt, "an astronaut riding a horse" rendered only the horse; a plain-text retry at cfg 5.0 + a negative prompt rendered only the astronaut (no horse). Neither is a wiring/conditioning bug — a third attempt with more explicit compositional phrasing ("a photo of an astronaut sitting on top of a brown horse in a green field, the astronaut is wearing a white spacesuit and helmet", `-n "text, watermark, poster, collage, painting, blurry, cropped"`, cfg 6.5, seed 7) rendered **both subjects together correctly**. AuraFlow needs explicit compositional language + a style-negative prompt + cfg≈6-7 to reliably bind two subjects in one scene; terse prompts at the family-default cfg 3.5 are not sufficient for compound scenes. `CliDrivable=true` confirmed genuine (not just crash-free).

**Conditioning fix 2026-12-16 (3060, same seeds, main d685d6df4 vs the fix):** every check above was by eye, made with end id 1,
pad 0 and unzeroed padding rows. After the fix "a lighthouse on a cliff at sunset, oil painting" (seed 3, cfg 5) gives the
lighthouse where it gave two cats before; "a red apple on a wooden table" (seed 42, cfg 3.5, no negative) gives one
apple on a table where it gave a still life of many; the astronaut prompt above keeps both subjects but loses the
field (dark green backdrop).

### Qwen-Image

Clean photoreal astronaut-on-horse @1024 (Q4_K GGUF + Qwen2.5-VL fp8 TE). 4 bugs fixed (final-layer scale/shift, conditioning template+drop, GGUF shape relabel, weight-cast OOM) + GPU-residency perf rewrite. See PARITY §Bugs. Perf grind 2026-07-08 (`alpha.44.8-local`): warm 1024²/20 steps **40.9s vs ComfyUI 54.8s (1.34× FASTER)** — device joint RoPE (was per-block host loop), cuDNN flash SDPA, fused device CFG+Euler drain-free loop, TE prompt cache, KEEP_MODELS. Next lever (documented in the benchmark doc): Q4_K→fp8 requant at load (est. →~30s). **CLI catalog-path verified 2026-07-21**: `hartsy image -m qwen-image` (`QuantStack/Qwen-Image-GGUF` Q4_K_M), sharp on-prompt astronaut-on-horse @1024/20st. **Low-VRAM 2026-07-27**: `QwenImageBlock` now implements `IStreamingBlock` and `QwenImageTransformer` exposes `BlockCount`/`GetBlock`/`BeforeBlockForward` + a shared-vs-block split, so the denoise loop streams its 60 blocks when the resident layout will not fit. Previously this pipeline used the streaming cache **only** as a VAE-decode eviction gate — the loop itself was all-or-nothing, which is why a 12 GB card OOM'd after uploading 1,675 weights. **Verified running on a 12 GB RTX 3060**: 1024²/20 steps in 231 s, peak 9,959 MiB, quality-gate clean and visually sharp (14.3 GB needed vs 9.7 GB available, so it does not fit resident). Note the shared weights *bracket* the blocks in `EnumerateWeights` (input projections before, output head after) — `EnumerateSharedWeights` is a genuine partition, not a prefix. Host-side load/convert of the 20B checkpoint was slow enough on this box (16GB text_encoders + 13GB GGUF, shared 62GB RAM) that a 500s timeout wasn't enough on the first clean attempt — needed ~900s; not investigated further (matches the general pattern of large-checkpoint host conversion being RAM/CPU-bound here, same class as the ChromaRadiance and Anima-@1024 findings). `CliDrivable=true`. **Multi-GPU (2026-08-05)**: DiT block-range sharding verified on real weights — `QwenImageDitSharding{,Vram,Engine}Tests`: 19.6 GB pooled 13.4+6.2 across 4090+3060 at the live 41/60 split, e2e SSIM 0.9734 vs unsharded, cross-generation VRAM drift 0.00 GB; TE/VAE placement wired (2026-08-04 wave, incl. the edit-reference encode) but awaiting a checkpoint re-download for engine verification.

### Tatami material maps

The Qwen-Image-Edit 2509 INT8 ConvRot path generated five maps from one 256×256 texture on an RTX 3060 12 GB. The [reference comparison](../Research/TATAMI_ARCHITECTURE.md#reference-comparison) records adapter coverage, normal orientation and residual differences, including higher roughness than upstream. The engine expects local assets. Larger sizes and natural textures remain open.

### Qwen-Image 2.1

**Text-to-image verified end to end 2026-09-20** (`Comfy-Org/Qwen-Image-2.1` bf16 DiT + `qwen3vl_8b_int8_convrot`
TE + `qwen_image_2.1_vae_bf16`, 4090): clean, on-prompt red apple on a wooden table at 1024²/25 steps/cfg 1/seed
42. The int8 encoder is the file SwarmUI core downloads for its ComfyUI backend, and it was A/B'd against the
`qwen3vl_8b_bf16` build it replaced on the same seed and prompt: **SSIM 0.993**, same composition, same lighting —
the difference is encoder quantization noise, not a different image. It also surfaced a real bug in the shared
encoder loader, see below. Despite the version number this
shares no block structure with Qwen-Image v1 — it is a **single-stream** DiT over the concatenated
`[text, image]` sequence (32 blocks, hidden 4096, 32 heads of 128), with **one modulation shared by every block**,
a fused-`gate_up` SwiGLU MLP, **scale-only adaLN with no shift term**, zero biases anywhere, and a 64-channel
patch-1 latent. The text encoder is **Qwen3-VL-8B tapped at the last decoder layer with no final norm**
(ComfyUI `layer_norm_hidden_state=False`), and the VAE is the **Wan 2.2 architecture** at 64 channels / 16×
spatial / patch 1 / temporal kernel 1 — the only VAE here that emits **four** channels, because 2.1 generates
transparency natively (prompt it with "This is an RGBA format image with transparency...").

**The text prefix is evaluated once per prompt, not once per step.** Text rows modulate from `t = 0` and attend
only to earlier text rows, so their per-block K/V are constant across the denoise loop; the prefix runs once into
a `QwenImage21PrefixCache` and the image rows run alone against it each step. ComfyUI reaches the same arithmetic
from the other side (evaluate the whole sequence, cache the prefix afterwards), but factoring it up front means
every block call sees a *uniform* modulation and needs none of the per-row-range scale/gate splitting the
reference performs.

**The int8 embedding table is dequantized, not widened.** `DType.I8` reports `IsQuantized == false`, so
`LlamaStyleEncoder` used to widen `embed_tokens` through `Tensor.CastTo` — which returns the raw sbyte values as
floats, dropping both the per-row scale and the ConvRot rotation, for embeddings ~100× their true magnitude.
Every int8 encoder shipped before this one (LTX-2.5's Gemma-4) keeps its embedding BF16, which is why the path
had never been reached; Comfy-Org's Qwen-Image 2.1 encoder quantizes `embed_tokens` *and* `lm_head`. Pinned by
`LlamaStyleEncoderQuantEmbeddingTests`, including the bf16 control that keeps the ordinary path unchanged.

Three bugs found during bring-up, each of which fails as plausible output rather than an error: (1) the VAE's
**temporal kernel threads through every conv**, not just the resample — `conv3x3(in, out, k)` is
`(k,3,3)` with padding `(k//2,1,1)`, so leaving Wan's `padT=1` against a depth-1 kernel grew `T` by 2 per conv and
the residual add read past its operand; (2) `Cast` returns its source when no conversion is needed, and the
timestep embedder disposed it unconditionally — invisible on bf16, immediate on F32; (3) the VAE reconstructs an
opaque image's alpha at 253–255, so testing for exactly 255 made every ordinary generation RGBA.

**Activations are F32, not the reference's bf16.** This engine's CUDA DiT recipe is F32-or-F16:
`LayerNormNoAffine`, `RmsNorm` and `WanRopeInterleaved` have no BF16 kernel, so bf16 activations fail at the
first norm. Weights stay bf16 either way; the modulation stays F32 whatever the activations are, because the
16-bit recipe is *16-bit activations with an F32 scale/gate*.

**F16 was tried and is blocked on weight residency, not on precision.** With the reference's `clip(±65504)`
wired in (`Clamp`, kept in the block and still reachable via `QwenImage21Transformer`'s `act` parameter), F16
renders correctly at 512²/4 steps and lands 0.59/255 mean from the F32 image, max 17 — no SwiGLU overflow. It
then **OOMs at 1024²**, and the reason is not activation size: F16 activations against a BF16 weight make
`ResolveGemmDtype` pick F16, which forces a BF16→F16 materialization of **every** weight and so wants a second
14 GB copy of the DiT resident. F32 activations against BF16 weights pick a BF16 GEMM and cast **no** weight at
all, only the activation. So the real F16 lever is converting the checkpoint to F16 **at load** (same 14 GB, no
duplicate) rather than flipping the activation dtype — a load-path change with its own verification, not a
one-line switch.

**Prompt weighting is declared CondScale and wired, and is provably inert** — the Kandinsky5 situation by a
different route. The DiT's first act on the conditioning is `txt_in.text_norm`, a per-row RMSNorm, and RMSNorm is
scale-invariant per row, so multiplying a cond row by `w` cancels exactly. SwarmUI scales that same tensor, so
its CondScale does nothing here either and reproducing the no-op *is* parity. The gate is therefore inverted, as
Kandinsky5's is — measured at 512²/4 steps/seed 42: `a red apple`, `(a red apple:1.0)` and `(a red apple:1.5)`
all pixel-identical, the plain prompt run twice identical (determinism), and a *different* prompt 34/255 away
(the control proving conditioning reaches the model at all). Pinned by
`QwenImage21WeightSeamTests.APerRowScaleIsCancelledByTheTextProjectionsRmsNorm`.

**SwarmUI core owns this model class.** As of SwarmUI `2de300f6` ("Adds Qwen2.1 support") core registers the
`qwen-image-2.1` compat class, model class and VAE family itself, with `StandardWidth/Height` 1024,
`ResolutionPrecision` 32 and `LorasTargetTextEnc = false`. The backend extension therefore *maps* that compat id
and must not register it — `T2IModelClassSorter.RegisterCompat` is backed by `Dictionary.Add`, so a second
registration throws `ArgumentException: An item with the same key has already been added` at pre-init and takes
the extension down with it. Side-model paths and the text-encoder file are pinned to core's own
`CommonModels` / `GetQwenImage21TextEncoder` choices so one download serves both backends.

**Not wired:** reference-image editing (needs the Wan 2.2 VAE *encoder* parameterized the same way the decoder now
is, plus the interleaved text/reference sequence and per-reference RoPE), and LoRA (adapters address
`img_mlp.gate_layer`/`proj`, the two halves of the fused `gate_up` this loads whole). Note that SwarmUI's native
support *does* advertise Prompt Images (up to 10) and Init Image for this class; the extension hides both when the
recipe declares neither `RefEdit` nor `Img2Img`, so the gap shows in the UI rather than as a refusal after
Generate. `CliDrivable=true`.

### Qwen-Image 2.1 Turbo

**Built, not yet GPU-verified (2026-10-09; catalog source moved to Comfy-Org's fused file 2026-10-17).** The Turbo transformer is the same 7B single-stream DiT as 2.1, distilled to 8 steps. The catalog downloads `Comfy-Org/Qwen-Image-2.1` `diffusion_models/qwen_image_2.1_turbo_bf16.safetensors`: one 14.2 GB file with the same 265 BF16 tensors and fused MLP as the base, so the converter passes it through unchanged. The catalog id is `qwen-image-2.1-turbo`, which runs the `qwen-image-2.1` recipe and resolves to the Turbo variant from a `turbo` filename token (`QwenImage21Variants`).

- **Checkpoint layout.** The catalog downloads Comfy-Org's single fused file, which `QwenImage21CheckpointConverter` passes through untouched. The converter's split-MLP re-fuse (`img_mlp.gate_layer` + `img_mlp.proj` into `img_mlp.gate_up`, gate in the first half) and shard discovery (`ShardSetDiscovery`) apply only to a diffusers release supplied locally. The re-fuse matches diffusers' `out(silu(gate_layer(x)) * proj(x))`, read from the upstream `transformer_qwenimage21.py`.
- **Schedule.** Uses the shipped `sample_sigmas` table (8 values, terminal 0 appended) through `FlowMatchEulerDiscreteScheduler.SetSigmas`. Steps and CFG are pinned to 8 and 1, with a warning when a request differs.
- **Side models.** Text encoder and VAE are the Comfy-Org builds the base 2.1 entry already downloads. The Turbo repo's own copies are diffusers-keyed, and the engine's loaders read the Comfy names, so they are not used. This assumes the weights match the base release, which is unverified.
- **Verified so far:** unit tests for the variant token, defaults, the sigma schedule, the MLP fuse order, the wrapped fused Comfy-repack passthrough and shard discovery (`QwenImage21TurboTests`). **Open:** the engine uses the sigma table as given, while diffusers passes it through the scheduler's `mu` shift when `use_dynamic_shifting` is on. Turbo's `scheduler_config.json` decides which applies, so check it before the A/B. **Not verified:** a real-weight generation or parity check. Status stays 🔧 until a 4090 run confirms output is coherent and matches the Python reference at the same seed.

### FLUX.3 Klein

**Built 2026-10-15; first run on real weights 2026-12-10** (RTX 3060: distilled and Base text-to-image, one- and two-reference edits).
Family id `flux3` (SwarmUI class `flux.3-klein`). The weights are
in the gated `black-forest-labs/flux-3-image-klein-comfy`, so downloading the transformer needs the licence accepted and
`HF_TOKEN`; a local file works through `--model-path`. The side models (`qwen3vl_4b.safetensors`, the one Krea 2 uses, and the
Flux.2 VAE) are ungated.
Architecture and sources: [FLUX3_KLEIN_ARCHITECTURE.md](../Research/FLUX3_KLEIN_ARCHITECTURE.md).

- **Variants.** `distilled` is FLUX.3 Klein (catalog id `flux3`, 16 steps, CFG 1) and `base` is FLUX.3 Klein Base
  (`flux3-klein-base`, 25 steps, CFG 3.5). The distilled build is a flow map: it
  carries `ref_time_in`, which proves the variant structurally and embeds the sigma each step jumps to.
- **Conditioning.** Text and reference streams are computed once per generation for the base build, and per step
  for the flow map. CFG runs cond and uncond separately, both with the references. `Img2ImgMode.Reference` makes the
  init image reference 0.
- **Layout.** `<region:x,y,w,h> text` prompt regions become ComfyUI's `Flux3LayoutPrompt` JSON table on the 0–1000 grid.
  A table written at the end of the prompt, edit rows with `from` / `src_bbox` / `tgt_bbox` included, is passed on as typed.
- **References.** Prepared as BFL's code does. An edit that names neither side returns its first reference's size; one that names a
  single side gets 1024 for the other, where BFL's code would take it from the reference.
- **LoRA.** `Flux3LoraMapper` reads diffusers/PEFT names under `transformer.` (SimpleTuner), BFL names under
  `diffusion_model.` or bare (ComfyUI), and kohya `lora_unet_`. An adapter on a fused `qkv` is split over
  `q_proj`/`k_proj`/`v_proj`, and diffusers' `norm_out.linear` is reordered from `[scale | shift]`.
  `terminusresearch/flux-3-klein-image-distilled-lora-extract` is an SVD extract of the step distillation: apply it to
  the **full** build and set steps and CFG to the distilled values yourself. It carries no `ref_time_in`, so it does
  not turn the full build into a flow map. The ComfyUI version this was built against (a5e95e6) maps only the BFL
  names for FLUX.3, not that extract's diffusers names.
- **Prompt upsampler.** `--prompt-upsampler default` (API: `prompt.upsampler` in the request's `Extra`) first rewrites the prompt into
  the full scene caption the model was trained on, reading the references of an edit. `hartsy pull flux3-klein-upsampler` fetches it.
  Off by default. It needs the card to itself, so it unloads every idle image and video model first: with `vram.keepModels` on, each
  upsampled request builds its image model again.
- **Memory.** The int8 files fit a 12 GB card whole. The BF16 ones fit for text-to-image and stream some blocks for an edit, and are slower than BFL's Python
  ([open item](ROADMAP.md#6-diffusion--acceleration)).
- **Verified so far:** tiny-config parity against ComfyUI's module (see [PARITY_VERIFICATION.md](PARITY_VERIFICATION.md)),
  converter, LoRA mapping and merge tests; on real weights, the distilled DiT against BFL's own, the text-encoder taps against
  ComfyUI, and generations of both builds ([results](../Research/FLUX3_KLEIN_ARCHITECTURE.md#real-weights-2026-12-10)).
  **Not verified:** Vulkan, LoRA and layout boxes on real weights, and an A/B of the hoisted Flux.2 latent and VAE code on Flux.2,
  Krea 2 and Lens. The schedule shift and Base's steps and CFG differ from BFL's current code on purpose; see the
  [comparison](../Research/FLUX3_KLEIN_ARCHITECTURE.md#shift-and-base-steps).

### Open Vision Banana

**State on 2026-12-02 (engine main `6f28f26ec`).** Two engine defects found by a matched-noise comparison with diffusers are fixed: LLM-style text encoders took the native FP8 GEMM on SM 8.9+ cards, which rounds every activation to E4M3 (on an RTX 4090 the 4B painted 0 bicycle pixels on COCO 000000065350 where the RTX 3060, the 4090 with `numerics.fp8Native=false` and diffusers painted about 21,000), and prompt padding rows sat at rotary position 1 where the Klein reference uses each row's own index. **4B, RTX 3060, engine `73dfae50a`:** against diffusers bf16 with the same noise (COCO 000000032887), person IoU 0.946 before the padding fix and 0.994 after, depth MAE 0.085 to 0.0056, normals 22.0 to 6.6 degrees; with diffusers' text features injected the DiT gives 0.997 / 0.0014 / 1.6 degrees, so the remaining gap is the FP8 text encoder's precision. 40 COCO val2017 images (`tools/ovb/build_coco_sample.py` ground truth, pycocotools 2.0.11): **mIoU 0.803** over five objects (person 0.865, car 0.829, bus 0.765, bicycle 0.702, dog 0.855; background 0.956). The earlier 0.779 used ground truth that is lost; the same engine scored 0.775 on the rebuilt ground truth before the padding fix. Speed on the 3060: 1.87 s/step resident against diffusers 0.43's 1.96; a new-prompt generation 54 s end to end against 66 s. **9B, RTX 4090, engine `a38c53732`, default settings:** mIoU 0.683 on the same 40 images (person 0.862, car 0.564, bus 0.770, bicycle 0.669, dog 0.550), 25 absent-class paints, no visible class missed; 0.70 s/step against diffusers' 0.69, peak 20.7 GB. With matched noise the 9B's DiT lane agrees with diffusers (mIoU 0.903 and 0.887 on two images) while the engine's own text features are 11.8% off on content rows: the fp4-mixed Qwen3-8B file's NVFP4 weights are 9.5% from bf16. **Update, engine `6551c8ec7` (PR #1514), RTX 4090:** with the FP8 Qwen3-8B text encoder (`nvidia/Qwen3-8B-FP8`, the default from alpha.455; `numerics.flux2Qwen8bEncoder` selects `fp8`, `fp8-l6bf16` or `fp4mixed`) the 9B scores mIoU 0.736 on the 40 images (person 0.864, car 0.639, bus 0.770, bicycle 0.681, dog 0.726), against 0.683 with the fp4-mixed file and 0.725 for diffusers 0.43.0 with the bf16 encoder on its own noise (person 0.864, car 0.595, bus 0.757, bicycle 0.737, dog 0.673). Different noise, one seed per image: read the engine as on par with diffusers. Absent-class paints: 26 for the engine, 25 for diffusers, 19 in common, so they are mostly the checkpoint's behaviour on this protocol. For the 4B on the same protocol diffusers scores 0.760 against the engine's 0.804 (RTX 4090, engine `b6bba04e1`, default settings; 0.803 on the RTX 3060). The 9B also runs on a 12 GB card by block streaming (RTX 3060: 11.85 s/step, 10.6 GB peak VRAM, about 36.5 GB of host commit). Added since the first build: instance segmentation (`--mode instance`, GrabCut bit-equal to OpenCV on synthetic inputs; ran on real 4B weights 2026-12-02, no metric recorded), release-folder detection by the release's `merge_manifest.json`, and a FLUX.2 LoRA mapper (maps all 190 units of the real LoRA file, 2026-12-02; intended effect unverified: the file has no trigger word; no LoRA generation run). Vulkan: one 4B run on the RTX 3060, mask IoU against CUDA 0.998 or better on the classes present. Through SwarmUI (2026-12-02, separate RTX 4090 instance, engine 2.0.0-alpha.455 from nuget.org, extension #59): one 640x480 depth generation of photo 000000009891 (28 steps, cfg 3.5) dispatched as the 9B, 169–191 s, output checked by eye. A stale cached model type makes Swarm refuse; extension #59 avoids that without clearing the cache. The sections below are the earlier record.

**Real-weight run on the RTX 3060 (2026-11-24): qualitative depth and normals, quantitative segmentation (our protocol).** Segmentation, depth and normals of a 1024x472 street photo (README prompts, seed 0, 28 steps, CFG 3.5, 4B zero-shot, fp32 shards narrowed to F16): segmentation 1024x464 in 1 min 48 s, 2.85 s/step, peak 11.4 GB of 12.3 GB on the card; depth 1 min 56 s; normals 1 min 53 s (unit length, mean 0.99999). Painted pixels: 98.8% within 40 of a legend colour or black. **Metric (our protocol, 2026-11-25):** 40 COCO val2017 images (`tools/ovb/coco_val2017_sample40.json`, seed 0, images with a person, car, bus, bicycle or dog of at least 2000 px), `hartsy vision -m open-vision-banana-4b --mode segment -p "person,car,bus,bicycle,dog"`, one legend, 4B zero-shot, 28 steps, CFG 3.5. GT from the instance polygons (crowds skipped); unlisted COCO things are ignored, unannotated pixels are background. **mIoU 0.779 over the five objects** (person 0.878, car 0.655, bus 0.756, bicycle 0.712, dog 0.892; background 0.957), pixel accuracy 0.966, all-background baseline 0.128 mIoU over six classes. Not the paper's protocol (paper: 27-class groups, legend ensembling, Cityscapes); the scores are not comparable to its 73.9. Not verified: whether these val2017 photos appear in the zero-shot training data. **Not done:** the 9B, the VAE posterior-mode check, the Klein 9B path.

**Built (earlier).** `FunAILab/Open-Vision-Banana` @ `558ea8a` (paper arXiv 2611.15844, code `OpenVisionBanana/OpenVisionBanana` @ `d457d3f`): full fine-tunes of FLUX.2 [klein] Base 4B and 9B
(`Flux2Transformer2DModel`, the base's config unchanged, fp32 diffusers shards) that answer a task prompt about a photo with a painted image. One model does semantic, referring and instance segmentation, relative
inverse depth, surface normals, editing and generation; the prompt selects the task. The engine serves them as the `open-vision-banana-4b` / `-9b` variants of the `flux2` recipe (`FineTuneOf` klein-4b / klein-9b: no
tensor tells them from their base, so the catalog id or a file/folder name carrying `ovb` selects them).

- **Run path:** the photo is VAE-encoded and appended to the token sequence as a reference (RoPE T = 10 + 10 i, one shared timestep), two-pass CFG against the empty prompt, 28 steps, guidance 3.5, the target is the photo's
  size (at most 1 MP, floored to 16). `Flux2EditPipeline`; the recipe pipeline sends the prompt through Qwen3's chat template verbatim. FP32 shards narrow to F16 on load.
- **Decoding:** `OvbDecoder` (legend snap with black as ignore, majority vote across legends, grouped merge with global class ids, depth = luma/255, normals with x negated) and `OvbPrompts` / `OvbLegend`. `OvbPerception` runs them through the image service and the vision service (`VisionService`, Segment / Depth / Normal).
  Instance segmentation (GrabCut) is not ported.
- **Catalog:** zero-shot averaged checkpoints `final_models/4B/zeroshot/checkpoint-87500-95000-w25` (15.5 GB) and `final_models/9B/zeroshot/checkpoint-coco86750-w25` (36.3 GB), shard sha256 pinned from the HF LFS oids.
- **Licence:** weights FLUX Non-Commercial, outputs covered; code Apache-2.0 (the release's `LICENSE`).
- **Evidence so far:** the real-weight runs above; [PARITY_VERIFICATION.md](PARITY_VERIFICATION.md#image-diffusion--see-model_status_imagemd-for-build-detail). Not done: layer-diff against `Flux2KleinPipeline`, the depth metric, the VAE
  posterior-mode check, the 9B, and the API vision route (the service route exists; the API is not exercised).

### Iris-Z

**Built, not yet run on real weights (2026-11-12).** Sperid Labs' FLUX.2 fine-tunes that generate an image and its
depth with one set of weights: Iris-Z-small (FLUX.2 Klein base 9B, Qwen3-8B text encoder) and Iris-Z-big (FLUX.2 Dev
without its guidance embedding, Mistral-Small-3). They are the `iris-z-small` and `iris-z-big` variants of the `flux2`
recipe, told from their bases by the `modality_in.weight` tensor, and have catalog ids of the same names. The weights
carry the **FLUX non-commercial licence**. Architecture and sources: [IRIS_Z_ARCHITECTURE.md](../Research/IRIS_Z_ARCHITECTURE.md).

- **Tasks** (`irisz.task` in the request's `Extra`, `--iris-task` on the CLI): `image` (prompt to image), `rgbd` (prompt
  to image, with the depth in `ImageResult.Depth`), `depth` (the init image to its depth map) and `paint` (an init image
  that is a depth map, to an image). Without the key the task is `depth` when an init image is set and `image` otherwise.
- **Defaults.** 50 steps, true CFG 4.0 (small) or 3.5 (big), 1024². Depth runs 4 steps with the last two clean-depth
  estimates averaged (`irisz.depth_steps`, `irisz.depth_seeds`); `irisz.resolution` picks the 512 or 1024 working size.
- **Output.** `depth` returns the depth rendered as the image (`irisz.depth_format`: `colours`, `depth` or `disparity`)
  and the log depth plane. `rgbd` returns the image plus the plane; the CLI writes `depth.png` beside the image and the
  API adds `depthPng`.
- **Weights.** The release is sharded (4 shards and 18.2 GB for small, 14 shards and 64.3 GB for big, BF16) with a
  `transformer.safetensors.index.json`; the recipe opens the set from any shard, the index or the folder. The
  `empty_prompt.safetensors` beside them conditions every run without a prompt, so those never load the text encoder.
- **Refused by name:** image-to-image and inpaint (the model has no noised-init task), an init image on `image` or `rgbd`,
  a named sampler on `depth`, and colour-coded depth maps as `paint` input. Regions, prompt scheduling and the refiner
  are not declared for these variants. LoRAs merge as for the FLUX.2 bases, untested.
- **Verified so far:** on tiny random weights on the CPU, one grid at the text's sigma reproduces the single-image
  FLUX.2 forward, each grid's sigma, modality row and position reach the output, and all four tasks run end to end
  without a prompt. Depth encoding, ensembles, working sizes and the schedule's `mu` match values worked out from the
  reference's formulas.
- **Not verified:** any real-weight generation, parity against speridlabs/iris-z-sdk (it was not run), the prompted
  CFG path (it needs the text encoder), CUDA and Vulkan, memory at 1024² (twice FLUX.2's image tokens), and Iris-Z-big
  at all: it has no quantized build, and its Mistral prompt is not padded to 512 tokens as the reference pads it.

### MOSS-Image

**Built (2026-10-16); first real-weight run on CUDA (2026-10-20).** Family id `moss-image` (SwarmUI class `moss-image`). OpenMOSS ships
Base and SFT as diffusers folders; pass the folder, any file in it, or the ComfyUI export's `diffusion_models` file
with `--model-path`. The catalog entries `moss-image`, `moss-image-sft`, `moss-image-int8` and `moss-image-sft-int8`
download Comfy-Org's single-file export (Base and SFT, bf16 and int8 ConvRot) with the side models the recipe uses
outside a full folder: the bf16 Qwen3.5-9B, its tokenizer and the small-decoder Flux.2 VAE. Only the Base bf16
combination has run on real weights (below); the SFT and int8 entries are unverified.
- **Smaller encoders.** `--text-encoder` also takes Comfy-Org's `qwen3.5_9b_int8_convrot` (9.7 GB) and, once the
  w4a8 pass is in, `qwen3.5_9b_w4a8_gptq` (7.3 GB). Their token embedding is `int8_tensorwise` with ConvRot and is
  gathered row by row from the packed table; their trunk linears stay int8 on CUDA and are widened to BF16 on backends
  without an int8 path. A tiny int8 encoder on CPU matches its own weights widened to BF16 bit for bit; neither file
  has run on real weights.
Architecture and sources: [MOSS_IMAGE_ARCHITECTURE.md](../Research/MOSS_IMAGE_ARCHITECTURE.md).

- **Defaults.** 50 steps, CFG 3, shift 5 on the training-grid schedule, block 22 skipped on the unconditional branch.
  Request extras `slg.*` and CLI `--slg-*` change the skip and add three-pass SLG.
- **Layout.** `<region:x,y,w,h> text` parts become OpenMOSS's compiled layout JSON (centre-origin pixel boxes, `yxyx`),
  the untagged prompt its summary caption. A layout JSON typed as the prompt passes through.
- **Speed.** The text side is built once per generation, the Qwen3.5 prefill runs on the device, SiTU-GLU and the
  modulated RMSNorm are fused kernels, and on CUDA all branches of a step replay as one captured graph.
- **Edits (reference images).** Up to three, from `ReferenceImages` and an init image in Reference mode, in the layout
  ai-toolkit's MOSS-Image edit LoRAs are trained on (`ostris/ComfyUI-MOSS-Image-Ostris-Edit`). Each image goes to
  Qwen3.5's vision tower behind a `Picture N:` block in both prompts and to the DiT as reference tokens. Default
  attention is cached keys/values (ai-toolkit's `kv_cache`); `reference.kv_cache=false` / `--reference-kv-cache off`
  is for a LoRA trained without it. The encoder must carry the vision tower (Comfy-Org's `qwen3.5_9b_*` files and the
  HF release do; OpenMOSS's `text_encoder/` and the GGUFs do not; `--vision-encoder` supplies one). The base model
  was not trained on references, so an edit needs an edit LoRA. Details in the
  [research doc](../Research/MOSS_IMAGE_ARCHITECTURE.md#reference-images-edits).
- **Colorize layout (alpha.383).** `reference.layout=colorize` (`--reference-layout colorize`) runs
  `sorryhyun/moss-image-colorize`, the one public LoRA trained with a reference: a single page between the image and
  the text on RoPE `r = 1` with its grid stretched onto the target, under the live timestep, its VAE copy at
  `1/reference.ref_scale` (2) per side, and no `Picture N:` label. Its defaults are the card's 30 steps on ER-SDE.
  Tiny-config parity against the numpy transcription; the real LoRA is the GPU handoff's §3b.
- **Verified so far:** tiny-config parity against the numpy transcription of OpenMOSS's ComfyUI module on CPU and on
  Vulkan (llvmpipe and an RTX 2060 SUPER), including step-graph replay, with edits in both attention modes; the
  Qwen3.5 image path (vision tower, splice, interleaved M-RoPE) against transformers on a tiny checkpoint; the
  schedule against SGLang's goldens; the device DeltaNet prefill against transformers on a tiny trunk; a synthetic
  end-to-end edit through the pipeline; detection, LoRA, layout, tokenizer and recipe unit tests.
- **Real weights, RTX 4090 (`cuda:0`), 2026-10-20** (Comfy-Org `moss-image-base-1_0-moss-image-base-bf16`, `qwen35_9b_bf16`
  with its vision tower, `flux2-vae_small`; base model, 30 steps, CFG 3, seed 7 unless noted):
  - `MossImageGpuParityTests` (8/8, incl. `Edit_MatchesReference` and `StepGraph_ReplaysEditBranches`), MOSS and reference
    CPU lane (79/79), `MRopeTests` (6/6), and `MossImageComponentTests` / `MossImageParityTests` on the colorize branch (32/32).
  - Text-to-image: on-prompt and coherent at 1024² via the CLI and via SwarmUI (same image, same seed). The CLI logged one
    async-allocation OOM that recovered.
  - Reference edits ("turn the bicycle blue", 1024²): cached, joint (`--reference-kv-cache off`), init-as-Picture-1 and
    two references all run and give coherent images. The base model does not follow the edit, as expected without an edit
    LoRA. The cached run fell back to eager execution after graph-instantiation OOMs. The per-layer cache-size and token-count
    log lines do not print at default verbosity, so those counts are unconfirmed.
  - Colorize (`reference.layout=colorize` with `moss_colorize_ref_v1`, 768² and smaller): the LoRA adds colour to some
    subjects (portrait, teapot, fox, anime) and not others (samurai, landscape, city, interior, ramen stay grey). A no-LoRA
    control stays grey on every subject. The layout runs up to 1792²; 2048² exceeds the 4096-token prompt limit because
    the vision copy is sized to the target.
  - Inpaint (`--init-image` + `--mask`, Auto mode, `--creativity`): the change stays inside the mask (mean difference inside
    about 4 to 28 units, outside 0.1 to 0.3). Visible repaints at creativity 0.9 include a teapot to gold, a fox to a wolf,
    an armchair to red and ramen broth to green. Creativity 0.4 to 0.8 barely changes the image, then 0.9 repaints it. The
    step from 0.8 to 0.9 is sharp.
  - **Still not verified:** the transcription against the torch module (`dump_moss_image_reference.py verify`), the
    Ostris node for edits and the colorize node, the real-weight numeric parity (`dump_moss_image_reference.py real` +
    `MossImageRealWeightTests`), a faithful edit with an edit LoRA, the no-reference A/B against the pre-#458 base, and
    the speed comparison with the Python pipeline.

### Ovis-Image

**Built (2026-12-09); one real-weight run on the RTX 3060.** Family id `ovis-image` (SwarmUI class `ovis`), catalog entry `ovis-image`
(ValidationPending): Comfy-Org's BFL-layout repack `ovis_image_bf16.safetensors` (14.7 GB, sha256 `eb3d9e1b...`), the Ovis2.5 language
tower `ovis_2.5.safetensors` (5.1 GB, `f453ee5e...`) and the Flux.1 VAE (`afc8e282...`). Apache-2.0. The DiT is Flux.1's block layout
(6 double + 27 single blocks, hidden 3072) with SwiGLU MLPs, an RMSNorm over the 2048-wide text features, no pooled-vector or guidance
embedder and text RoPE ids `[0, i, i]`; it runs through the shared `FluxTransformer` (`FluxConfig.OvisImage`). The text encoder is
Qwen3-1.7B (`LlamaStyleEncoderConfig.Qwen3_1_7B`), post-norm last hidden state of the diffusers template, first 28 rows dropped (so the
first kept row is the sentence's colon, as upstream), zero-padded to 256 rows. Defaults 50 steps, CFG 5.0, 1024x1024, true CFG
against the empty prompt, Flux dynamic shift. Only the BFL / ComfyUI single-file layout is read (the diffusers folder layout is refused by name).
- **Run (2026-12-09, RTX 3060 12 GB, CUDA, DiT block-streamed from host memory).** `hartsy image 'A neon sign that reads "OPEN 24 HOURS" above a rainy city street at night, photorealistic, 4k detail.' -m ovis-image --width 512 --height 512 --steps 4 --cfg 5 --seed 1`:
  141 s, 154 s and 144 s per step (steps 2 to 4, two forwards each; the host warned it would page: 18.3 GB wanted, 14.9 GB free), 12.5 min wall
  including load and text encoding, GPU memory 10.2 GB peak sampled (2.7 GB of it other processes). The image is a coherent red neon sign
  with letters that read approximately "OPEN"; four steps are too few to judge text rendering. No speed or VRAM comparison with the Python pipeline.
- **Run at 50 steps, RTX 3060 (2026-12-09, build `b18f3eef0`, CUDA).** Model-card prompt (text "OVIS-IMAGE"), `--width 512 --height 512 --steps 50 --cfg 5 --seed 1`:
  4.4 to 5.0 s per step for most steps (steps 22 to 25 slower, 5.8 to 9.2 s; other work was on the PC), 7.4 min wall including load and text encoding. The
  earlier 141 to 154 s steps came from the #1687 build with the host paging; this build places the DiT through `BlockStreamingScope`. The image is the
  model card's red, yellow and blue paint lettering reading "OVIS-IMAGE" (PNG sha256 `e4be148f...a4929f5`). Peak VRAM and the resident/streamed split
  were not recorded for this run (the sampler wrote nothing and the placement line is below the default log level).
- **Runs on the RTX 4090 (2026-12-09, PR #1687 head `2d95d7b0d`, CUDA, GPU Agent; logs and hashes on `box/ovis-image-results` commit `0106f047c`).** DiT resident
  (weights 13,989 MB, no `Ovis-Image streaming` line), `--cfg 5 --seed 1`:

  | Run | Size, steps | Prompt | Wall | Per step | Peak VRAM | Image, checked by eye |
  |---|---|---|---|---|---|---|
  | R1 | 512x512, 4 | "OPEN 24 HOURS" neon sign | 38.7 s | ~240 ms | 16,047 MiB | dark, blurry red sign; "OPEN" readable but smeared, "24 HOURS" absent (four steps) |
  | R2 | 1024x1024, 50 | model card, "OVIS-IMAGE" paint | 82.8 s | ~900 ms | 16,881 MiB | text reads correctly in red, yellow and blue impasto on white |
  | R3 | 1024x1024, 50 | "OPEN 24 HOURS" neon sign | 82.4 s | ~900 ms | 16,881 MiB | text reads correctly in pink neon on a rainy night street |

  PNG sha256 R1 `1673f370...cc3dfc`, R2 `0a1863f0...c2d5b9`, R3 `9ba0bcf3...284252`. These show the pipeline produces coherent, text-correct images at the real setting; they are
  not a parity result (different RNG and no upstream image to compare).
- **Not verified.** Real-weight DiT numerics against diffusers (the 14.7 GB DiT does not fit a 12 GB card in the
  reference, and the 4090 run had no upstream image; the layout is checked byte for byte instead, below), the text rows against `transformers.Qwen3Model` itself (4.41 on the host has no Qwen3),
  and on real weights: any named sampler or schedule, seamless tiling, the variation seed, LoRA (not wired), 1024x1024 on the 3060, the `BlockStreamingScope` build on the 4090,
  Vulkan and CPU runs, speed against the Python pipeline.
- **Follow-up run (2026-12-09, RTX 3060, #1690 build).** 256x256, 2 steps, CFG 5, seed 1, negative prompt "blurry, low quality": the second step took 133 s and the
  run finished (the non-empty negative encodes in the same encoder placement as the prompt). One tiny image from two steps; it shows the path runs, not quality.
Evidence rows: [PARITY_VERIFICATION.md](PARITY_VERIFICATION.md).

### Qwen-Image-Edit 2511

**Variant resolution (alpha.190).** Base, Edit and Edit-2509 are key-for-key identical. `QwenImageVariants` resolves
them from, in order:

- the 2511 marker tensor;
- SwarmUI's model class (`qwen-image-edit` / `qwen-image-edit-plus`) or `-m qwen-image:edit`;
- `modelspec.architecture`;
- as a logged last resort, the file name.

The base no longer declares `RefEdit`, and it refuses reference images by name. Auto init-image mode edits on an Edit
build. Edit v1 now uses ComfyUI's `TextEncodeQwenImageEdit` template (one unlabelled reference, vision copy at about
1 MP), not the Plus `Picture N:` form. **Unverified on real weights:** the v1 template and the Auto-mode edit path
still need a real-weight run.

Full edit conditioning e2e (`44.39-local`, 2026-07-10): suit-recolor + background-swap edits verified with subject identity preserved. THREE conditioning halves all live: (1) **Qwen2.5-VL VISION tower** (new `Qwen25VlVisionEncoder`, HF `visual.*` keys from the TE file, window-attention ViT + 2×2 merger) feeding vision tokens into the edit chat template via `Qwen25VlMultimodalEncoder` (sectioned M-RoPE [16,24,24]); (2) VAE reference latent appended as frame-1 tokens (was already built); (3) **timestep-zero split modulation** (2511 `index_timestep_zero`: ref rows modulated/gated at t=0 in all 60 blocks). ComfyUI edit-plus recipe: vision ref ~384² area, VAE ref ~1MP area, `Picture 1:` template, dynamic drop. Warm ~93s/20st @1024 F32 (**~1.05× of ComfyUI's 87.8s** — measured same-model baseline; the loop is GPU-compute-bound: 2 CFG forwards × 8400 tokens × 60 blocks × Q5 transient dequant). **Multi-image references** (`44.43-local`): Init Image + Prompt Images (≤3) → `Picture 1..N:` template blocks, per-ref frame-index RoPE, multi-ref VAE latents; verified with a 2-ref composition. Edit loop is drain-free (pinned ref tokens + per-step device concat). ⚠️ **All three halves above were built in the SwarmUI `QwenImageLoader`, which died in the DTO refactor** — the native `QwenImageRecipe` that replaced it built no vision tower, used the plain text-to-image template, hardcoded a single reference and never set `index_timestep_zero`, so from the refactor until 2026-09-11 every engine-path edit ran ref-latent-only at one image. **Re-verified on the engine path 2026-09-11** (`alpha.64`, `qwen_image_edit_2511_int8_convrot`, 4090, 512x768/20st/cfg4/seed 7): 2-ref merch composition (studio portrait + a synthetic logo) puts the logo on the subject's shirt with face, pose, hair, jeans, backdrop and lighting preserved; 1-ref and text-to-image on the same checkpoint stay clean. References now take their own rescales (~1 MP VAE, ~384² vision) instead of the request's output size, so single-reference output moved too. **F16 blocked for Qwen** (do NOT re-enable without a BF16 path): residual stream hits ±10M (needs 1/2048 damp), LN eps must scale by damp² for exactness (fixed, kept), but step-2 forwards still NaN deterministically — reference stacks run this model BF16.

### Anima

**Current state:** the FFN activations are exact erf GELU (`nn.GELU()`, as ComfyUI's Anima code). `numerics.animaExactGelu=false` selects tanh. Real-weight evidence: [PARITY_VERIFICATION.md](PARITY_VERIFICATION.md).

**Reference-guidance recommendations (measured 2026-10-31 on the RTX 4090; the 512² comparison runs use 10 steps, the 832×1216 sweep uses 30 steps, both seed 42):** the engine accepts strength from 0 to 4 and guidance from 0 to 20, with defaults of 1 and 4.5; these are the values that give clean output. Use the defaults: guidance 4.5 with strength 1. Guidance 8 and 12 at strength 1 are also clean. Guidance 20 at strength 1 gives banded, noisy structure. Strength 0 at guidance 4.5 gives a flat or noisy texture, and strength 0.25 to 0.5 keeps the composition with weaker identity. ComfyUI's Anima node fails the same way at the same settings, so the engine's failures match ComfyUI's in class. The ComfyUI outputs come from an external install, not this repo. Their RGB digests (MD5 of the decoded pixels) are: strength 1, guidance 4.5 `f4979d487b98290a5589247edaf77e28`; strength 1, guidance 20 `f4563614babef38520cff5bf7147ad98`; strength 0, guidance 20 `87543557784163243d0b58dcc0bfe2fc`; strength 0, guidance 4.5 `76599ed754a6485dc8832bfcd78ca43f`. We did not regenerate the ComfyUI outputs; the stored files match the digests above. On `main` (`bc4541187`, 2026-11-01, RTX 4090), our four cases differ from them pixel for pixel, by a mean absolute difference of about 24 to 100 per RGB channel. Each case keeps the same character: a clean robot at strength 1 and guidance 4.5, banding at guidance 20, and noise or flat texture at strength 0. The images are kept with the verification report, not in this repo. Strength 0 at guidance 1 is clean but has no reference identity.

**Stats logging (2026-10-31, build `c1f284ee`):** `diagnostics.animaDebugStats` logs the velocity at the first, middle and last steps on both paths; the reference path logs the combined velocity. The lines are `Info` level and the CLI shows only `Warning` by default, so pass `--set diagnostics.logLevel=Info` to see them. Plain, 4 steps: lines at steps 0, 2 and 3. Reference, 10 steps: combined lines at steps 0, 5 and 9.

**Per-step previews (2026-10-31, build `c1f284ee`):** `--preview-output` rewrote its PNG at each of 10 denoise steps on both paths: polling saw at least 10 distinct file states on each path.

**LoRA check (2026-10-31, build `c1f284ee`, RTX 4090):** [Haoming02/SuzuRena-Anima](https://huggingface.co/Haoming02/SuzuRena-Anima), file `animaSuzuRena.safetensors` (Apache-2.0, 91,860,344 bytes, sha256 `66dde10c9e18a208d32c20cc752727107d8666fc469dcaad5d9508814aa638ee`), trained for Anima Base-v1.0. It loads as KohyaGeneric with 280 layers and applies to 280 of 280 LoRA-targeted weights at weight 1.0 and 0.5 (512², 30 steps, `er_sde`, cfg 4.5, seed 42). At weight 1.0 the output visually matches the character in the LoRA's own sample (brown hair, white hair bow, white high-low dress, white pantyhose and heels). The same prompt without the LoRA gives a different character. The judgement is visual, on one image per setting; no quality metric is recorded.

**alpha.394:** the reference adapter path (`reference.adapter`, RefEdit) is built end to end: the adapter attaches as a gated LoRA, the reference K/V are cached and joined, and the guidance and corrections run on the device. It is verified on the CPU. Its GPU parity against the ComfyUI dump passed on `c1f284ee` (`AnimaReferenceParityGpuTests`, 1 of 1, CUDA). No reference-path A/B is recorded yet. **alpha.393:** ComfyUI configures the single-file checkpoint's RoPE NTK scale as `(t 1, h 4, w 4)` (it was the diffusers default `(2, 1, 1)`), so every Anima image changes. The reference DiT path passed its ComfyUI parity run on `c1f284ee` (alpha.394 above); the full 512 generation comparison was recorded on an earlier build and not re-run. The `anima` regression rows were re-recorded on a GPU on `c1f284ee`: digests equal to `7b695821` (the pre-hook head), and SSIM 0.972 and 0.909 against `e4e197f6d`, inside the bounded 0.90 gate. ComfyUI-format LoRAs now map every attention and modulation module (they had applied only the MLP layers). Clean on-prompt anime @512 on the 3060 (Qwen3-0.6B embeds). **CLI catalog-path verified 2026-07-21**: `hartsy image -m anima --width 512 --height 512` (circlestone-labs/Anima `anima-base-v1.0`), `CliDrivable=true`. ~~**Caveat**: `--width 1024 --height 1024` hung with zero denoise progress after 5 minutes on the 4090~~ — **RESOLVED 2026-07-27, and it was never a hang.** Root cause: `AnimaBlock` ran its entire glue layer as host `float*` loops, costing **792 D2H syncs per step** (= 14 host round-trips × 28 blocks × 2 CFG passes). At 1024² the token count is 4× that of 512², so the same per-step stall simply looked like a hang. Ported to `IBackend` ops following the `Krea2Block` precedent (fused `LayerNormModulate`, `GatedResidualLastDim`, `backend.ApplyRope`, `backend.RmsNorm`) plus an in-place `Backend.GuidedEulerStep` at the pipeline level: **3 syncs/step; at 512²/20st warm step 519 ms, generation 12.0 s**. Verified at the exact previously-"hanging" configuration — **1024², the family-default 20 steps**, cfg 4.5 + style-negative, on the **3060**: completes in **50.2s wall-clock, 2.15s/step, 3 D2H syncs/step**, quality-gate clean (1/1) and visually correct (on-prompt astronaut on a horse). The 12 GB card now does at 1024²/20st what the 4090 could not finish in 5 minutes. *(All figures are a Debug build; the ratios are same-build before/after.)* Quality gate clean, statistically matched (PSNR 30.8 dB, FP-reassociation drift, not bit-exact). **Numerical parity:** the reference DiT path is checked against ComfyUI in `AnimaReferenceParityGpuTests` (CUDA), and the text adapter in `AnimaTextAdapterParityTests` (Integration, needs the dump). **Prompt-adherence finding**: at the catalog default `--cfg 1.0` (guidance-free) with no negative prompt, "an astronaut riding a horse" rendered neither subject (two unrelated anime-style figures) — this is NOT a wiring/conditioning bug: a "red apple on a wooden table" sanity check at the same cfg=1.0 DID render a correct red apple (conditioning reaches the transformer), so cfg=1.0 is simply too weak to lock in a multi-subject/out-of-style prompt. Re-tested at `--cfg 4.5` with `-n "anime, illustration, cartoon, abstract"` (seed 42, 512²): clean, correct astronaut-on-horse. Recommend cfg≈4-5 + a style-negative prompt for prompt-faithful (non-anime) generations; cfg=1.0 is the guidance-free anime-native mode.

**RoPE refactor (2026-10-19, branch `claude/shared-rope-core`, PR #450).** `AnimaRope` now keeps its device tables in `RopeTableCache` through a float host writer, so the Anima math is unchanged. Host tables and device rows match the pre-migration implementation bit for bit across 90 hidden-size, NTK-scale, theta and grid cases (a temporary check, removed). **Real-generation A/B passed identical** on an RTX 4090 (2026-10-19, `tests/regression-ab.sh --tag rope --filter anima --reps 2`, `origin/main` e28ac6ae vs `dbb7bc93`). All three seeds have equal pixel digests (SSIM 1.000000), step time is 96 → 96 ms, and wall time is 5.76 → 5.74 s at 512², 20 steps, CFG 4.

### Lumina-Image 2.0

Clean on-prompt mountain-lake @512 (53s). Needs the DIFFUSERS-format weights (`Alpha-VLLM/Lumina-Image-2.0` transformer+vae), not the original AlphaVLLM single-file. **Swarm-wired 07-10** (`Lumina2Loader`, live Gemma-2-2B `hidden_states[-2]` encode). **Perf round 07-10 (`44.44-local`): warm 17.7s** — GPU-resident block rewrite + prompt-cached context refiner + rope caches + device glue; coherent, visually verified. Core detection trap: the diffusers transformer matches `isOmniGen` → fix via `EditModelMetadata type=lumina-2`. **CLI catalog-path wiring 2026-07-21** (`hartsy image -m lumina2`): confirmed sharp, on-prompt astronaut-on-horse @1024/30st. Two findings along the way: (1) `Comfy-Org/Lumina_Image_2.0_Repackaged`'s single-file bf16 repack ships the ORIGINAL AlphaVLLM key naming (`t_embedder.*`, no `time_caption_embed` prefix) despite this doc's and `Lumina2CheckpointConverter`'s own claim that "diffusers and ComfyUI single-file distributions both use the same key naming" — verified false by inspecting the file's safetensors header directly; do not use that repack. (2) `Lumina2CheckpointConverter.LoadAndConvert` only ever loaded a single file, so the real 2-shard `Alpha-VLLM/Lumina-Image-2.0` diffusers weights couldn't load either — added multi-shard-safetensors merge support (detects a sibling `*.safetensors.index.json`), changed its return type to `IReadOnlyList<SafeTensorsLoader>` (updated `Lumina2Recipe` and the then-existing generation-test call sites). `CliDrivable=true`.

### Chroma

Clean on-prompt astronaut-on-horse @512 (painterly/ink style). Transformer numerically verified vs diffusers (corr ≥0.999 all components). The earlier noise was a bad experimental checkpoint (symlink → `do_not_use/…exp`); re-pointed. **CLI catalog-path re-verified 2026-07-21** (corrects an earlier insufficiently-scrutinized pass that accepted an off-prompt vintage-rider-in-a-hat image with no astronaut/spacesuit at all — caught on adversarial re-check, same weak compound-subject-binding pattern as AuraFlow): the terse prompt `"an astronaut riding a horse"` at this family's default cfg reproducibly yields that same off-prompt sepia/vintage rider — **not coherent**. Needed an explicit compositional prompt (`"a photo of an astronaut sitting on top of a brown horse in a green field, wearing a white spacesuit and helmet"`) + a negative prompt (`text, watermark, vintage, sepia, old-timey, painting, illustration, cowboy, historical, hat`) + cfg 7.0/30st to reliably bind both subjects — confirmed correct (astronaut in white suit + reflective-visor helmet + flag patch, clearly seated on a brown horse in a green field). `hartsy image -m chroma` now points at `Comfy-Org/Chroma1-HD_repackaged` (`split_files/diffusion_models/Chroma1-HD-fp8mixed.safetensors`, switched from the very slow `silveroxides` host; byte-different, functionally identical fp8-mixed weights). `CliDrivable=true` given the escalated-prompt path is genuinely correct, but the terse default is not — see the catalog comment for the exact prompting requirement. **Multi-GPU (2026-08-05)**: DiT block-range sharding verified — `ChromaDitShardingTests` bit-exact in both regimes, `ChromaDitShardingEngineTests` on real Chroma1-HD fp8 (25/32 split, cfg=5 dual pass, SSIM 0.8797, drift 0.00 GB); note sharding disables Chroma's default-ON step graph (logged — sharding is mutually exclusive with step-graph/step-cache/streaming by design); TE/VAE placement wired (2026-08-04 wave), awaiting checkpoint verification.

### Krea 2 Turbo

Sharp photoreal astronaut-on-horse @1024, 8-step (std 66.5, grid 0.042). Impl fully cross-checked vs ComfyUI `krea2/model.py` (RoPE/modulation/sigmoid-gate attn/text-fusion/scheduler all match). Fix: `Krea2CheckpointConverter` renamed fp8 `.weight` keys but not their `.weight_scale` companions → scales dropped → weights ~250-900× too large → noise; added a scale-suffix pre-pass. Base/CFG path shares the same converter+transformer (untested; CFG anchoring `Krea2Pipeline.cs:100` validation-pending). **CLI catalog-path verified 2026-07-20**: `hartsy image -m krea2` (the `ModelCatalog.Assets`-driven auto-download path, distinct from the `--model-path` verification above) confirmed end-to-end — coherent photoreal fox-in-snow @1024, 8-step; `CliDrivable=true`. **Multi-GPU (2026-08-05)**: DiT block-range sharding verified end-to-end on 4090+3060 (`Krea2DitSharding{,Vram,Engine}Tests`, e2e SSIM 0.8787 vs unsharded, 2026-08-03 — the first sharded diffusion model); TE/VAE placement not yet ported for this family (see MULTI_GPU_COMPONENT_PLACEMENT.md's remaining-unported list). **Component overrides (2026-09-10)**: the first recipe to close `TODO(E-IMG-4)` — `ImageRequest.Components` Qwen/VAE picks are honored through `ModelFileLocator.Require` instead of always taking the pinned side model, and the side models auto-download when absent (`downloadIfMissing: true`, the precedent `LtxVideo2Recipe` set, matching SwarmUI's own `RequireClipModel`). `SideModels.Qwen3VL_4B` moved to the flat `text_encoders/qwen3vl_4b.safetensors` SwarmUI's Comfy backend downloads under the same SHA, so the file is shared rather than fetched twice — the `Krea2/` subdir it used to sit in matched nothing on either side. Note `Qwen3VL_8B` still sits under `Ideogram4/` and has the same mismatch against SwarmUI's flat `qwen3vl_8b.safetensors`; not changed here.

### Kandinsky 5.0 Lite

Sharp on-prompt snow-leopard-on-peak @512 (std 90, grid 0.084), 64s on 4090. 3 fixes: OOM (12GB BF16 cast to F32 → cast to **F16** instead, fits 24GB), then BLANK (F16 fixed weights-not-applied), then NOISE = **`CudaBackend.LayerNorm` F32-input path didn't cast F16/BF16 affine weights** → text_proj/pooled_proj collapsed to ~0 → conditioning dead (same dtype-mismatch class as GroupNormSilu; GENERAL fix). Block was already GPU-resident. **CLI catalog-path verified 2026-07-21**: `hartsy image -m kandinsky5` (`kandinskylab/Kandinsky-5.0-T2I-Lite-sft-Diffusers`, single-file `transformer/diffusion_pytorch_model.safetensors`, 12GB), sharp on-prompt astronaut-on-horse @1024/50st. `CliDrivable=true`.

### Boogu-Image 0.1 Base

Sharp photoreal astronaut-on-horse @1024-cfg (std 97.8, grid 0.038), **~6 min** (under the 10-min bar). Qwen3-VL-8B final-hidden-state conditioning (Boogu T2I system, no drop) + Flux VAE. Fixes: VAE bare-ldm key remap (`ConvertVaeKey`) + **GPU-residency rewrite of the 8 double-stream blocks** (CPU glue `LuminaRmsNormZero`/`AffineScaleShift` → GPU ops; GPU util 7%→72%; single blocks were already GPU-resident). **CLI catalog-path verified 2026-07-21**: `hartsy image -m boogu` (`Comfy-Org/Boogu-Image`, `boogu_image_edit_fp8_scaled.safetensors`) — deliberately the EDIT checkpoint, confirmed to run cleanly as plain T2I when no reference image is passed (same transformer, edit conditioning slots simply unused); sharp on-prompt astronaut-on-horse-on-Mars @1024/25st. `CliDrivable=true`; `Sha256` left unpinned (local file's hash didn't byte-match the current upload, ~18MB size delta — likely a version bump upstream).

### Boogu-Image 0.1 Turbo

Sharp photoreal astronaut-on-horse @1024, 4-step tg=1.0. Shares Base's config/TE/VAE/converter. Perf grind 2026-07-09 (`alpha.44.22-local`): warm **48.9s→3.26s vs ComfyUI 2.54s (1.28×)**, Base **~6min→26.5s vs 17.8s (1.49×)** — round 1: device RoPE port (OmniGen2Rope.Apply was a host loop draining Q/K per block), cached rope tables + context-refined caption, drain-free GuidedEulerStep, KEEP_MODELS + loader TE prompt cache w/ evict staging; round 2: cuDNN head-dim gate widened to admit D=120 (fused flash attention now engages), allowF16 on both block SDPAs, packed-latent loop (bit-equality unit-tested). Swarm routing unblocked via `EditModelMetadata type=boogu` (stale cached metadata — core already had the detector).

### ERNIE-Image

Sharp full-contrast astronaut-on-horse @512-cfg (std 60.9, grid 0.069). 4 bugs fixed: flat-black (BF16-BN-cast NaN), SDPA mask-drop (general fix), VAE banding (non-tiled decode), and the WASHOUT = `CudaBackend.GroupNormSilu` F32 path didn't cast BF16 affine weights → wrong VAE GroupNorm → 4-5× low contrast. Transformer was byte-perfect on a std-ratio diff. See PARITY §ERNIE. Perf grind 2026-07-08 (`alpha.44.19-local`): warm 1024²/20 steps **49.6→~20.3s vs ComfyUI 24.0s** — step-invariant 77 MB attention-mask/RoPE/text-proj caches, masked cuDNN flash SDPA (`allowF16`), drain-free GuidedEulerStep loop, TE prompt cache + KEEP_MODELS, device unpatchify/rgb. Seed-777 A/B clean. **CLI catalog-path verified 2026-07-21**: `hartsy image -m ernie-image` (Comfy-Org/ERNIE-Image), `CliDrivable=true`.

### HiDream i1 Dev

Sharp photoreal astronaut-on-horse @1024, verified full 25-step. Residency round 1 (07-10): ~29s/step → **~1.4s/step (≈20×)** — GPU MoE gate+combine kernels (`dit_moe_topk_gate_f32`/`dit_row_gated_accum_f32`), device attention glue (flat-QK-norm caveat: norm precedes head-split), GPU rope + sig-cached Precompute, KEEP_MODELS + quad-encoder prompt cache. **1024²-CFG unblocked 07-11** (activation-memory pass: x_embedder leak fix + 48-latent VAE tiles + post-decode TrimMemoryPool) — official bench row landed on `44.71-local`: **warm 44.0s ×3 flat (25st/cfg5), peak 20.6 GB, coherent** vs Comfy 35.2s = 1.25×. 2 bugs found via numerical diff vs diffusers `transformer_hidream_image.py`: (1) **caption_projection loaded only 2 of 49** (`CaptionChannels.Length`) → every Llama layer through `caption_projection[0]` + T5 through `[1]` = garbage conditioning (brown cloud); fix = load all 49, per-block `caption_projection[i]`, T5→`[-1]` (`t5_proj` relL2 17.86 pinned it). (2) **FFN inner-dim** computed `4·hidden=10240` vs weights 6912/3584 → SwiGLU buffer overflow; fix = derive from `w1.Shape[0]`. GPU-residency block rewrite (52→29s/step). 1024-CFG path functional (smoke-tested). Caveat: intermittent fp8-load flake under memory pressure — retry. **CLI catalog-path verified 2026-07-21**: `hartsy image -m hidream` (Comfy-Org/HiDream-I1_ComfyUI `hidream_i1_dev_fp8`), `CliDrivable=true`.

### OmniGen 2

Coherent astronaut-on-horse @512-nocfg AND @1024-CFG. All 3 bugs (wrong subject, blocky bottom-third, 1024-CFG illegal-address) were ONE root cause: `ComputeFfnInnerDim` used Llama `8/3·dim`=6912 but the checkpoint FFN weight is `4·dim`→10240 → SwiGLU buffer overflow (out-of-bounds GEMM writes corrupted tail image tokens + adjacent memory). Fix = `4·HiddenSize`. Found via numerical diff vs cloned `VectorSpaceLab/OmniGen2` (attn matched 0.009, MLP-out bottom rows 1.0). Precomputed embeds were fine.**Swarm-wired 07-10** (`OmniGen2Loader`, live Qwen2.5-VL-3B encode with ComfyUI-template parity). **First bench 07-10:** warm 90.5s vs ComfyUI 13.0s (7.0×), pre-optimization. **Perf pass 07-18 (`alpha.54→60`): warm 132.6s (re-benched baseline — a regression had crept in) → 19.21s (6.90×), vs ComfyUI 13.0s = 1.48×; coherent, stable, peak 19.5GB.** Levers: device RoPE (host `rope.Apply` Q/K-drain → `WanRopeInterleaved` cached tables; util 29→77%, THE 4× win) + drain-free loop (patchify-once + `ForwardPacked` + `GuidedEulerStep` + device unpatchify — removes per-step D2H AND the cpu-glue-async-race crash) + F16 activations/cuDNN-SDPA. **Fixed a cross-model bug:** `DiTUtils.ConcatAlongSeqDim`/`SplitAlongSeqDim` were F32-hardcoded → 2× OOB read on F16 buffers = the intermittent F16 segfault; made dtype-aware. Then device Concat/Split (backend.Concat + SliceRows) → 19.21s, forward now fully device-resident. Remaining path to <13s (project-scale, blocked by variable-length CFG text) = text-padding+masking to enable CUDA-graph the now-all-device per-step forward (`DitStepGraph`) + device Concat/Split. **EDIT path shipped 07-16**: reference-image editing e2e-verified on the 3060 (red apple → green apple @512², 20 st, tg=5/ig=2, table/background preserved; 118s pre-optimization). Transformer grew the full ref stack (`ref_image_patch_embedder` + 2 modulated `ref_image_refiner` blocks + `image_index_embedding[j]` folded into the embedder bias) with upstream `pe_shift` 3-axis positions (`[text, ref_0..N, noise]` joint stream); `EditFromEmbeddings` runs the reference triple-pass dual guidance `pred = uncond + ig·(refPred − uncond) + tg·(cond − refPred)` (cond = pos text + refs, refPred = NEG text + refs, uncond = neg, no refs — shared combine `CfgHelper.ApplyDualCfg`, algebraically identical to Boogu's) + the reference `dynamic_time_shift` (≡ sigma shift `m = sqrt(latent_h·latent_w)/40`) + single-slot ref-latent cache with encode-before-DiT-preload staging. NOTE upstream edit conditioning is TEXT-ONLY through the mllm (vision tokens are the separate chat pipeline's) — refs enter solely as VAE latents. Extension: `OmniGen2Loader` edit branch (Init Image + Prompt Images ≤5, `align_res` output sizing, IP2P CFG 2 → image guidance, default 2.0) — that loader died in the DTO refactor; `ImageRequest.InstructPix2PixCfg` → `imageGuidanceScale` re-wired natively 2026-08-07 (`OmniGen2RecipePipeline`, default 2.0; CLI `--ip2p-cfg`). **CLI catalog-path verified 2026-07-21**: `hartsy image -m omnigen2` (`Comfy-Org/Omnigen2_ComfyUI_repackaged`, `omnigen2_fp16.safetensors`), coherent on-prompt astronaut-on-horse @1024/28st. `CliDrivable=true`.

### Ideogram 4

e2e coherent + prompt-faithful (structured-JSON prompt), visually verified. Perf grind 2026-07-08 (`alpha.44.7-local`): warm 1024²/20 steps **19.5s vs ComfyUI 17.0s (1.15×; was 2.5×)** — step-invariant conditioning caches, cuDNN flash attn @ head_dim 256, `numerics.ditF16` (o/w3 1/64 sandwich damp), drain-free loop, banded-im2col full-res Flux.2 VAE decode, KEEP_MODELS + prompt cache. **CLI catalog-path verified 2026-07-21**: `hartsy image -m ideogram4` (Comfy-Org/Ideogram-4), `CliDrivable=true` — requires a structured-JSON caption as the prompt (e.g. `{"high_level_description":"...","style_description":{...},"compositional_deconstruction":{"background":"...","elements":[...]}}`); a plain-text prompt is fed verbatim and produces off-prompt output with hallucinated watermark-style gibberish text (the model's own training-data bias, not an engine bug — see Ideogram4Recipe's own runtime warning). **Low-VRAM 2026-07-27**: the recipe's old unconditional ">= 20 GB free VRAM or refuse" gate (both 9.3B DiTs resident for asymmetric CFG) is now enforced **only** when streaming is unavailable (`vram.lowVram=off`, or a non-CUDA backend). `Ideogram4Pipeline` block-streams both transformers via two independent `BlockStreamingController` windows, so the resident set is ~560 MB of shared weights plus the prefetch window. **Verified running on a 12 GB RTX 3060** — 19.7 GB needed (17.1 GB weights + 2.5 GB activations) against 9.2 GB available; completes at 1024²/20st in 205 s with peak **5.1/11.6 GiB** and 0 D2H syncs/step (a per-step pool trim on the streamed path holds it flat; without it the retained stream-ordered pool climbs to the full 11.6 GiB for no speed gain). That old gate is why the 2026-07-26 sweep recorded `OOM²` for Ideogram 4 on the 3060: it never attempted an allocation (1 s, 82 MiB peak) — a policy refusal, not a capacity failure.

**INT8 in F16 (2026-12-10, RTX 4090).** The INT8 routes ignored the F16 damp factor until #1764, so F16 images were normal but further from F32 than they should be.
With the fix the mean pixel difference from F32 falls from 4.704 to 2.896 and from 21.662 to 7.315 on two prompts (1024x1024, 20 steps). It is not parity: single pixels still
differ by up to 243 of 255. Numbers and limits: [PARITY_VERIFICATION](PARITY_VERIFICATION.md).

### Ideogram 4.6 dev

**Built (2026-12-09), run on real weights (2026-12-10).** A variant of the Ideogram 4 family: the same transformer plus a projection for
reference images, no unconditional transformer, 12 steps without guidance. Catalog entry `ideogram4.6-dev` (ValidationPending). The
weights are gated and non-commercial; offering the model to others through an API needs an agreement with Ideogram, so there is no
mirror. Architecture, layouts and licence: [IDEOGRAM_4_6_ARCHITECTURE](../Research/IDEOGRAM_4_6_ARCHITECTURE.md).

- **Use.** `hartsy image "<prompt>" -m ideogram4.6-dev`. A plain prompt or a JSON caption works. `--reference-image` (repeatable) edits or
  combines images; snapback then restores the pixels the edit did not change (`--snapback off` keeps the raw output).
  `--magic-prompt <folder>` first expands the prompt into a JSON caption with Ideogram's LoRA on the Qwen3-VL-8B encoder. On the RTX 3060 (2026-12-15) the real INT8 encoder and the real LoRA wrote a coherent caption for "a fox reading a newspaper on a park bench in autumn". It follows the prompt and adds a second fox, a jogger and pumpkins that the prompt does not ask for. The 4090 runs of 2026-12-10 wrote captions whose text was not checked.
- **Checkpoints.** The INT8 ConvRot file (the catalog's) and the bf16 file ran. The fp8, nf4 and split-attention layouts are tested on
  tiny files only.
- **RTX 4090** (INT8, 12 steps, 2026-12-10): 14 to 16 s for a 1024x1024 image or a one-reference edit with the files in memory, 40 s at
  2048x2048 (peak 21.5 GB). Real step time at 1024x1024: 370 ms on INT8, 745 ms on bf16. A first bf16 run takes 113 s, 75 of them
  reading and uploading the transformer. Both files stay resident at 1024x1024.
- **RTX 3060** (INT8): 512x512 and 1024x1024 images and two edits came out right or as on the RTX 4090. No usable speed figure: the
  disk was busy.
- **Against Ideogram's code** (2026-12-10): two whole 512x512 edits from the same noise and INT8 weights match at 49.4 and 45.4 dB
  ([numbers](PARITY_VERIFICATION.md)). At 512x512 the horse edit came out fully white in both our output and Ideogram's code. The partly white horse (dark mane, tail and lower legs) was seen only at 1024x1024, seed 4201, and is **open**: it is not measured against Ideogram's code.
- **Not run:** Vulkan, ComfyUI side by side, 4096x4096, SwarmUI.

### Flux.2 Klein 4B

Clean astronaut on CUDA. **Vulkan, RTX 3060 12 GB (2026-11-21):** the BF16 checkpoint (`flux-2-klein-4b.safetensors`,
`qwen_3_4b.safetensors`, `flux2-vae.safetensors`), 512², 4 steps, seed 1234, gives a clean astronaut-on-horse that
matches the CUDA image by eye; no pixel metric against CUDA or a reference implementation was taken. Engine build of
that run: a CLI output from `main` `055a00238` with the Vulkan and Diffusion assemblies of
[#1047](https://github.com/HartsyAI/HartsyInference/pull/1047) copied in; the commit those two assemblies were built
from was not recorded. The same PNG (sha256 `f1f247487a11a50b…`) came from a CLI built at `e418dfa71`, and from that
output with the Vulkan assembly and `matmul_coopmat2.spv` of
[#1055](https://github.com/HartsyAI/HartsyInference/pull/1055) swapped in. Step-graph
capture does not fit this card on Vulkan (it retains 4.3 GB of intermediates beside 7.4 GB of weights), so every
generation logs one capture out-of-memory warning and reruns that step eagerly; the output is unaffected. Not run on
Vulkan: 1024², img2img, inpaint, regions, LoRA, the GGUF checkpoint, a card where the capture fits.

### Flux.2 Klein 9B

**Runs on real weights (2026-12-10, RTX 3060 12 GB, CUDA, PR [#1739](https://github.com/HartsyAI/HartsyInference/pull/1739)).** Two builds of the
`flux2` recipe, `klein-9b` (step-distilled) and `klein-base-9b`, with the Qwen3-8B FP8 text encoder.

- **Licence:** FLUX Non-Commercial License v2.1. Testing and research are allowed. Production use, or serving it to end users, needs a paid BFL licence, so
  it must not be hosted commercially. BFL's repositories are gated: the catalog points at them, so accept the licence there and set a Hugging Face token, or
  place the files in `Stable-Diffusion/Flux2` yourself. `Comfy-Org/Flux-2-Klein-9B` carries only text encoders and the VAE.
- **Which build a file is:** both files have the same 201 BF16 tensors (names and shapes) and no metadata. The catalog id, a `flux.2-klein-base-9b` hint, or
  `base` in the file name selects the base build; a renamed base file without a hint runs as the distilled one, 8 steps without guidance.
- **Pipeline:** `Flux2EditPipeline`, the counterpart of diffusers' `Flux2KleinPipeline`: empirical-mu schedule, masked prompt padding, true CFG against the
  empty prompt (a negative prompt replaces it), and block streaming.
- **What it has that Klein 4B does not:** reference editing with one photo; the output is the photo's size, at most 1 MP. An init image sent without a mode
  (SwarmUI's Init Image) is therefore a reference edit here, with its creativity ignored, where Klein 4B starts from the noised photo.
- **What Klein 4B has that it does not:** strength-based image-to-image, inpaint, regions, seamless tiling, variation seed and the refiner (refused by name),
  and per-step prompt scheduling (`<alternate:>` and `<fromto:>` collapse to their first value). `<segment:>` refinement needs inpaint, so it is
  refused too, as is a `<region:>` or `<object:>` tag, before anything loads. That includes prompts whose refinement would have been skipped (no CLIPSeg
  model, no match), which used to return the unrefined picture. Adding image-to-image and inpaint is a [ROADMAP](ROADMAP.md#6-diffusion--acceleration) item.
- **Speed (1024², 26 of 32 blocks streamed, through the HTTP API).** Denoise and decode: distilled 24.5 s at 4 steps and 46.4 s at 8; a 4-step edit 39.8 s;
  base 547 s at 50 steps and 313 s at 28, CFG 4 (two passes a step). A new prompt adds about 47 s for the text encoder. Highest `memory.used` on the card
  11,273 MiB. The process commits about 31 GB of host memory and the 48 GB host was short of RAM during these runs, so they are slow-side times.
- **Pictures, checked by eye:** the cat-sign prompt (both signs spelled correctly on both builds), a portrait on both, and an edit that recoloured a coat and
  left the rest alone. `hartsy image -m flux2-klein-9b` gives the portrait pixel for pixel as the HTTP API does.
  The base cat picture has a one-pixel light frame on all four sides; the base portrait and the distilled pictures do not. Cause not traced.
- **Not run:** Vulkan, a LoRA on real 9B weights, SwarmUI, BFL's fp8 files, the KV-cache variant, more than one reference, a card that holds the whole DiT.

### Flux.2 Dev (32B)

✅ **FIRST E2E 07-10** (`44.48-local` + extension): sharp on-prompt astronaut @1024²/20st, warm **52.6s** (peak 23.3GB; step-graph capture OOMs → eager fallback; **ComfyUI baseline 54.37 s (07-18, via city96 GGUF node) → 0.97× ~tied/faster**, `image_python_baselines_2026-07-18.md`). Q4_K_S GGUF native (converter fused-weight splits are now quant-block-aligned via `DType.ComputeByteCount`; loader GGUF branch mirrors QwenImageLoader; BF16 embedders/modulations → F16). Mistral-Small-3 TE live: tekken tokenizer via `ErnieTokenizer` + `ByteLevelCodec` on the official HF tokenizer.json (id-exact vs reference), ComfyUI `[SYSTEM_PROMPT]…[INST]…[/INST]` template spliced as raw special ids, taps [10,20,30], TE↔DiT swap staging. **3 bugs fixed**: (1) loader Qwen-tokenized all variants → Mistral vocab overflow; (2) `MistralSmall3.RopeTheta` was 1e6, real = **1e9**; (3) THE noise bug — a stray **fp4_mixed** TE under the canonical name in `Models/text_encoders/` shadowed the fp8 file (nvfp4→F16 dequant crushes the BOS-row activation outliers → garbage conditioning); canonical name now pinned to `mistral_3_small_flux2_fp8.safetensors`. **Model-switch NRE FIXED — validated 07-11 on `44.71-local`**: Dev→Krea2-Turbo→Dev in one process, all three gens coherent, zero NRE / finalizer-cleanup lines; the switch back INTO Dev also completed (121.8s incl. reload — the feared VRAM-reclaim OOM did not reproduce). Warm 28-st gen 73.9s = 2.64 s/step (same rate as the 52.6s/20-st first e2e; eager loop, step graph opt-in). Benign recurring warning: the 1017 MB VAE-decode alloc logs an async-OOM + sync retry beside the resident DiT, then succeeds. Klein Q4_K_S GGUF also verified coherent. **CLI catalog-path gap found + fixed 2026-07-21**: this GGUF support described above lived only in the (older, separate) SwarmUI extension loader — the native Engine's `Flux2Recipe.Construct` (this repo, `refactor-engine-layout`) had no `.gguf` branch at all and threw a JSON-parse error trying to read a GGUF file's binary header as a safetensors header. Ported the same GGUF-loading pattern already used by `HunyuanImageRecipe`/`QwenImageRecipe` (`GgufModelLoader.Load` + `RelabelRank2ToPyTorchOrder`, `Flux2KeyMapper` already existed and just needed wiring in); also fixed a second bug the port exposed — the pre-existing BF16→F16 cast loop unconditionally cast every non-F32/F16 tensor, which now includes GGUF-quantized (Q4_K) tensors that `Tensor.CastTo` rejects (needs `GgufDequantizer` instead) — narrowed the cast to BF16 only. `hartsy image -m flux2` now verified end-to-end: sharp photoreal astronaut-on-horse @1024/30st (`city96/FLUX.2-dev-gguf` Q4_K_S). `CliDrivable=true`.

### Hunyuan Image 2.1

**Glyph text (ByT5), 2026-11-03, built, not real-weight verified.** Quoted prompt text now runs through
Glyph-ByT5-small into the DiT's second text stream, as ComfyUI does (`HunyuanImageGlyphText`, `ByT5Tokenizer`,
`T5TextEncoderConfig.ByT5SmallGlyph`, side model `ByT5SmallGlyphXl`, loaded on the first quoting prompt). A prompt
without quotes runs exactly as before. Covered on CPU by tokenizer, quote-rule, preset and stream-wiring tests; the
rendered text on real weights is not yet checked.

✅ **FIRST E2E 07-10** (`44.52-local`): sharp 2048²/20st/cfg3.5 astronaut, warm **~50.0s** (**ComfyUI baseline 48.08 s → 1.04× MATCHED**; 07-18 A/B on `alpha.61`: F16 50.1 s ≈ F32 49.9 s. The old **77.0/74.1 s were stale** — prior TE-cache+drain-free work already ground it to ~50 s. **F16-activation opt-in is perf-neutral** here: Q4_K weights dequant to F32 in the GEMM regardless of act dtype; sub-Comfy needs a Q4→F16 dequant-GEMM path (timing only — F16 is numerically UNSAFE on this arch's text stream, see the 2026-07-21 resolution below; since it was already perf-neutral, disabling it cost nothing). `image_python_baselines_2026-07-18.md`). Q4_K_M GGUF native via the new Tencent→diffusers converter + `HunyuanImageLoader` (live Qwen2.5-VL-7B fp8 encode, `.`-token empty-negative guard; ByT5 glyph branch pending). **New engine pieces:** `HunyuanImageVaeDecoder` — the pixel-shuffle VAE (conv→[r1,r2,c]-order depth-to-space + channel-repeat shortcuts, 6 levels, 64-ch latent, scale 0.75289) composed entirely from device ops (2 Permute0213 per rearrange, UpsampleNearest2D as repeat_interleave); **verified relL2 1.1e-4 vs a torch reference**. **THE speckle bug:** final AdaLN-continuous read [shift,scale] but diffusers layout is **scale-first** — structure-correct-plus-uniform-speckle images until flipped (same class as the Qwen final-layer bug). **Perf round 07-11 (`44.71-local`): warm 74.1s** — TE prompt cache (repeat prompt logs a cache HIT and skips the 7B Qwen2.5-VL encode + TE⇄DiT VRAM swap) + token-space drain-free loop; 2048² VAE decode runs clean beside the resident DiT (zero OOM warnings). Model-switch NRE fixed fleet-wide + validated 07-11 (no restart needed between switches anymore). **REGRESSION found 2026-07-21 wiring the CLI catalog path** (`hartsy image -m hunyuan-image`, same `QuantStack/HunyuanImage-2.1-GGUF` Q4_K_M this doc references): output was all-zero (black), and 2048² additionally OOMs at the final VAE `Upsample`/`ShuffleRearrange` step even on an otherwise-idle 4090 (this doc claims "zero OOM warnings" at 2048² previously) — 1024² produced the same all-black result, ruling out resolution as the sole cause. Fixed one real, still-worth-keeping latent bug along the way: `GgufKeyMapperRegistry`'s fallback heuristic registered `FluxKeyMapper` (matches on bare `double_blocks.`+`single_blocks.` presence) before `HunyuanImageKeyMapper`, so any GGUF whose `general.architecture` isn't registered (this file declares `hyvid`) could silently resolve to the wrong mapper — reordered so HunyuanImageKeyMapper is checked first. This did **not** fix the black-image symptom (both mappers' `MapKey` are no-op passthroughs, so the reorder was inert for this specific file). **ROOT-CAUSED + FIXED 2026-07-21**: per-layer tensor-stats tracing (`HunyuanImageTransformer.Forward`/`HunyuanImageSingleBlock.Forward`) isolated the NaN to the CFG-conditional branch only — the unconditional (near-empty, 1-token) branch always stayed finite, while the real-prompt (6-token) branch went all-NaN starting at `single_transformer_blocks.0`'s joint self-attention. Traced further: the poison was a single **+Inf** already present in the joint `[img,txt]` tensor BEFORE that block ran — the **text** stream (not image) overflows F16's 65504 ceiling by the last (20th) double-stream block. HunyuanImage's Qwen2.5-VL conditioning feeds an UN-normalized middle-layer hidden state (`hidden_states[-3]`) that legitimately reaches residual-stream magnitudes in the thousands (measured ~3000 at the context_embedder output, growing to ~5×10⁵ by double block 19 for a real prompt) — F32 handles this fine, but the engine's shared 16-bit DiT hot path (`numerics.ditF16`, opt-in per-model) does not: one Inf'd text token poisons the entire joint softmax in single-block 0 (every image query attends to the same key/value set), cascading to an all-NaN velocity → all-NaN latent → solid-black image. The short empty/negative CFG prompt (1 token, small magnitude) never reached the overflow, which is why only the conditional branch broke. **Fix**: `HunyuanImageTransformer.Forward` no longer opts into the shared 16-bit hot path (`DiTBlocks.DitDtype.CastStreamToAct`) — its block loop runs at F32 unconditionally (BF16 was considered — same exponent range as F32, would dodge the overflow while keeping a 16-bit activation — but the shared `LayerNormNoAffine`/`AffineBroadcastLastDim` CUDA kernels this arch's `NormModulate` depends on only accept F32 or F16 today; adding BF16 there is real follow-up work touching kernels shared by every other DiT, out of scope for this fix). Verified: 20-step 1024² astronaut-on-horse gen is coherent and on-prompt, zero NaN/Inf end-to-end. `CliDrivable=true`. **Low-VRAM 2026-07-27**: `HunyuanImageTransformer` now exposes `BlockCount`/`GetBlock`/`BeforeBlockForward` and a shared-vs-block weight split, so `HunyuanImagePipeline` streams its 60 blocks when the resident layout will not fit (its two block classes already implemented `IStreamingBlock`, but nothing had ever exposed them). **Verified running on a 12 GB RTX 3060** at 1024², 19.7 s, quality-gate clean — 11.5 GB needed vs 9.4 GB available, so it does *not* fit resident. The 2026-07-26 sweep's `OOM²` for this model on the 3060 is superseded. Note the block-size fix that made this possible: `Q4_K.SizeInBytes` is 0, so the pre-fix budget measured this GGUF's blocks as **0 bytes** and always chose the eager path. **Multi-GPU (2026-08-05)**: DiT block-range sharding synthetic-verified bit-exact (`HunyuanImageDitShardingTests` green); the real-weight engine e2e (`HunyuanImageDitShardingEngineTests`) is written but awaiting the Q4_K_M re-download; TE (both encoder paths) + VAE placement wired (2026-08-04 wave, incl. the explicit host bridge for the device-resident latent→VAE chain), awaiting checkpoint verification.

### Boogu-Image 0.1 Edit

✅ **07-16 e2e (engine main + extension fix)**: instruction edit verified on the real fp8_scaled checkpoint (apple → yellow pear, scene identity preserved; 768², 28 steps, tg=4/ig=1, seed-exact repro of the live failure then the fix). ROOT CAUSE of “instruction ignored, pixel-perfect reconstruction”: the loader fed the Qwen3-VL VLM the native-res init image (up to **1024 merged vision tokens**) — the reference caps the VLM input at **384·384 px / side ≤768 (≈144 tokens, its training budget)**; at 1024 OOD tokens the DiT ignores the text at any cfg. Extension now pre-resizes the VLM copy, encodes the negative WITHOUT the image (`use_input_images_4_neg_instruct=False` reference default), and stages TE ⇄ DiT (evict + host-materialize embeds) — encode 37.7→3.7s. Qwen3-VL vision tower real-weight parity corr 1.000000 vs HF (CPU + CUDA); see BOOGU_IMAGE.md §5/§7. Harness: the Boogu edit end-to-end test, removed 2026-08-06.

### Flux.1 Kontext

✅ **07-16 e2e (`49.6-local`)**: clean instruction edit (apple recolor, composition/identity preserved). THE texture-corruption root cause: `VaeEncoder` stride-2 downsample used symmetric padding where diffusers/BFL use asymmetric `(0,1,0,1)` — encode corr vs ComfyUI 0.871 → **0.999993**. Kontext exposed it (conditions on the ref latent verbatim); img2img always masked it. Fix benefits ALL image-conditioned flows (img2img/inpaint/Fill/Tools, SD15/SDXL/SD3/Flux). PHASE_3_DEVIATIONS #45.

### Flux.1 Canny

✅ **07-16 e2e (`49.1-local`)**: full pipeline (edge map → VAE → 128-ch concat) verified — marble apple following the reference contour exactly (guidance 30, BFL-recommended). ROOT-CAUSE FIX: extension CannyPreprocessor produced near-EMPTY maps on real photos (gaussian σ1.4 pre-blur crushed gradients below the 200 threshold + L2 vs cv2's L1 magnitude); removed blur + L1 → cv2.Canny(100,200)-class maps. Debug aid: `HARTSY_DUMP_CONTROL=dir (since removed, no knob replacement)` dumps the conditioning map PNG.

### Flux.1 Depth

✅ **07-16 e2e (`49.4-local`)**: depth-faithful gens (synthetic-map ball test + cropped-reference apple, both clean). The "web junk" was flux1-depth MODEL behavior on depth maps containing flat caption-strip-like bands (this test photo's table front face) — not a bug; both the Academia fp8 and an F16 conversion behave identically. In-engine **Depth-Anything-V2** annotator (DINOv2 reuse + DPT head, parity 2.9e-7 rel; ViT-L auto-download; `fluxScaling` max-only option matches BFL's reference form). **07-17 fringe A/B closed (Python references)**: the conditioning map is NOT the fringe source — full-path parity on a real photo corr 1.000000 at every stage incl. a dilated-Canny edge band (see PARITY_VERIFICATION.md); flux-mode upsample switched to BFL's exact bicubic-antialias kernel (map now corr 1.000000 / maxAbs 5.1e-5 vs the BFL reference; live re-verify recommended on next deploy). Residual fringe, if still visible, is generation-side (fp8 DiT at guidance 10). Guidance 10 recommended (BFL).

### Flux.1 Redux

✅ **07-16 e2e (`49.1-local`)**: new engine `ReduxImageEncoder` (redux_up/silu/redux_down) + `SiglipVisionEncoder.EncodeHiddenStates` + FluxPipeline seq-append (+ per-step apply-start switch); extension `ReduxResolver` reads Comfy's `usestylemodel` + strength params (multiply×merge both reduce to a scalar on the redux tokens — derived + documented), SigLIP so400m/14-384 side-model auto-download. Swarm verify: reference-dominant image variation (expected Comfy `StyleModelApply` behavior at high strength; scale knob confirmed applied). **07-17 numeric A/B closed**: encoder+projector corr 1.000000 vs the diffusers/BFL math on shared pixels; library SigLIP preprocessor fixed to HF-parity AA-bicubic (end-to-end tokens corr 0.999828); multiply/merge semantics source-verified ≡ Comfy (see PARITY_VERIFICATION.md).

### Lance (ByteDance) image

>` slots even for images; noise split includes the vision sentinels). Sampler: cfg_interval (0.4,1] + global CFG renorm. Parity vs upstream code + real weights (CPU F32, 36 layers, seq 309): **pos_ids exact, packed_in 1.4e-7, all layers avg ≤6.7e-4, velocity avg 1.38e-6 / corr 1.000000** (`dump_lance_reference.py` + `diff_lance_layers.py`; the C# parity test was removed 2026-08-06); tokenizer template segments byte-exact vs HF (via `HfTokenizerJson`/`GgufTokenizer` — the two-file BPE mis-split ` "` and is fallback-only). **CLI catalog-path verified 2026-07-21**: `hartsy image -m lance-image` (`bytedance-research/Lance`, `Lance_3B/model.safetensors`), sharp on-prompt astronaut-on-horse @1024/30st. `CliDrivable=true` (catalog `Status` also corrected from stale `vp` to `ok` — this row already documents real-weight parity).
