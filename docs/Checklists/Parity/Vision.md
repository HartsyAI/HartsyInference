# Depth, matting, segmentation and restoration

[Parity index and scope](../PARITY_VERIFICATION.md)

## Bria RMBG 3.0 (`rmbg3`, `rmbg3-int8`) against diffusers: CPU stages, and four photos end to end

🔬 (CPU stages; four photos with the transformer against a conversion of the ungated weights)

diffusers `98dfc1aa` (0.44.0.dev0), transformers 5.25.1, torch 2.7.1 CPU, Pillow 13.0.0, `tools/rmbg3-parity/prep_reference.py`, 12 synthetic pictures, 2026-12-03: trained size, `mu`, edit prompt, token ids with expanded vision pads, vision token count, matte luma + Lanczos equal; the sigma list equal to float32 rounding (relative difference under 1e-6); cover-crop and vision copy byte-equal after the PIL-resampling change (`pilResampling`), the two vision copies that get a second resize differ by at most 1 level on about 0.1 % of pixels.

Before that change the crop differed by a mean of 4 to 7 levels. **Four photos with the 8B transformer (2026-12-03, RTX 3060, diffusers on the converted ungated Comfy bf16 weights, the gated original not read):** velocity 1.2 to 1.6 % relative RMS per step (cosine 0.9999), decoded picture 2.4 %, matte Pearson 0.9995 / IoU 0.992 / mean 1.67 levels, both the bf16 and int8 builds (before #1538; four photos in all: velocity 1.2 to 2.3 %, Pearson 0.9994 to 0.9999); after the one-pass decode fix in #1538, which removed a tiled-decode black-level offset of 1.7 levels, three re-run photos give mean 0.05 to 0.13 levels, Pearson 0.99988 to 0.99997 (int8 and bf16, engine `271e70a76`, RTX 3060, 2026-12-03); text bundles 12 % apart, equal to diffusers' own bf16-vs-float32 difference.

No tolerance set; four photos, one reference precision. See [RMBG3_EVALUATION.md](../../Research/RMBG3_EVALUATION.md).

## Segmentation annotator (UperNet-ConvNeXt-Small ADE20K)

✅ 2026-07-16 real-weight parity vs transformers `UperNetForSemanticSegmentation` (`openmmlab/upernet-convnext-small`, the diffusers-documented reference for `control_v11p_sd15_seg`) on a real image (bus.png @512²), CPU backend: all 7 tapped stages at float noise (feat_0..3 avg err ≤6.8e-7, psp_out 7.0e-7, fpn_out 1.3e-6, logits_q avg err 5.7e-6 vs ref mean abs 15.3), **per-pixel argmax class agreement 100.000% (0/262144 mismatches — the documented ≥99% interpolation-boundary tolerance was not needed on this image)**, ADE20K palette mapping **byte-exact** vs controlnet_aux `ade_palette()`.

Test `UperNetSegParityTests` (Integration, env `ANNOTATOR_UPERNET_SEG_PATH`), oracle `dump_upernet_seg.py` (+ `ade20k_palette.json`).

Chosen over UniFormer (needs the custom mmcv fork — no runnable venv reference) and OneFormer (1GB+ ckpts, far heavier arch). `control_v11p_sd15_seg_fp16` loads through the LDM converter (`ControlNetLoader_RealSegCheckpoint_LoadsAndConverts`, mode auto-detect = Segmentation).

Files `src/HartsyInference.Vision/Annotators/UperNetSeg*` + `Ade20kPalette` + hoisted `ConvBnFold` (NormalBAE re-verified after the hoist: out_res1 7.9e-6).

## Real-ESRGAN x4plus

✅ (RRDBNet)

2026-11-03, CPU F32 against a float64 numpy transcription of BasicSR's `RRDBNet` and `RealESRGANer` at the official CLI defaults (pre_pad 0, untiled, reflect mod pad), `tests/python-reference/real_esrgan_reference.py`.

Real weights, Comfy-Org/Real-ESRGAN @5fd49b7b27 `RealESRGAN_x4plus.safetensors` (sha256 37f9a931…), 16×12 crop: network max |Δ| 1.7e-6, mean 2.5e-7; pipeline bytes 9,216 / 9,216 identical. Seeded 8-feature, 2-block x4 and x2 networks (committed fixtures, CPU lane): max |Δ| 1.0e-7, bytes identical.

Not covered: the x2plus and anime-6B checkpoints on real weights, tiled inference (the engine blends tiles with a ramp; RealESRGANer crops `tile_pad` margins), the CLI's fp16 default. Fixed: the x2 mod pad replicated the edge where RealESRGANer reflects. Test `RealEsrganParityTests` (`REAL_ESRGAN_X4PLUS_PATH`).

## DINOv3 ViT-L/16, 448 px encoder

(`Vision/Dinov3`) 🔬 encoder

2026-11-07, CPU FP32, pinned `facebook/dinov3-vitl16-pretrain-lvd1689m` (ModelScope mirror `bab39f7f`, sha256 `dcb2e451…8179`, F32).

Reference: `tools/parity/dump_dinov3_reference.py` (official `dinov3` forward at `6876159a`, reimplemented in torch over HairDeck's `hub_state_dict` mapping; synthetic RGB 448², ImageNet normalization).

**Peak-relative max error** (max abs / reference peak): pixels 0; patch embedding 1.2e-6 (max abs 2.3e-5, rms 9.2e-7 on peak 19.4); block 0 1.0e-7 (max abs 1.6e-2, rms 2.0e-5 on peak 1.5e5); block 11 1.0e-7 (same scale); final norm 1.4e-6 (max abs 2.2e-5, rms 5.6e-7 on peak 15.6).

The patch-embedding gap is fp32 accumulation: torch's own fp32 conv misses a float64 exact conv by 2.0e-5, the same order. Block residuals carry massive-activation channels (peak ~1.5e5), so the gate is peak-relative, not absolute.

Not run: GPU, ViT-S/B, bf16 (HairDeck casts to bf16; the engine stays FP32), non-448 inputs (HairDeck's antialiased resize is not ported). Test `Dinov3VitL16ParityTests` (Integration, `HARTSY_DINOV3_WEIGHTS` / `HARTSY_DINOV3_REF`).

## DINOv3 ViT-H+/16, 1024 px encoder

(`Vision/Dinov3`, SwiGLU) 🔬 encoder

2026-11-17, CPU FP32, Comfy-Org/Idol @e907d8dc `clip_vision/dino_v3_vit_h_bf16.safetensors` (BF16, sha256 `a29ef351…cc53`, cast to F32).

Reference: Hugging Face `transformers` 4.57.6 `DINOv3ViTModel` on the CPU in float32 over the same values (`tests/python-reference/idol_reference/dump_idol_conditioning.py`, one 1024² image, 4101 tokens). Test: `Dinov3VitHPlus16ParityTests`.

Last block before the final norm: max abs 0.74 on a peak of 4.75e4, relRMS 7.3e-6, peak-relative 1.6e-5; final norm (HF `last_hidden_state`): max abs 5.0e-4 on a peak of 10.0, relRMS 1.2e-5, peak-relative 5.0e-5.

The RoPE periods stay float32 for this preset (HF keeps `inv_freq` in float32): with them rounded to bfloat16, as the ViT-L path does, the same run gave relRMS 4.7e-4 after the last block and failed the final-norm gate at 1.4e-3. Not run: GPU, BF16 compute, other inputs, the other DINOv3 H+ sizes.

## Depth Pro 2 S and the focal estimator

(`Vision/DepthPro2`: timm DINOv3 ViT-S/16 backbone with prefix reset in the cross-frame blocks, reassemble, decoder, F32 inverse-depth head; ViT-S/16 focal trunk and two-block ViT head) 🔬 head + focal

2026-11-24, CPU FP32, `apple/DepthPro2-S` @`903a1c1a` `model.safetensors` (sha256 `583c4d63…f97c`) and `apple/DepthPro2-focal` @`622659d4` (sha256 `8f567d1c…8c86`), both F32.

Reference: official `apple-aiml-research/ml-depth-pro-2` @`aa389cbb` with timm 1.0.27 and torch 2.15.0 (CPU, fp32) in the `hartsy-ref:cpu` Docker image (`tests/python-reference/dump_depth_pro2.py`; synthetic RGB at 256x384, 250x370 replicate-padded to 256x384, and 256x512 for the estimator's 16:9 crop).

Test: `DepthPro2ParityTests`. relRMS per stage: RoPE tables vs timm `get_embed` (max mode) max abs 6.0e-8; replicate pad exact; blocks 0 to 11 at most 5.8e-6; reassembled levels at most 6.7e-6; decoder convolutions and fusions at most 7.4e-6; **inverse depth relRMS 1.4e-6 (256x384) and 6.4e-6 (250x370), peak-relative 2.5e-6 and 7.0e-6**.

Estimator: resized input 4.6e-7 (antialiased 250x370 to 224x320; exact at 256x384 and for the crop); taps, projection, pooled grid, sin/cos code, head blocks at most 1.0e-5; **f_px relative error 1.5e-6 (256x384), 4.5e-6 (250x370), 3.9e-7 (256x512 cropped)**. timm's RoPE flatten order equals `Dinov3RopeTables` with `normalizeByLongSide`; a biased timm DINOv3 (`*_qkvb`) stores `attn.q_bias` and `attn.v_bias`, not a fused bias.

Not run: GPU, B/L/H+, bf16/F16, multi-frame cross-frame attention, metric depth through a service, real photographs.

## Depth Pro 2 S metric depth end to end

(`DepthPro2Model`, `DepthPro2Preprocessor`, `VisionService` MetricDepth and views, CLI `vision --mode metric-depth`, API `/v1/native/vision` and `/sequence`) 🔬 service + CLI + API

2026-11-24, CPU FP32, the weights and reference dump of the row above. Test: `DepthPro2ModelParityTests`. Saved uint8 RGB through the C# normalisation vs `to_normalized_tensor`: max abs 0 (all three cases).

Metric depth `f_px / (W · inverse_depth)` vs upstream `infer` (the dump stores infinite depth as 0): **relRMS 4.3e-7 (256x384) and 1.1e-5 (250x370; W is the unpadded width) with the estimated focal, 1.3e-6 with a given focal**; infinite pixels and the validity mask agree (these inputs have none).

Service, CLI and API on the real S and focal files (`DepthPro2CliTests`, `DepthPro2VisionRouteTests`): one image with and without `--focal-px` (depth scales with the focal within 1e-4), two views sharing one estimated focal.

Real run, Release CLI on an i7-9700K, a 1024x472 street render (`docs/Research/images/world-viewer-w-held.jpg`, cropped): 9.1 to 10.8 s wall with the estimator, 7.4 s with `--focal-px 1000`, process included; peak working set 888 MB; estimated f = 1514.7 px; 158 infinite (sky) pixels.

At the 16384-token cap (`DepthPro2Model.MaxPatchTokens`; the same scene resized to 2048x2048, `--focal-px 1500`): 551.6 s wall, peak working set 6.4 GB; larger images are refused before loading. Not run: GPU, B/L/H+, cross-frame attention between views (each view runs alone in this phase), frames.

## Depth Pro 2 S cross-frame attention, video and joint views

(`Vision/CrossFrame`: `CrossFrameTokens` joint sequence and `CrossFrameKvRing`; `Dinov3VisionEncoder.EncodeFrameIntermediates`; `DepthPro2VideoStream`; `VisionService.RunFramesAsync`, CLI `vision --mode metric-depth --fps`, API `/v1/native/vision/sequence` frames) 🔬 CPU joint + buffered + unbuffered

2026-11-24, CPU FP32, the S and focal files of the rows above. Reference: official `ml-depth-pro-2` @`aa389cbb`, timm 1.0.27, torch 2.15.0+cu132 run on CPU in `hartsy-ref:cpu` (`tests/python-reference/dump_depth_pro2_frames.py`: 7 sliding 100x150 crops of one saved synthetic image, replicate-padded to 128x160).

Test: `DepthPro2FramesParityTests`. **T=3 joint forward: blocks 0 to 11 relRMS at most 1.4e-6 (cross-frame blocks 5, 7, 9, 11 included); `infer` on the clip: inverse depth at most 1.5e-6, depth at most 3.1e-6, f_px rel 4.3e-6** (the joint result differs from per-frame `infer` by relRMS 0.26).

Buffered `infer_video` (window 4, overlap 2) on 6, 7 (last clip pulled back) and 3 (shorter than a window) frames, and with no overlap on 6 frames (a 2-frame tail clip): per-frame inverse depth at most 2.6e-6, depth at most 3.3e-6, f_px rel 4.5e-6.

Unbuffered `infer_video` with a 16-frame cache (partial caches only) and a 3-frame cache (wraps) on 6 frames: inverse depth at most 3.5e-6, depth at most 7.7e-6. Unit (`CrossFrameAttentionTests`, tiny random DINOv3): frame permutation equivariance within 1e-5, one frame alone bit-exact with the per-frame path, the ring's first frame and every frame of a one-frame ring equal to the frame alone.

Service, CLI and API on the real files (`DepthPro2CliTests`, `DepthPro2VisionRouteTests`): a 5-frame folder with `--fps` buffered (window 3, overlap 1) and unbuffered, 4 frames over SSE buffered and unbuffered, one result per frame with the shared focal and its time.

Real run, Release CLI on CPU (i7-9700K), 24 frames of a 384x240 pan across `docs/Research/images/world-viewer-w-held.jpg`, estimated f = 898.5 px: buffered (16/4) 52.6 s wall, peak working set 489 MB; unbuffered (16) 36.9 s, 486 MB (140 s before the cached attention moved to the dense entry).

This CPU test excluded GPU, B/L/H+, BF16/F16, real video and joint clips over 16 frames.
See [S on GPU](#depth-pro-2-s-on-cuda-and-vulkan) and [larger models](#depth-pro-2-b-l-and-h-on-cuda).

## Depth Pro 2 S on CUDA and Vulkan

F32 weights, synthetic video and crops. Device results compare with the CPU lane matched above to
`ml-depth-pro-2` @ `aa389cbb`. No real video. These November runs predate the
[December attention change](#depth-pro-2-attention-precision). See the
[original test log and timings](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/docs/Checklists/PARITY_VERIFICATION.md)
for individual runs.

### RTX 3060 accuracy

2026-11-24, 12 GB WDDM, driver 610.88. `f3afde085` for image and initial video CLI,
plus uncommitted test/catalog changes for tests. Alternating video and view runs used `a4e68b48b`.
`DepthPro2GpuParityTests` covered 256×384 and padded 250×370 inputs, three 224×352 views,
eight 128×160 frames buffered 4/2 and a 3-frame ring. Relative RMS except relative focal error.

| Path | Inverse depth | Focal px | Joint views ≤ | Buffered / ring depth ≤ |
|---|---|---|---|---|
| CUDA exact | 6.4e-7 / 7.0e-6 | 8.1e-7 / 4.3e-7 | 3.3e-5 | 9.5e-6 / 2.2e-6 |
| Vulkan | 1.6e-6 / 8.7e-7 | 3.0e-6 / 1.1e-7 | 2.9e-5 | 1.9e-5 / 1.1e-5 |
| CUDA TF32 | 7.6e-4 / 5.1e-4 | 1.2e-3 | — | 8.1e-4 overall |

Exact CUDA used `numerics.noTf32=true` and `numerics.sdpaNoTf32=true`. Backbone and head
errors ≤9.6e-6. TF32 backbone errors reached 7.5e-4 to 1.7e-3.

### RTX 3060 cold CLI

Release, load included, i7-9700K. Street crop and pan from `world-viewer-w-held.jpg`.
Memory above idle from nvidia-smi. Times in seconds. For paired CUDA errors, TF32 then exact.

| Input | CPU | CUDA | Vulkan | Inverse-depth relRMS vs CPU |
|---|---:|---|---|---|
| 1024×472 crop | 9.7 | 1.5 (944 MiB) | 4.5 (731 MiB) | CUDA 1.1e-3 / 2.0e-6, Vulkan 3.6e-6 |
| 24×384×240 pan, 24 fps, 16/4 | 52.3 | 3.0 (1340 MiB) | 25.0 | Worst frame CUDA 1.3e-3 / 8.8e-6, Vulkan 1.1e-5 |
| Same pan, unbuffered 16 | 50.6 | 3.4–3.5 (539 MiB) | 19.2 | Worst frame CUDA 2.3e-3 / 6.5e-6, Vulkan 7.7e-6 |
| Three pan frames as views | 4.8 | 2.7 | — | TF32 7.1e-4 |

Two alternating CUDA video runs per arm agreed. All 158 infinite sky pixels matched.
Median pixel errors on the crop were 1.2e-3 / 4.6e-6 (CUDA) and 6.1e-6 (Vulkan).
A few points near 23 km dominate metric-depth relRMS (exact CUDA 1.96e-4).
On 2026-11-26, `depth_pro2_compare.py --bins` found under-80 m relRMS 1.6e-3 / 7.1e-6
and worst pixel 3.9% / 9.8e-5. Worst at 100–300 m was 10% / 1.3e-4 and past 10 km
108% / 3.6e-4 (three pixels).

Warm 256×384 backbone / head / focal ms were 26 / 12 / 55 CUDA exact vs 36 / 1776 / 139 Vulkan.
Vulkan ran seven transposed convolutions on the host before its 2026-11-26 shader.

### Device traffic and ring correctness

2026-11-26. Counts are syncs/uploads for a 1024×576 image, three 384×216 views and six
unbuffered frames with window 4. Video column gives syncs per frame and first/subsequent uploads.

| Build | Image | Views | Video | Checks |
|---|---|---|---|---|
| `934da1665` | 18/590 | 54/1208 | 3, 306/294 | RTX 4090 CUDA parity and traffic 11/11 twice |
| `508bbc4fe` #1255 | 14/588 | 46/1204 | 1, 305/293 | 11/11 twice |
| `3f6a9af2c` #1258 | 18/590 | 54/1208 | 3, 298/294 | 11/11 twice |
| `5c2568ec5` #1275 | 14/588 | 46/1204 | 1, 297/293 | 4090 driver 595.99.02, CUDA/Vulkan + traffic 16/16 in 135 s, shaped output 8/8 in 13 s |
| `ef7d4eadb` after #1259 and #1282 | 14/588 | 46/1204 | 1, 297/293 | 16/16 in 136 s, shaped output 8/8 in 12 s |
| `a21d00f06` #1363–1365 vs `d0e76642a` | 5/582 | 13/1174 | 1, 249/245 | Server CUDA 3060 and Vulkan 4090, 16/16 + 8/8 |
| `6adee0911` merge | 5/582 | 13/1174 | 1, 249/245 | Same server 16/16 in 83 s, real S CPU 66/66 |

- `DepthPro2GpuParityTests` checks values at 1e-4. `DepthPro2DeviceTrafficTests` checks counts.
  Alternating `a17e297ab` and `2dfc0d30c` twice showed the same counts and no clear time gain
  (26–31 vs 25–31 ms/frame). The last three PRs cut video uploads from 1762 to 1474
  with six syncs, timings within run spread. Server results were reported separately
  (`/home/hartsy/evidence/peer-job-ba-2026-11-26/test.log` for the merge).
- `DeviceShapedOutputGpuTests` used tiny random weights and a 1e-4 bound. Freeing unpinned
  activations after every frame broke the old unpinned ring on both GPUs at `508bbc4fe`
  (CPU −0.0773797, device −0.2042352). Pinned ring and joint views had zero readbacks.
  Reassembly had zero CUDA and two Vulkan syncs. LongCat audio projection had zero.
- The focal head still pooled on the host in this build. Both heads required F32 weights.
  Quantized backbone weights were refused.

## Depth Pro 2 B, L and H+ against upstream

(CPU F32 lane: image, joint views, buffered and unbuffered video on a real photograph) ✅ CPU F32

2026-11-24, `apple/DepthPro2-B` @`85e67fdf` (sha256 `244ff85e…60ed`), `-L` @`849dc546` (`d799d8a9…ff9f`), `-H` (H+) @`68426c78` (`cfc53233…3b17`), each with `apple/DepthPro2-focal`, all F32.

Reference: official `ml-depth-pro-2` @`aa389cbb`, timm 1.0.27, torch 2.15.0+cu132 on CPU in `hartsy-ref:cpu` (`tests/python-reference/dump_depth_pro2_sizes.py`); compared with `tools/parity/depth_pro2_compare.py`.

Engine, reconstructed from the session's logs: a Release build of `ad17a3acc` with the A5 source edits still uncommitted (committed afterwards in `3143b29c2`, #1130, whose catalog edit came after the build).

**Rerun on 2026-11-26 on the same CPU at `bb382bc19`** (#1275's branch: `main` plus the video size check): all 12 B, L and H+ cases within 4.4e-7 inverse-depth relRMS of the 2026-11-24 outputs, with the same focal lengths.

Inputs (saved PNGs, 512x288 photo, 3 views of 384x216, 6 frames of 384x216; shifted crops of one photograph, not real multi-view or video): `infer` on the image, `infer` on the three views jointly, `infer_video` buffered (window 4, overlap 2) and unbuffered (3-frame ring).

Release CLI on CPU, per-pixel inverse depth `f_px / (W · depth)`: **relRMS at most 1.4e-6 / 1.5e-6 / 3.1e-6 (B / L / H+, image), 2.2e-6 / 3.6e-6 / 1.7e-6 (worst view), 1.0e-6 / 5.0e-6 / 2.5e-6 (worst buffered frame), 1.7e-6 / 2.0e-6 / 0.9e-6 (worst unbuffered frame); f_px relative error at most 1.7e-6; no infinite-pixel mismatch.** The real-weight tests of the earlier rows still pin S only.

Only F32 is supported: the depth and focal heads refuse any other weight type, a quantized backbone weight is refused, and the official releases are F32. CUDA and Vulkan are in the rows below.

## BiRefNet v1 on CPU

(`Vision/Matting/BiRefNet`: `birefnet-matting`, `birefnet`, `birefnet-lucida`) ✅ CPU F32

2026-12-09/10, CPU FP32. Checkpoints: `ZhengPeng7/BiRefNet-matting` @`eccde0a8` (sha256 `a9875de5…25bb`, F32), `Comfy-Org/BiRefNet` @`884af709` `birefnet.safetensors` (`9ab37426…a154`, F16 widened to F32 in both lanes) and `lucida.safetensors` (`a43e3dd8…f408`, F32).

Reference: upstream `birefnet.py` @`eccde0a8`, torch 2.6.0 CPU fp32, Pillow 13.0.0; timm and kornia are not installed on that host, so the dump script stands in for the names the module imports (stochastic depth, which is the identity in eval mode, weight initialisation, and the training-only Laplacian) (`tests/python-reference/dump_birefnet_matting.py`).

Inputs: the script's synthetic 640x480 scene and COCO val2017 000000032887 (640x480); for `birefnet` also 000000084362, where the engine reproduces upstream's own miss (a child cut out without the head). Photo lanes rerun at `c6d8e968f`.

Test: `BiRefNetMattingParityTests`, 14 stages (both encoder passes, squeeze, four decoder blocks, logits). Worst stage relRMS on the photo **7.1e-6 / 9.9e-6 / 6.3e-6** (matting / general / lucida), logits 5.4e-7 / 8.9e-7 / 9.6e-7; worst stage on the synthetic scene 1.3e-5 / 1.5e-5 / 7.4e-6.

Network input after the resize: equal to the reference. 8-bit matte: at most 1 level off (`hartsy vision` on the photo as PNG gives the same; from the JPEG, up to 21 levels on 0.6 % of pixels, from the engine's own JPEG decoder).

CLI (`birefnet`) and API (`birefnet`, `birefnet-lucida`) runs in both cutout modes on the real weights: `BiRefNetCliTests`, `BiRefNetVisionRouteTests`.

## BiRefNet v1 on CUDA and Vulkan

(the three checkpoints above; Vulkan `birefnet` only) ✅ against upstream

2026-12-10, RTX 3060 12 GB, the same files and the photo's CPU reference. Test: `BiRefNetGpuParityTests`. Exact F32 (both TF32 knobs off): worst stage relRMS **7.2e-6 / 6.1e-6 / 7.1e-6** (matting / general / lucida), logits 5.0e-7 / 9.2e-7 / 1.2e-6.

Default knobs (TF32): worst stage 8.2e-4 / 1.7e-3 / 9.2e-4, logits 2.1e-4 / 8.8e-5 / 1.6e-4. 8-bit matte at most 1 level off in all six runs.

Rerun on the device path of PR #1759, all three checkpoints in both knob settings: every stage inside the same bounds, logits 4.8e-7 / 9.3e-7 / 1.1e-6 in exact F32, matte at most 1 level off. `birefnet` on Vulkan (RTX 3060): every stage under 1e-4, logits 9.2e-7, matte at most 1 level off.

Speed against PyTorch: [details](../MODEL_STATUS_VISION.md#birefnet). RMBG-1.4 (`rmbg`, CPU, `--mode removebg`) on 000000032887 and 000000084362: PNGs byte-identical between `main` `f17e70f81` and this change. Not run: a photo above 640 px, the RTX 4090.

## BiRefNet v1 at its other sizes

(one checkpoint per distinct backbone and input size: `birefnet-lite`, `-lite-2k`, `-512`, `-hr`, `-dynamic`) ✅ CPU F32 and CUDA F32

2026-12-10, `model.safetensors` of `ZhengPeng7/BiRefNet_lite` (sha256 `4417d897…0815`), `_lite-2K` (`aa2e4a5a…021d`), `_512x512` (`d94ae0ee…0f41`), `_HR` (`9d678baf…0c0d`), `_dynamic` (`e3d2e488…1c2d`).

Reference and method of the BiRefNet v1 row above, with each repo's own backbone configuration and `--size`; COCO 000000032887 as PNG. Tests: `BiRefNetMattingParityTests`, `BiRefNetGpuParityTests`, 14 stages.

Logits relRMS, CPU / CUDA exact F32 on an RTX 3060: lite 2.7e-5 / 3.3e-5, lite-2k 3.0e-6 / 3.0e-6, 512 1.9e-6 / 1.9e-6, hr 1.4e-6 / 1.2e-6, dynamic at 640x480 1.7e-6 / 1.9e-6; every stage under 1e-4. 8-bit matte at most 1 level off, except one pixel of 307,200 at 2 levels for lite.

The other eight `ZhengPeng7` rows are checked by header only: same names and shapes as a row above (`BiRefNetHeaderTests`, network). CLI on CPU with `birefnet-512`, `-lite` and `-dynamic` on the same photo: the same matte bounds.

CLI on CUDA with the default knobs (TF32) and `birefnet-512`, `-lite`, `-lite-2k` and `-dynamic` on four photos: cutouts looked at, not compared with upstream. Not run: the API with any of these ids, Vulkan, parity at the default knobs, the RTX 4090, and parity on a dynamic image whose sides are not multiples of 32.

## BiRefNet-v2

(`Vision/Matting/BiRefNet`, `BiRefNetV2*`: `birefnet-v2-dis5k`, `birefnet-v2-lite-dis5k`) ✅ CPU F32, CUDA F32 and Vulkan against upstream

2026-12-10, `Comfy-Org/BiRefNet-v2` @`cdde562a` `birefnet_v2_dis5k_bf16.safetensors` (sha256 `173c6334…18e1`) and `birefnet_v2_lite_dis5k_bf16.safetensors` (`a48ac78f…212a`), BF16 widened to F32 in both lanes.

Reference: upstream `modeling_birefnet_v2.py` of `ZhengPeng7/BiRefNet-V2-DIS5K`, timm 1.0.30 from its source tree, torch 2.6.0 CPU fp32 (`tests/python-reference/dump_birefnet_v2.py`). Input: COCO 000000032887 as PNG. Tests: `BiRefNetMattingParityTests`, `BiRefNetGpuParityTests` (RTX 3060), 18 stages.

Worst stage relRMS dis5k / lite: CPU **9.4e-6 / 1.3e-5**, CUDA exact F32 **6.3e-6 / 1.1e-5**, Vulkan **7.0e-6 / 1.3e-5**; logits CPU 9.1e-7 / 2.7e-6, CUDA 6.4e-7 / 1.3e-6, Vulkan 9.0e-7 / 2.2e-6; 8-bit matte at most 1 level off.

Lite also at 1120x800 on CPU F32, against upstream configured to that size, where every decoder map is padded to the attention window: worst stage 1.4e-5, logits 1.9e-6, matte at most 1 level off.

Default knobs on CUDA (TF32, F16 backbone attention): worst stage 1.4e-3 / 5.4e-3, both `bb_2`, the backbone's output after its third tapped block (block 18 of 24 / 8 of 12; lite's `bb_0` and `bb_1` reach 5.2e-3 and 5.3e-3, its decoder stages stay below 4.4e-3), logits 1.4e-4 / 1.7e-3, 34 / 88 of 307,200 pixels more than one level off (9 / 5 levels at most); upstream's own bf16 autocast against its F32 path: 1.9e-2 / 3.4e-2, logits 2.2e-3 / 3.8e-3, 981 / 1,112 pixels (56 / 93 levels).

CLI and API runs in both cutout modes on the real lite weights on CPU (`BiRefNetCliTests`, `BiRefNetVisionRouteTests`), and CLI cutouts of four photos with both checkpoints on CUDA. `birefnet-v2-cod` and `birefnet-v2-hrsod` are checked by header only (`BiRefNetHeaderTests`, network).

Not run: cod and hrsod on real weights, a photo above 640 px, the RTX 4090.

## Shared Swin blocks

(`Vision/Swin/SwinOps`, used by BiRefNet and Grounding DINO) 🔬 CPU, tiny random weights

2026-12-10, CPU FP32 against transformers 4.41.0 `SwinLayer` and `SwinPatchMerging` (`tests/python-reference/dump_swin_tiny.py`, committed fixture): a regular and a shifted block and a patch merging on a 7x9 grid with window 4, max abs error under 2e-5 (`SwinOpsTests`).

Grounding DINO's whole backbone at a tiny size (four stages, window 4, a 37x50 image) against transformers' `SwinBackbone`: max abs error under 5e-5 on the three exported maps (`GroundingDinoSwinBackboneTests`, `dump_grounding_dino_swin_tiny.py`).

On CUDA (RTX 3060) its logits and boxes on the two photos are byte-identical before and after PR #1759. Grounding DINO tiny (`1a2412ef…42f3`) through `hartsy vision` on CPU, two COCO photos, three phrases: the same ten boxes, labels and scores before and after PR #1759.

Against transformers on the same photos these boxes agree to a few pixels, but some scores differ (a backpack 0.63 here, 0.81 there) and transformers returns one more box at 0.251; the cause was not looked for and the difference is older than this change.

## Depth Anything 3 SMALL

(`Vision/DepthAnything3`: DINOv2 ViT-S/14 with local and all-view attention from block 4, camera token, 2D RoPE, per-head Q/K LayerNorm, `cat_token` taps; dual DPT head (depth, depth confidence, ray, ray confidence); camera decoder) 🔬 CPU F32 (model; the service, CLI and API are in the next row)

2026-12-09, CPU FP32, `depth-anything/DA3-SMALL` `model.safetensors` (sha256 `364492e3…efcf`) and the Comfy-Org repack `depth_anything_3_small.safetensors` (sha256 `9c0a53d1…08ad`, split q/k/v names), both F32.

Reference: official `ByteDance-Seed/Depth-Anything-3` @`3d835ec1`, torch 2.6.0+cu124 on CPU fp32, host Python 3.12 with `addict` and `omegaconf` stubbed in the script only (`tests/python-reference/dump_depth_anything3.py`; the net is built from `config.json` kwargs).

Inputs: three 280x378 views cut from `docs/Research/images/world-viewer-w-held.jpg` and normalized (shifted crops and a mirror of one photograph, not real multi-view). Test: `Da3ParityTests`, compared on the saved normalized tensors (the 504 px resize rule and its OpenCV resampling are **not** compared with upstream).

One view, two views, three views with saddle_balanced picking view 2 (the reference moves to the front and back; the test asserts the same choice as upstream first). relRMS per stage, all at most 8.7e-6: embeddings 7.3e-7, blocks 0 to 11 at most 7.7e-6 (global blocks 5 to 11 included), reassemble/fusion levels and the ray branch's fusion chain at most 8.7e-6; **depth 5.9e-7 / 3.5e-6 / 4.7e-6, depth confidence 7.7e-7 / 2.8e-7 / 2.8e-6, ray 2.4e-7 / 6.7e-7 / 4.6e-6, ray confidence at most 1.6e-6, pose encoding 1.1e-7 / 9.0e-7 / 4.6e-6, world-to-camera extrinsics at most 3.1e-6, intrinsics at most 4.8e-6 (1 / 2 / 3 views).** The Comfy repack gives the same numbers for one and three views. `DepthAnythingV2Model` on `depth_anything_v2_vits.pth` (sha256 `715fade1…1378`), a synthetic 280x378 image on CPU F32: byte-identical output before and after the shared `DptHead`, `Dinov2VisionEncoder` and `Dinov2Layer` changes (checked against `29eed06c7`, a temporary test, not kept).

Not run: GPU, BASE, mono/metric/large/giant/nested checkpoints, pose-conditioned input, the ray-based pose (RANSAC), real photographs through the official 504 px preprocessing.

## Depth Anything 3 SMALL through the service, CLI and API

(`VisionService` Depth and views, `da3-s`/`da3-b` catalog rows, `hartsy vision -m da3-s`, `/v1/native/vision` and `/sequence`) 🔬 CPU, end to end

2026-12-09, CPU FP32, the SMALL file of the row above. Tests: `Da3VisionServiceTests`, `Da3CliTests`, `Da3VisionRouteTests` (single image and two views on the real weights, plus the refusals that need none: more than 8 views, views of different sizes, MetricDepth).

Results are `DepthMap` with kind Relative (larger is farther, one scale for all views), a near-bright grayscale `Image`, and a `Camera` whose intrinsics are scaled to the source size (the network runs at 504 px on the long side) with the model's own world-to-camera; `ValidMask` is empty and the depth confidence is not returned (no field in `VisionResult`).

Release CLI on CPU (i7-9700K), cold process, model load included: a 1024x475 street crop of `docs/Research/images/world-viewer-w-held.jpg` 4.2 s (f = 984 / 903 px, centre at the image centre, rotation near identity as one view should give); three 378x280 views of that photo as one scene 23.7 s.

Without weights on CI (`Da3RandomWeights`, a SMALL-shaped random checkpoint): a 144x4 image (cubic upscale to 504x14) and a 2016x56 image (area downscale to 504x14) through the service, and one image and two views through the CLI dispatch and `/v1/native/vision`, asserting the source-sized depth (the processed map resized bilinearly), the intrinsics scaled by the size ratio per axis and the unchanged pose.

The Comfy-Org repack (split q/k/v) also ran through the service on the real weights (`Da3VisionServiceTests`) and answers identically to the official file; it has not run through the CLI or API.

The 504 px resize, its OpenCV cubic and area resampling are **not** compared with upstream OpenCV (no `cv2` on the host); parity starts at the normalized tensor. Not run: GPU through the service, BASE through the service, views larger than 3, the 8-view cap measured, mixed-size views (refused), Vulkan.

## Depth Anything 3 BASE

(the SMALL row's code at ViT-B/14, features 128) 🔬 CPU F32, model only

2026-12-09, CPU FP32, `depth-anything/DA3-BASE` `model.safetensors` (sha256 `e01067dc…78b5`, F32), the same oracle (`dump_depth_anything3.py` at `3d835ec1`, torch 2.6.0+cu124 CPU fp32), the same three 280x378 views. Test: `Da3ParityTests.Base_*`.

All stages at most 1.2e-5 relRMS for one, two and three views; depth 8.1e-7 / 2.3e-6 / 1.8e-6, ray at most 1.0e-6, ray confidence at most 1.2e-5, pose encoding at most 1.1e-6, extrinsics and intrinsics at most 9.5e-7.

For BASE, saddle_balanced picks view 0 on these three views, so the reference-view reorder path is exercised by the SMALL row only. Not run: GPU, a photograph other than shifted crops of one.

## Depth Anything 3 SMALL on CUDA

(the whole model, against the CPU F32 lane, which matches upstream in the rows above) 🔬 CUDA vs CPU lane (chains to upstream through the CPU rows)

2026-12-09, RTX 3060 12 GB, `depth-anything/DA3-SMALL` F32, the three 378x280 views of the dump (`input_v1.png` to `input_v3.png`); engine at the head of the DA3 GPU PR, Debug test build. Test: `Da3GpuParityTests` (GpuIntegration; one view and three views; the chosen reference view is asserted equal to the CPU's first).

**CUDA with both TF32 knobs pinned off: every tap and head stage at most 2.5e-6 (one view) and 7.3e-6 (three views) relRMS; depth 3.3e-7 / 1.8e-6, depth confidence 1.2e-6 / 1.5e-6, ray 2.5e-7 / 4.7e-6, ray confidence 2.6e-6 / 1.0e-6, pose encoding 8.7e-7 / 4.4e-6, extrinsics 3.4e-8 / 3.7e-6, intrinsics 1.3e-6 / 4.5e-6.** CUDA default (TF32 GEMMs and attention, cuDNN fused attention): stages at most 1.0e-3 (one view) and 3.6e-3 (three views, the ray logits); depth 1.9e-4 / 6.6e-4, ray 7.1e-5 / 8.2e-4, pose encoding 1.7e-4 / 5.8e-4, extrinsics 1.2e-5 / 3.8e-4, intrinsics 2.7e-4 / 2.1e-4: the TF32 rounding floor, as for Depth Pro 2.

The model does not pin F32 itself (Depth Pro 2 does), so a default CUDA run is TF32; that is kept on purpose as the engine's default fast lane, at the accuracy above (stages at most 3.6e-3, depth at most 6.6e-4, intrinsics at most 2.7e-4).

No speed difference between the lanes was measured, so there is no speed number behind the choice; exact F32 stays one knob away (`numerics.noTf32`, `numerics.sdpaNoTf32`) and is the lane the Verified status rests on.

Not run: a CLI timing and VRAM on the card (the lock was busy), BASE on GPU, Vulkan, views beyond three, the 8-view cap.

## Depth Anything 3 mono and metric large

(`Vision/DepthAnything3/Da3SingleViewModel`: the plain DINOv2 ViT-L/14 of `DepthAnythingV2Model`, four final-normed taps at blocks 4, 11, 17, 23, into `DptHead` with `exp` depth and a `sky_output_conv2` decoder on the shared `output_conv1` features; no camera token, RoPE, Q/K norm or all-view attention) ✅ CPU F32

2026-12-09, CPU FP32, `depth-anything/DA3MONO-LARGE` (sha256 `7a799a7f…0960`) and `DA3METRIC-LARGE` (`bbea5b0b…4776`) `model.safetensors`, both F32, plus the Comfy-Org repack `depth_anything_3_mono_large.safetensors` (`9b44eda5…6f96`, split q/k/v names).

The two official files have byte-identical headers (same names, shapes and offsets). Reference: official `ByteDance-Seed/Depth-Anything-3` @`3d835ec1`, torch fp32 CPU, host Python 3.12 with `addict` and `omegaconf` stubbed in the script only (`tests/python-reference/dump_depth_anything3_single.py`).

Inputs: two 252x336 images cut from `docs/Research/images/world-viewer-w-held.jpg` (a crop and a mirrored crop of another), each run alone (the upstream sky fill takes its percentile over the whole batch, so images must not share one; 252x336 is under the 100,000 pixels above which upstream samples at random, so the fill is deterministic).

Test: `Da3SingleViewParityTests`, compared on the saved normalized tensors (the 504 px resize rule is **not** compared with upstream OpenCV). relRMS, worst of the two images: four taps at most 2.5e-6 (mono) / 1.8e-6 (metric); `layer_rn` and fusion paths 2.4e-6 / 2.0e-6; `output_conv1`, depth logits, sky logits 3.2e-6 / 3.3e-6; **raw depth 1.5e-6 / 1.1e-6, ReLU-ed sky 2.9e-6 / 1.4e-5, depth after the sky fill 2.0e-6 / 1.1e-6, depth x focal / 300 for focal = 420 px against upstream `apply_metric_scaling` 1.5e-6 / 1.1e-6.** The sky fill ran on all four cases (8.4k, 8.7k, 0.6k and 1.3k sky pixels).

The Comfy repack of the mono file gives the same numbers. The shared owners are guarded by `SharedOwnersRegressionTests`: Depth Anything V2 and any-view Depth Anything 3 (one and three views) on tiny random weights are compared with outputs recorded from the commit before the `DptHead` split (`742e18a28`, files in `tests/HartsyInference.Vision.Tests/DepthAnything3/Golden/`), and `DepthAnythingV2Model` on `depth_anything_v2_vits.pth` gave byte-identical output on a synthetic 280x378 image before and after the split (a temporary comparison, not kept); SMALL and BASE parity (`Da3ParityTests`) pass unchanged.

Not run: GPU in this row (next row), Vulkan, a photograph other than crops of one, the sky fill above 100,000 non-sky pixels against upstream.

## Depth Anything 3 mono and metric large through the service, CLI and API

(`VisionService` `Depth` for mono and `MetricDepth` for metric, `da3-mono-l` / `da3-metric-l` catalog rows, `hartsy vision -m da3-mono-l`, `-m da3-metric-l --focal-px`, `/v1/native/vision`) 🔬 CPU, end to end

2026-12-09, CPU FP32, the official files of the row above. Tests: `Da3SingleViewServiceTests`, `Da3CliTests`, `Da3VisionRouteTests` (a real 100x70 image each through the service, CLI dispatch and HTTP on the real weights, plus the refusals that need none: `MetricDepth` without, or with a non-positive, `FocalLengthPx`; `Depth` on the metric row; `MetricDepth` on the mono row; several images as views).

Results: `DepthMap` at the source size with a `ValidMask` (0 where the sky logit is at least 0.5, bilinearly resized with the logits), the sky filled as far, a near-bright `Image`, and no camera for mono; for metric `MetricMeters` (focal·depth/300 at the processed size, the focal length scaled with the resize) and a `Camera` holding the caller's focal length and the image centre, no pose.

The result builder is also tested without weights on hand-made predictions (resize, mask threshold, metric scaling, preview). A bare `--model-path` to either file runs as mono, because the files cannot say which they are. Not run: Vulkan, views (refused), the 504 px resize against upstream OpenCV, a CLI timing.

## Depth Anything 3 mono and metric large on CUDA

(the whole model, against the CPU F32 lane, which matches upstream in the rows above) 🔬 CUDA vs CPU lane (chains to upstream through the CPU rows)

2026-12-09, RTX 3060 12 GB, both official checkpoints, the 336x252 input of the dump (`input_A.png`); engine at the head of the DA3 mono/metric service PR, Debug test build, under the GPU lock. Test: `Da3SingleViewGpuParityTests` (GpuIntegration; mono and metric, two lanes each).

**CUDA with both TF32 knobs pinned off: every tap and head stage at most 3.2e-6 (mono 3.0e-6, metric 3.2e-6) relRMS; raw depth 1.1e-6 / 7.8e-7, depth after the fill 1.7e-6 / 7.6e-7, sky 2.9e-6 / 1.3e-5; no sky pixel changes side of the 0.3 threshold.** CUDA default (TF32 GEMMs and attention): every stage at most 6.6e-4 (mono) / 6.0e-4 (metric), the sky logit 1.2e-3, raw depth 2.8e-4 / 1.5e-4, sky 1.7e-3 / 6.7e-3; 8 (mono) and 5 (metric) of 84,672 sky pixels change side of the 0.3 threshold, which moves the 99th-percentile fill value and puts the depth after the fill at 6.4e-3 / 8.7e-3.

The model does not pin F32 itself, so a default CUDA run is TF32 (the engine's default fast lane); exact F32 is `numerics.noTf32` + `numerics.sdpaNoTf32`.

**Release CLI on the same card** (`hartsy vision -b cuda`, cold process, model load and the PNG/result writes included, a 641x475 crop of `docs/Research/images/world-viewer-w-held.jpg` processed at about 504x374, three runs per model under the GPU lock): the first run of each took 13.2 s (mono) and 11.9 s (metric, with `--focal-px 600`) while the checkpoint was read from disk, the next two 3.2 s and 3.3 s (mono) and 2.7 s and 3.2 s (metric).

Peak `nvidia-smi` device memory, sampled every 25 ms, was 1472 MiB against a 1010 MiB idle baseline (462 MiB more), the same in all six runs. That figure is device-wide as `nvidia-smi` reports it, not the engine's own allocator count. Not run: Vulkan, images larger than 252x336 in the parity test.

## Depth Pro 2 B, L and H+ on CUDA

November F32 weights and exact arithmetic. For later CUDA defaults see
[attention precision](#depth-pro-2-attention-precision). No real multi-view or video footage.
H+ tested up to 1024×576.

### RTX 3060 accuracy and wall time

2026-11-24, WDDM 610.88, 12 GB. TF32 and control builds used `ad17a3acc`.
CPU and exact CUDA added the pending `ExactGemmScope` change (`3143b29c2`, #1130).
The exact path matched the same baseline with both TF32 knobs disabled bit for bit.
`ExactGemmScopeTests` passed. S GPU checks followed on 2026-11-26.

- Small inputs were one 512×288 image, three 384×216 views and six 384×216 frames.
  Inverse-depth relRMS vs CPU was ≤1.4e-6 / 3.3e-6 / 2.5e-6 for B / L / H+,
  worst frame 2.3e-6 / 5.4e-6 / 2.5e-6. Larger runs below stayed within 7.4e-6,
  relative focal error ≤8.8e-7 and identical infinite pixels.
- TF32 gave 2.0e-4 to 9.2e-4 on small inputs, 3.4e-4 to 4.1e-4 at 1024×576
  and up to 1.6e-3 relative focal error on video. For the 15 common outputs (all <34 m),
  metric relRMS was 1.2e-4 to 2.0e-3, worst pixel 0.86%. Exact F32 gave ≤2.4e-6,
  worst pixel 5.1e-5. The other nine F32 outputs gave ≤2.2e-6, worst pixel 1.4e-4.

Cold Release CLI including load, i7-9700K, B / L / H+. VRAM above idle sampled at 4 Hz
may miss peaks. Shared GPU locked below 3.5 GB and 15% use at start. One CUDA dry run
overlapped part of the buffered H+ CPU test.

| Input | CPU s | CUDA s | CUDA GiB |
|---|---|---|---|
| 1024×576 | 33.5 / 144.5 / 197.3 | 2.3 / 3.1 / 3.8 | 1.6 / 1.9 / 1.9 |
| Three 768×432 views | 62.7 / 222.8 / 251.5 | 2.7 / 4.2 / 5.7 | — |
| 12×384×216 buffered 8/4 | 75.2 / 257.9 / 286.5 | 3.1 / 5.0 / 7.7 | 1.1 / 2.1 / 4.5 |
| Same, unbuffered 8 | 44.1 / 181.3 / 388.7 | 3.1 / 5.7 / 8.8 | H+ 4.4 |

For the same-build comparison only, exact vs TF32 cold images took 3.1 / 3.9 / 5.0 vs
3.0 / 3.9 / 4.9 s. Six small image/view pairs differed by ≤0.3 s. No same-build video or warm comparison.

### RTX 4090 distance limits

2026-11-26, driver 595.99.02, `ef7d4eadb` vs CPU. CLI 24/24 exits 0 in 777 s.
Crops of `docs/Research/images/world-viewer-w-held.jpg` in order below. Image 512×288,
three views and six frames 384×216. Inverse-depth relRMS 9.2e-7 to 1.9e-6 (worst frame 2.37e-6),
relative focal error ≤3.9e-6, identical infinite pixels.

Under 1 km all 12 cases passed the 1e-4 relRMS / 1e-3 worst-pixel bound.

| Model | Image | Views | Buffered 4/2 | Ring 3 |
|---|---|---|---|---|
| B | 1.3e-5 / 4.4e-5 | 7.5e-6 / 7.5e-5 | 5.4e-6 / 3.2e-5 | 3.4e-5 / 7.0e-5 |
| L | 1.6e-5 / 6.2e-5 | 8.0e-6 / 1.1e-4 | 3.3e-6 / 1.1e-4 | 7.0e-6 / 4.4e-5 |
| H+ | 8.1e-6 / 1.4e-4 | 1.5e-5 / 3.2e-4 | 1.2e-5 / 2.5e-4 | 1.5e-5 / 2.6e-4 |

**H+ differed by up to 13% past 10 km.** With all finite pixels, B/L relRMS was 3.3e-6 to 5.6e-5,
worst pixel ≤2.2e-4. H+ gave 1.8e-2 / 1.3e-1 / 6.8e-2 / 1.7e-2. Near-zero inverse depth
past 10 km dominated squared error (579 / 374 / 828 / 422 pixels). Both implementations compute
`f_px / (W · inverse_depth)` without a clamp. Inspect distance bins with
`tools/parity/depth_pro2_compare.py --bins`.

On i7-9700K, H+ vs upstream `aa389cbb` (torch 2.15.0 CPU) showed the same effect.
Inverse-depth relRMS 8.9e-7 to 1.2e-6, identical infinite pixels, metric relRMS
4.6e-2 / 1.0e-1 / 8.0e-2 / 2.8e-2. Under 1 km the maxima were 1.5e-5 / 2.3e-4,
under 80 m 6.1e-6 / 7.0e-5. B stayed within 7 km.

## Depth Pro 2 B, L and H+ on Vulkan

(CLI image, joint views, buffered and unbuffered video against the CPU lane; S as a control) ✅ Vulkan F32 vs CPU (inverse depth, and metres under 1 km; H+ metres differ far away)

2026-11-26, RTX 3060 12 GB (driver 610.88, WDDM), `15e1c2e20`, the F32 files of the rows above; both lanes on the same box (i7-9700K), chaining to upstream through the CPU lane. Inputs: crops of `docs/Research/images/world-viewer-w-held.jpg` (a 512x288 image, 3 views and 6 frames of 384x216; buffered 4/2, unbuffered 3).

**All 32 runs exit 0. B, L and H+: inverse-depth relRMS at most 2.9e-6 (worst frame 5.0e-6), f_px within 3.2e-6, no far-pixel mismatch, no NaN; under 1 km metric relRMS at most 1.8e-5 and per pixel 2.2e-4** (S: 3.6e-6 inverse, 2.7e-4 per pixel).

Over all pixels H+ metric relRMS reaches 2.1e-1 (views), from far pixels with an inverse depth near zero. Vulkan wall time per case, load included, on a shared card and before #1329's `ConvTranspose2d` shader (it ran on the host): B 14 to 40 s, L 51 to 111 s, H+ 57 to 143 s.

**Rerun the same day at `586847e90`** (`main` with that shader; same box, lanes and inputs): 32 of 32 runs exit 0; B, L and H+ inverse-depth relRMS at most 2.9e-6 (worst frame 5.0e-6), f_px within 3.2e-6, under 1 km metric relRMS at most 1.8e-5 and per pixel 2.5e-4, no far-pixel mismatch, no NaN (S: 3.6e-6 and 2.5e-4).

Vulkan wall time with the shader, whole seconds, load included: B 2 to 6 s, L 2 to 12 s, H+ 3 to 9 s. Not run: F16/BF16 and INT8 (F32 only), real multi-view or video footage, larger frames.

## Depth Pro 2 on CUDA: exact F32 against TF32

(S, B and L: image, three joint views, buffered and unbuffered video; the 2026-11-26 choice of default, superseded for attention on 2026-12-03 by the F16 row below) ✅ TF32 GEMMs stay off by default (decided 2026-11-26)

2026-11-26, RTX 3060 12 GB (driver 610.88, WDDM), `15e1c2e20`, both arms against the CPU F32 lane on the same box (i7-9700K); inputs: crops of `docs/Research/images/world-viewer-w-held.jpg`. The TF32 arm is the same source with the ten `ExactGemmScope` lines of `Vision/DepthPro2` removed (a measurement build, not committed).

Worst over the 12 outputs of each arm, TF32 against exact: inverse-depth relRMS **9.5e-4 against 3.1e-6**; f_px relative error 1.6e-3 against 3.6e-6; metric depth under 80 m relRMS 2.2e-3 against 6.8e-6 and **worst pixel 4.0% against 0.013%**; worst pixel under 1 km 4.5% against 0.021%, at any distance 130% (at 11.8 km) against 0.6% (at 37 km); pixels infinitely far in one lane only, 1 against 0.

Warm S (`DepthPro2DeviceTrafficTests`, arms alternated, three runs each): a 1024x576 image 295 to 317 ms with TF32 against 362 to 532 ms exact (TF32 faster in all three pairs); three views 175 to 190 against 156 to 239 ms; video frames 3 to 5, best of three runs, 37 to 38 against 35 to 42 ms.

Whole CLI runs of 96 frames on B and L (load included, two alternated rounds) overlapped, one arm differing from its own other run by up to 12 s on L. Not measured: warm time for B, L and H+; both arms for H+ or on the RTX 4090.

No setting turns TF32 on for Depth Pro 2: its scope overrides `numerics.noTf32` and `numerics.sdpaNoTf32` being false.

## Depth Pro 2 attention precision

(`numerics.depthPro2Attention`, `numerics.depthPro2Tf32`; S and B, two photographs) ✅ F16 attention is the CUDA default (decided 2026-12-03; opt out with `f32`)

2026-12-03, RTX 3060, crops of `docs/Research/images/world-viewer-w-held.jpg` (1024x576 at y 16 and 64); error = |d - d_ref| / d_ref in metres over finite reference depth under 1 km (about 589,700 pixels), the exact arm equal to the official Python (CPU fp32) within 0.01% at the worst pixel.

Warm min ms S / B: exact 172 / 310, F16 attention 127 / 239, BF16 attention 128 / 242, TF32 153 / 268, F16 + TF32 123 / 219 (Python 105 / 195).

Error ranges (S and B, both photographs): F16 median 0.008 to 0.038%, p95 0.08 to 0.24%, p99 0.11 to 1.2%, max 2.3 to 5.8%, focal at most 0.02%; BF16 median 0.09 to 0.29%, p95 0.5 to 1.3%, max up to 101%; TF32 median 0.02 to 0.06%, p95 0.12 to 0.17%, max up to 7%; F16 + TF32 median at most 0.09%, p95 at most 0.24%, max up to 12%.

Parity lanes on S (`DepthPro2GpuParityTests`, against the CPU F32 lane; the exact lanes pin `numerics.depthPro2Attention=f32`): exact CUDA at most 3.5e-5 as before; the default F16 lane image inverse depth 3.2e-4, f_px 4.8e-4, joint views 1.2e-3, unbuffered video 4.0e-3 at most. Not measured: L and H+ (4090), real video.

## Depth Pro 2 S and B on CUDA against the official Python, same inputs

(`tests/python-reference/bench_depth_pro2.py`) ✅ the engine takes about 1.0 times Python's warm time (F16 attention default)

2026-12-04, RTX 3060 12 GB (driver 610.88), main `1d0aafce2`, shared GPU lock held. Inputs, identical: PNG crops of `docs/Research/images/world-viewer-w-held.jpg`: image 1024x576, 3 views 768x432, 12 frames 384x216 (window 4, overlap 2).

Python: official `ml-depth-pro-2` @`aa389cbb`, timm 1.0.27, torch 2.6.0+cu124, fp32, matmul TF32 off, cuDNN TF32 default on, model resident, synchronised warm medians after one cold call.

Warm image, median ms: Python S 108, B 200; engine S 103, B 202 (min 98 and 198); engine with `numerics.depthPro2Attention=f32` (exact) S 151, B 277. Python views / buffered: S 179 / 176, B 341 / 390 ms.

Engine CLI process wall (new process, load included): image S 1.85 s, B 2.11 s; views 2.06 and 2.40 s; buffered 2.45 and 2.92 s. Peak: torch allocated S 451 MiB, B 962 MiB; engine whole card over its pre-run baseline S 0.80 GB, B 1.34 GB. **Not measured:** the engine's warm time for views and video; L and H+ (4090).

## Depth Pro 2 L and H+ on the RTX 4090, engine against engine

(arms: A default F16 fused attention, B `numerics.depthPro2Attention=f32`, C `numerics.convCudnnF32=false`, D both) ✅ ran; no Python reference on the box, so no claim against Python; no depth-error table (numpy not installed)

2026-12-04, RTX 4090 (driver 595.99.02, CUDA 13.2, cuDNN 9.24.0), main `74352ee8f` (alpha.462), the F32 L and H+ files, `docs/Research/images/world-viewer-w-held.jpg` (1024x640); a live Swarm (about 440 MiB) and a remote-desktop process (about 420 MiB) shared the card; host RAM never below 54 GiB.

CLI wall s, three runs (first cold): L A 7.95 / 2.44 / 2.46, B 2.3, C 2.4, D 2.2; H+ A 15.60 / 3.22 / 3.21, B 3.1, C 3.1, D 3.0. Peak VRAM over the pre-run use, MiB: L A 2850, B 2880, C 4768, D 3838; H+ A 5226, B 5384, C 7140, D 6405. f_px 1475.788 (A), 1475.436 (B), 1475.880 (C), 1475.435 (D) for both sizes (0.03% apart).

Warm in-process (synthetic 1024x576, 25 calls, two interleaved passes), median ms: L A 143 to 145, B 188 to 189, C 156 to 162, D 191; H+ A 214 to 223, B 282, C 225 to 232, D 284 to 286 (min within 5% of median except C).

Encoder A / B: L 55 / 90 ms, H+ 125 / 183; head with the cuDNN route L 42, H+ 43, without 52 and 53; focal estimator 42 to 50; uploads 18 per call.

## Depth Pro 2 metric depth through SwarmUI

(extension route `HartsyInferenceMetricDepth`, one image; extension PR #63) ✅ S and B on CUDA through a separate Swarm: metres bit-identical to the engine CLI

2026-12-03, RTX 3060 (lock held, ComputeBackend `cuda` set explicitly), a separate SwarmUI v0.9.8.4 (core `995be27a`, own data dir and models root; the user's Swarm untouched), engine alpha.460 from nuget.org.

Request `POST /API/HartsyInferenceMetricDepth`: `image` data URL of the 1024x576 crop, `model` `depthpro2-s` or `-b`, `focal_px` 0, `return_arrays` true on the last call.

Response: `focal_px` 1459.355 (the CLI's), valid 99.98% (S) and 100% (B), min / median / max S 3.70 / 27.59 / 5552 m, B 4.21 / 22.59 / 1252 m, a `depth_image` PNG (looked at: figure white, cars mid grey, background dark).

Engine call `elapsed_seconds` S 0.47 s first call then 0.23 to 0.29, B 0.35 to 0.47; max absolute difference to the CLI 0 for both sizes. An earlier S call with ComputeBackend auto ran on Vulkan and returned a plausible map (not compared).

**Not verified:** the live Swarm, the web UI, L and H+, images over 16384 patch tokens, the returned PNG as a ControlNet image (documented: Preprocessor None).
