# Vision

[Legend](MODEL_STATUS.md) · [Catalog](../SUPPORTED_MODELS.md) · [Evidence](Parity/Vision.md)

For generative segmentation, normals and inverse depth, see
[Open Vision Banana](MODEL_STATUS_IMAGE.md#open-vision-banana).
[VLM tower comparisons](MODEL_STATUS_LLM.md) cover a separate path.

## Detection and embeddings

The 2026-07-22 CLI download pass covered CLIP, SigLIP, DINOv2, RT-DETR, Grounding DINO,
ClipSeg, SAM 2, Depth-Anything-V2, HED, Lineart, NormalBAE, UperNet and RMBG-1.4.
`yolo8`, `yolo11` and `yolov8-face` still need folded safetensors for this path.
The safe pickle reader cannot load the Ultralytics module graph.
ArcFace uses offline `convert_arcface_onnx.py` despite raw ONNX support elsewhere.

| Model | Status | Notes |
|---|---|---|
| **CLIP** (ViT-L/14, H/14, bigG/14) | ✅ | Real `openai/clip-vit-large-patch14` loads; L2 norm == 1.0, self-sim == 1.0, semantic ranking matches published OpenAI numbers. Bit-exact HF diff is the one remaining diagnostic. |
| **YOLOv8** (n/s/m/l/x) | 🔧 (catalog: validation pending) | End-to-end on real `yolov8n-folded.safetensors`; bus.png detects 4 persons + 1 bus, matching Ultralytics one-for-one. Output shape `[1,84,8400]`. |
| **YOLO11** (n/s/m/l/x) | 🔧 (catalog: validation pending) | End-to-end on real `yolo11n.pt` → safetensors; bus.png output exactly matches Ultralytics YOLO11n (bus 0.940 + 4 persons). |
| **RT-DETR** (`PekingU/rtdetr_r18vd`) | ✅ | **Real-weight VERIFIED (2026-07-17)** vs transformers `RTDetrForObjectDetection` on bus.png: top-detection **box IoU 0.9996**, score **corr 1.0000**, all 5 detections matched (bus + 4 persons), exact labels. ([details](#rt-detr)) |
| **Grounding DINO** (open-vocab detection, `IDEA-Research/grounding-dino-tiny`) | ✅ | **Real-weight VERIFIED end-to-end (2026-07-17)** vs transformers `GroundingDinoForObjectDetection` on the COCO cats image + `"a cat. a remote control."` (CPU backend). ([details](#grounding-dino)) |
| **SAM 2 / MobileSAM** | ✅ | **Real-weight VERIFIED (2026-07-17, `facebook/sam2-hiera-tiny`):** Hiera windowed-attn encoder + two-way mask decoder built; best-mask **IoU 0.9972** vs HF `Sam2Model`, image-embed **corr 0.999**. ([details](#sam-2--mobilesam)) |
| **Face detection / landmarks** | 🔧 (catalog: validation pending) | **Real-weight VERIFIED (2026-07-17, `akanametov/yolo-face` widerface-Pose):** YOLOv8-Face detector (v8 trunk + `cv4` 5-pt landmark branch) → box **IoU 0.9999**, landmark **mean 0.025 px / max 0.042 px** vs ultralytics; detector → `FaceAlignment` → `ArcFace` **512-d L2-norm 1.0**. ([details](#face-detection--landmarks)) |

DINOv3 H+/16 at 1024 px matched Hugging Face to final norm relRMS 1.2e-5
(CPU F32, 2026-11-17, knight). L/16 at 448 px reached peak-relative error ≤1.4e-6
(2026-11-07). S/B were config-only. DINOv3 has a separate Meta licence.

## Depth

- Depth Pro 2 S, B, L and H+ cover images, joint views and video.
  [Precision comparisons](Parity/Vision.md) distinguish exact F32, TF32 and fused F16.
  Use `numerics.depthPro2Attention=f32` for the CUDA exact-attention comparison.
- Depth Anything 3 small/base have CPU comparisons. Small, mono-large and metric-large
  have CUDA checks. Still compare base on GPU, Vulkan, OpenCV 504 px resize and upstream's
  sampled sky fill above 100k non-sky pixels. Pose input, ray poses and confidence remain open.
  Check restrictions separately for large, giant, nested and the conflicting large-1.1 terms.

### Depth-Anything-V2

Real-weight parity vs the OFFICIAL DepthAnything/Depth-Anything-V2 implementation on a fixed 280×378 input (non-square → exercises pos-embed interpolation), CPU backend (2026-07-16): **ViT-S depth avg err 2.1e-6, ViT-L 4.5e-5 (rel 2.9e-7)**; all 17 tapped stages ≤ 4.5e-5 (test `DepthAnythingParityTests`, oracle `dump_depth_anything.py` + `diff_depth_anything.py`). Reuses the shared `Dinov2VisionEncoder` (new `EncodeIntermediates` taps 4 blocks + final norm; dinov2-exact bicubic pos-embed interpolation for non-native grids) + new `DptHead` (reassemble → fusion w/ residual conv units → depth convs). Root-cause fix along the way: DINOv2 MLPs are **exact-erf GELU** — the backend tanh `Gelu` drifted feats ~5e-3 rel over 24 layers → new `IBackend.GeluErf` (host default + `gelu_erf_f32` PTX, CUDA-verified 4.4e-7). Preprocessor matches the official cv2 INTER_CUBIC lower-bound-518/multiple-of-14 transform (avg err 1.1e-5); postprocess = align-corners bilinear back-resize + min-max → [0,1] grayscale (the ComfyUI/ControlNet conditioning form). ViT-B fits via `DepthAnythingPreset.Base` (config-only, unverified). Ckpts: HF `depth-anything/Depth-Anything-V2-{Small,Large}` `.pth`, loaded natively via `PytorchPickleLoader` + in-loader hub→HF key remap w/ fused-qkv split. Files: `src/HartsyInference.Vision/DepthAnything/`.

### HED / SoftEdge

Real-weight parity vs controlnet_aux `HEDdetector` on a fixed 320×256 image, CPU backend (2026-07-16): **fused edge avg err 3.9e-8**, all 5 side logits ≤ 1.1e-5; e2e uint8 forms code-exact (softedge mismatch 1.2e-5, safe 0, scribble 5.9e-4 — the scribble path re-implements cv2 GaussianBlur (auto-ksize 25/19, reflect-101) + 4-direction line NMS + binarize in C#). Test `HedParityTests`, oracle `dump_hed.py` + `diff_hed.py`. VGG16-style 5-block trunk w/ 1×1 side projections, bilinear fuse + mean + sigmoid; input is raw [0,255] RGB minus a learned shift. Ckpt: HF `lllyasviel/Annotators/ControlNetHED.pth` (sha256 `5ca93762ffd68a29fee1af9d495bf6aab80ae86f08905fb35472a083a4c7a8fa`), loaded via `PytorchPickleLoader`. Files: `src/HartsyInference.Vision/Annotators/Hed*`.

### Lineart

Real-weight parity vs controlnet_aux `LineartDetector` on a fixed 320×256 image, CPU backend (2026-07-16): **line avg err 1.6e-8 (realistic) / 3.8e-8 (coarse)**, all stages ≤ 2.1e-6; e2e inverted uint8 conditioning map **bit-exact** (mismatch 0). Test `LineartParityTests`, oracle `dump_lineart.py` + `diff_lineart.py`. Compact ResNet UNet (reflection-pad 7×7 stem, 2× stride-2 down, 3 res blocks, 2× ConvTranspose up, sigmoid head); affine-free InstanceNorm realized as per-channel `GroupNorm`; the detector's `255 − x` inversion (white lines on black — the CN conditioning form) lives in `LineartPreprocessor`. Ckpts: HF `lllyasviel/Annotators/sk_model.pth` (sha256 `c686ced2a666b4850b4bb6ccf0748031c3eda9f822de73a34b8979970d90f0c6`) / `sk_model2.pth` (sha256 `30a534781061f34e83bb9406b4335da4ff2616c95d22a585c1245aa8363e74e0`). Files: `src/HartsyInference.Vision/Annotators/Lineart*`.

### NormalBAE

Real-weight parity vs controlnet_aux `NormalBaeDetector` on a fixed 320×256 image, CPU backend (2026-07-16): **out_res1 avg err 7.9e-6**, all 14 stages ≤ 8.9e-6, e2e uint8 normal-RGB mismatch 1.5e-4. Test `NormalBaeParityTests`, oracle `dump_normalbae.py` + `diff_normalbae.py`. Full tf_efficientnet_b5_ap encoder port (39 MBConv/DS blocks w/ squeeze-excitation, TF SAME asymmetric padding on stride-2 depthwise convs, BatchNorm eps 1e-3 folded into convs at load) + NNET decoder (conv/BN up pyramid + dense test-mode per-pixel 1×1-conv MLP refinement at 1/4, 1/2, 1/1 + `norm_normalize`). Training-time uncertainty-guided sparse sampling intentionally not ported. Ckpt: HF `lllyasviel/Annotators/scannet.pt` (sha256 `03dbf1600c51ee3d45c29f77b77bf1a3b7a24c3452dba62a4ae658f37330c209`). Files: `src/HartsyInference.Vision/Annotators/NormalBae*`.

### UperNet-Seg

Real-weight parity vs transformers `UperNetForSemanticSegmentation` (`openmmlab/upernet-convnext-small` — the diffusers-documented annotator for `control_v11p_sd15_seg`) on a real 512² image (bus.png), CPU backend (2026-07-16): all 7 tapped stages at float noise (**feat_0..3 ≤ 6.8e-7, psp_out 7.0e-7, fpn_out 1.3e-6, logits_q 5.7e-6** vs ref mean abs 15.3), **per-pixel argmax class agreement 100.000%** (0/262144; ≥99% is the documented interpolation-boundary tolerance), ADE20K palette **byte-exact** vs controlnet_aux `ade_palette()`. Test `UperNetSegParityTests`, oracle `dump_upernet_seg.py` + `ade20k_palette.json`. ConvNeXt-Small trunk (4×4/4 stem, depths 3/3/27/3, dims 96/192/384/768; 7×7 depthwise + channels-last LN + 4× erf-GELU MLP, layer-scale folded into pwconv2 at load) + UperNet head (PSP scales 1/2/3/6 + FPN @512ch, BatchNorm eps 1e-5 folded via the shared `ConvBnFold`), logits bilinearly upsampled align_corners=False. Chosen over comfyui_controlnet_aux's UniFormer (needs the bundled custom-mmcv fork — not runnable in a plain venv) and OneFormer (1GB+ ckpts, deformable-attn transformer decoder). Ckpt: HF `openmmlab/upernet-convnext-small/pytorch_model.bin` (327MB F32, sha256 `76c163aa531ab7edfb3a77bbcc039e340645aa0ffe2b0ffcfc68755f550c76ea`), loaded via `PytorchPickleLoader`; auxiliary FCN head (training-only) skipped. Files: `src/HartsyInference.Vision/Annotators/UperNetSeg*` + `Ade20kPalette`.

## Matting

### BiRefNet

Read the checkpoint column before generalizing a v1 result. Catalog variants with header-only checks still need real-weight runs.

| Id | Repo | Backbone, stored | Input | Checked on real weights |
|---|---|---|---|---|
| `birefnet` | `Comfy-Org/BiRefNet` (same bytes as `ZhengPeng7/BiRefNet`) | Swin-L, F16 | 1024x1024 | CPU, CUDA, Vulkan |
| `birefnet-matting` | `ZhengPeng7/BiRefNet-matting` | Swin-L, F32 | 1024x1024 | CPU, CUDA. Matting for 3D and the H3 orbit preset |
| `birefnet-lucida` | `Comfy-Org/BiRefNet` `lucida.safetensors` | Swin-L, F32 | 1024x1024 | CPU, CUDA. Same bytes as the first release of `egeorcun/lucida` (`0c1a2831`, 2026-07-13), not its current v7 |
| `birefnet-512` | `ZhengPeng7/BiRefNet_512x512` | Swin-L, F16 | 512x512 | CPU, CUDA |
| `birefnet-hr` | `ZhengPeng7/BiRefNet_HR` | Swin-L, F16 | 2048x2048 | CPU, CUDA |
| `birefnet-dynamic` | `ZhengPeng7/BiRefNet_dynamic` | Swin-L, F16 | the image's own size | CPU, CUDA |
| `birefnet-lite` | `ZhengPeng7/BiRefNet_lite` | Swin-T, F32 | 1024x1024 | CPU, CUDA |
| `birefnet-lite-2k` | `ZhengPeng7/BiRefNet_lite-2K` | Swin-T, F32 | 2560x1440 | CPU, CUDA |
| `birefnet-portrait`, `-cod`, `-dis5k`, `-hrsod`, `-legacy` | `ZhengPeng7/BiRefNet-portrait`, `-COD`, `-DIS5K`, `-HRSOD`, `-legacy` | Swin-L, F32 | 1024x1024 | header only; the shape and size of `birefnet` |
| `birefnet-hr-matting`, `birefnet-dynamic-matting` | `ZhengPeng7/BiRefNet_HR-matting`, `_dynamic-matting` | Swin-L, F16 | as `-hr`, `-dynamic` | header only |
| `birefnet-lite-matting` | `ZhengPeng7/BiRefNet_lite-matting` | Swin-T, F16 | 1024x1024 | header only |

### BiRefNet-v2

A second network behind the same `BiRefNetMatter`, which tells v1 from v2 by the checkpoint: no tensor name is shared. The image runs once through a DINOv3 ViT at 1024x1024 (`Dinov3VisionEncoder`, raw output after four blocks); every decoder stage takes the image again as overlapping patches, gated by window attention (convolutions at full resolution), and the first three stages are scaled by an edge gate.

| Id | File in `Comfy-Org/BiRefNet-v2` (BF16) | Backbone | Checked on real weights |
|---|---|---|---|
| `birefnet-v2-dis5k` | `birefnet_v2_dis5k_bf16.safetensors` | ViT-L/16 | CPU, CUDA, Vulkan |
| `birefnet-v2-lite-dis5k` | `birefnet_v2_lite_dis5k_bf16.safetensors` | ViT-S+/16 | CPU, CUDA, Vulkan |
| `birefnet-v2-cod`, `birefnet-v2-hrsod` | `birefnet_v2_cod_bf16.safetensors`, `birefnet_v2_hrsod_bf16.safetensors` | ViT-L/16 | header only; the names and shapes of `birefnet-v2-dis5k` |

See [stage evidence](Parity/Vision.md) for CPU, CUDA and Vulkan coverage
and [performance](../../benchmarks/scoreboards/IMAGE.md) for timings.

### RMBG-1.4

`briaai/RMBG-1.4` at 1024² on a 4090 (2026-07-01) matched upstream with maxAbs 2.9e-6 and
correlation 1.00000000 (`RmbgParityTests`, `dump_rmbg.py`). A chair cutout passed visual inspection.
The loader folds BatchNorm and expands dilated kernels. `RmbgBackgroundRemover` provides the matte
and grey composite for 3D inputs. `VisionMode.BackgroundRemoval` returns straight 8-bit
`ImageData.Alpha`. `ImageRequest.RemoveBackground` returns `ImageResult.Alpha` after refinement and
segmentation, preserving RGB.

### RMBG 3.0

`rmbg3-int8` is a four-step Fibo 2.0 edit under CC BY-NC 4.0. Use the pinned
Comfy-Org INT8 encoder. A wrong hash is refused. CUDA ran on a 4090 and on a 3060
(the latter with 389 MiB free at peak on one photo). An isolated SwarmUI instance
ran Remove Background Model on alpha.457. See [evaluation](../Research/RMBG3_EVALUATION.md)
and [reference comparison](Parity/Vision.md).

Still test multiple images, additional precisions, larger inputs on 12 GB and CPU completion.
BF16 spilled into host memory. Test the post-generation `--remove-background-model` GPU
choice separately (default RMBG-1.4). VRMBG-3.0 is excluded and requires separate terms.

### Real-ESRGAN

`VisionMode.Upscale` supports x4plus, x2plus and x4plus-anime-6B. Infer scaling from
`conv_first` (12 channels for x2), as both upsampling stages exist in every checkpoint.
For x2, reflect odd sides to even before channel-major unshuffle and tiling.

**Parity (2026-11-03).** `RealEsrganParityTests` against `tests/python-reference/real_esrgan_reference.py`, a float64
numpy transcription of BasicSR's `RRDBNet` and RealESRGANer's pre/post-processing at the official CLI defaults (pre_pad 0,
untiled). Real weights (Comfy-Org/Real-ESRGAN @5fd49b7b27, `RealESRGAN_x4plus.safetensors`, 16×12 crop): network max
\|Δ\| 1.7e-6, pipeline bytes all identical. Seeded tiny x4 and x2 networks committed under `TestData/RealEsrgan` run in the
CPU lane (max \|Δ\| 1.0e-7, bytes identical; the x2 case has an odd width, so it checks the pad and unshuffle). **Open:**
x2plus and anime-6B on real weights; tiled output (the engine ramp-blends overlapping tiles, RealESRGANer crops `tile_pad`
margins, so the two differ near seams by design).

### ArcFace IR-50

`w600k_r50.onnx` (buffalo_l, 2026-07-16) versus ONNX Runtime on random input and two portrait
crops gave 512-dimensional embedding cosine 1.000000, maxAbs ≤6.4e-6 and stage correlation 1.0.
The per-stage debug test was retired. The converter folds the final normalization into `fc`,
uses depthwise 1×1 for block input scale/shift and derives block counts from the keys.
`FaceAlignment` fits a non-reflective similarity to the 112×112 template using YOLO11-pose eyes
and nose. This omits the two mouth points used by SCRFD. See `FaceAlignmentTests` and
[IP-Adapter FaceID](Parity/Image.md).

### RT-DETR

**Real-weight VERIFIED (2026-07-17)** vs transformers `RTDetrForObjectDetection` on bus.png: top-detection **box IoU 0.9996**, score **corr 1.0000**, all 5 detections matched (bus + 4 persons), exact labels. Full faithful port replacing the earlier invented-key stand-in (0/526 keys had matched): **ResNet-18vd** backbone (deep 3-conv stem + vd avg-pool downsample), **hybrid encoder** (AIFI with separate q/k/v + 2D sincos pos on Q/K + float64 freq arithmetic + GELU-erf FFN; CCFM CSPRepLayer/RepVGG fpn/pan), **two-stage query selection**, **HF multi-scale deformable decoder** (bilinear grid_sample, align_corners=False, iterative box refine, per-layer heads). `RtDetrCheckpointConverter` folds all three unfolded-BN naming conventions into conv-with-bias; all 526 keys map. Env-gated `RealWeights_Parity_BusImage` (`RTDETR_PATH`) passes. CPU-parity port (host-loop deformable sampler); GPU-kernel routing is a follow-up. Files: `src/HartsyInference.Vision/Detection/RtDetr*`.

### Grounding DINO

**Real-weight VERIFIED end-to-end (2026-07-17)** vs transformers `GroundingDinoForObjectDetection` on the COCO cats image + `"a cat. a remote control."` (CPU backend). Full faithful port replacing the earlier structural stand-in: **Swin-T backbone** (shifted-window MSA + relative-position bias + patch merging; 3 feature maps corr **1.000000**), **neck** (input_proj 1×1/3×3 convs + GroupNorm + DETR sine positions + level embed; corr **1.0**), **BERT-base text tower** (special-token block self-attention mask + reset position ids + text_projection; `text_features` corr **1.000000**), **cross-modality enhancer encoder** (6× MS-deformable image self-attn with bilinear grid_sample + bi-directional image↔text fusion + text self-attn enhancer; `encoder_vision` corr **0.99948**, `encoder_text` **0.99899**), **two-stage query selection**, **6-layer decoder** (self / text-cross / deformable-cross attn + iterative box refinement), contrastive class head + shared box head, and the sigmoid/threshold/phrase-decode post-process. End-to-end from raw `pixel_values`+`input_ids`: all 3 oracle detections reproduced — **a cat IoU 0.9990, a cat IoU 0.9992, a remote control IoU 0.9941**, exact labels, scores within ~0.03. Along the way **BERT was hoisted** from `HartsyInference.Audio` into `HartsyInference.ModelAssets.TextEncoders.Bert` (shared by Audio + Vision; self-contained, IBackend-only, with an added position-id + additive-mask overload); Audio consumers updated. Env-gated `GroundingDinoRealWeightParityTests` (`GROUNDING_DINO_PATH` = `model.safetensors`, `GROUNDING_DINO_REF` = `oracle.py` dumps) validates every stage boundary. Encoder/backbone run as host loops (CPU e2e ≈ 11 min); GPU-kernel routing is a follow-up. Files: `src/HartsyInference.Vision/Detection/GroundingDino/`.

### SAM 2 / MobileSAM

**Real-weight VERIFIED (2026-07-17, `facebook/sam2-hiera-tiny`):** Hiera windowed-attn encoder + two-way mask decoder built; best-mask **IoU 0.9972** vs HF `Sam2Model`, image-embed **corr 0.999**. Bringup fixed 7 real arch bugs (mask-decoder `mlp.layers` keys, `global_att_blocks`, bicubic pos-embed, FPN nearest top-down, high-res feature path, `obj_score_token` off-by-one, dense no-mask embed + IoU sigmoid). `Sam2RealWeightParityTests` (env-gated `SAM2_CHECKPOINT_PATH`+`SAM2_REF_DIR`) passes; seg-overlay artifact produced.

### Face detection / landmarks

**Real-weight VERIFIED (2026-07-17, `akanametov/yolo-face` widerface-Pose):** YOLOv8-Face detector (v8 trunk + `cv4` 5-pt landmark branch) → box **IoU 0.9999**, landmark **mean 0.025 px / max 0.042 px** vs ultralytics; detector → `FaceAlignment` → `ArcFace` **512-d L2-norm 1.0**. Reuses the verified YOLO stack; guessed key layout was correct. Env-gated `YOLOV8_FACE_PATH`+`ARCFACE_WEIGHTS_PATH` integration test passes.

## Remaining work

- Check additional YOLO variants and CLIP exact Python parity.
- Deferred towers and segmenters include EVA-CLIP, AM-RADIO, UniFormer and OneFormer.
- Check full acquisition paths for converted models, in addition to local-file inference.
