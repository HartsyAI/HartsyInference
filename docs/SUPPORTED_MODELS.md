# Supported models

Check the catalog for the version you run. It records model IDs and maturity. A particular checkpoint,
backend, feature or host may have narrower coverage. Follow the evidence links below before choosing a deployment.

```bash
hartsy list
hartsy list image --verified
# From a checkout
dotnet run -c Release -f net10.0 --project src/HartsyInference.Cli -- list video
```

HTTP hosts can use [GET /admin/catalog](../src/HartsyInference.API/Endpoints/AdminEndpoints.cs)
with optional `?modality=image`. In .NET, use [ModelCatalog](../src/HartsyInference.Engine/Registry/ModelCatalog.cs)
(`All`, `ForModality`, `Find`). Check `CatalogEntry.CliDrivable` separately. Search the
[registry](../src/HartsyInference.Engine/Registry/) for split catalogs. A recipe, local path or model
class can exist without a catalog ID.

[DreamLite2 Base and Mobile](Checklists/Parity/Image.md#dreamlite2-base-and-mobile) run on CPU and CUDA.
Validation is partial. The weights are licensed CC BY-NC 4.0. Keep each variant's original folder layout. Select the
transformer file explicitly when using a quant. Base defaults to 20 steps and CFG 7.5. Mobile uses four
steps with CFG 1 and no negative prompt. Use multiples of 32. Reference editing uses up to eight images
resized to the target grid and fixed Base edit guidance of 4 for text and 1.5 for images.

```bash
hartsy image "A red apple on a wooden table" -b cuda --model-path DreamLite2-mobile/transformer/diffusion_pytorch_model.safetensors --width 256 --height 256 --seed 42 -o apple.png
```

| [Status](../src/HartsyInference.Engine/ModelStatus.cs) | What it establishes |
|---|---|
| Verified | Catalog records end-to-end reference verification for the listed path. |
| ValidationPending | Implemented. Numerical validation remains open. |
| Structural | Interfaces exist. Check the remaining forward path before trying a run. |

## Status documents

| CLI filter | Examples and known gaps |
|---|---|
| `image` | [SDXL, FLUX, Qwen-Image, Open Vision Banana, Fibo](Checklists/MODEL_STATUS_IMAGE.md) |
| `video` | [Wan, LTX, Duo, MovieRoll, FastFrames](Checklists/MODEL_STATUS_VIDEO.md) |
| `speak`, `music`, `transcribe` | [Synthesis, transcription, separation and music](Checklists/MODEL_STATUS_AUDIO.md) |
| `vision` | [Detection, segmentation, depth and matting](Checklists/MODEL_STATUS_VISION.md) |
| `3d` | [Mesh, splat, texture and rigging](Checklists/MODEL_STATUS_3D.md) |
| `world` | [World models and streaming](Checklists/MODEL_STATUS_WORLD.md) |
| `text` | [Language, vision-language and embedding models](Checklists/MODEL_STATUS_LLM.md) |

See [all CLI filter names and aliases](../src/HartsyInference.Engine/Modalities.cs).
Use [numerical evidence](Checklists/PARITY_VERIFICATION.md) for the exact tests and
[Vulkan status](Checklists/VULKAN_STATUS.md) for device runs. Check each checkpoint's licence and access requirements.
