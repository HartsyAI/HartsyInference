# Comfy Tatami material maps

The [Apache-2.0 release](https://huggingface.co/Comfy-Org/Comfy-Tatami/tree/d80a590524a01086eb7b2dd6af3bdcbc0a3dd085) supplies one Qwen-Image-Edit-2509 INT8 ConvRot base and five rank-128 LoRAs. The [image-to-material template](https://github.com/Comfy-Org/workflow_templates/blob/0b7d926a3ea5e40a26e930dae06813d79c572b45/templates/image_tatami_i2mat.json) starts with one flat texture. A text-to-material workflow first creates that texture in a separate generation.

## What each pass loads

Use model-only strength 1 and wrap both axes in the transformer and autoencoder. Encode the input once for each distinct VAE. Never merge two of these adapters into one pass. Nodes 52–54 supply the common base. The table follows each sampler's actual input links.

| Map | Adapter node | Conditioning / VAE | Sampler → decode → optional postprocess → save | PNG |
|---|---|---|---|---|
| Base color | 49 | albedo 50 / 51 | 63 → 102 → 67 → 69 | sRGB RGB8 |
| Roughness | 55 | albedo 50 / 51 | 62 → 103 → 66 | scalar 8 |
| Ambient occlusion | 68 | depth 71 / log stage 2 72 | 74 → 107 → 79 | scalar 8 |
| Height | 70 | depth 71 / log stage 2 72 | 78 → 106 → 81 → 82 | scalar 16 |
| Normal | 83 | normals 84 / 85 | 88 → 110 → 90 → 91 | vector RGB8 |

Use one conditional branch with the stored embedding, noise disabled and Euler sigmas 0.5 → 0. Node 53 selects shift 1.73 and [img_to_img_velocity](https://github.com/Comfy-Org/ComfyUI/blob/f9d2c1082613bce3cbf0c41a8285bc6a91a9f9a6/comfy/model_sampling.py). The input is the encoded texture. Denoised output equals input minus the model prediction. Do not multiply that prediction by sigma again. The template has no text encoder, negative prompt, CFG pair, mask, regional prompt, ControlNet, IP adapter or refiner.

[Marigold postprocessing](https://github.com/Comfy-Org/ComfyUI/blob/f9d2c1082613bce3cbf0c41a8285bc6a91a9f9a6/comfy_extras/nodes_marigold.py) normalizes signed normal vectors per pixel, applies the sRGB transfer to base color and inverts the normalized channel mean for height. Height normalization uses the entire image and a 1e-6 floor. AO and roughness go straight to [grayscale saving](https://github.com/Comfy-Org/ComfyUI/blob/f9d2c1082613bce3cbf0c41a8285bc6a91a9f9a6/comfy_extras/nodes_images.py). Preserve floating point samples until export. Keep data maps out of color correction in the viewer.

## Engine integration and validation

| Path | Reuse | Material behavior |
|---|---|---|
| Qwen backbone | Swarm's `qwen-image-edit-plus` class, `QwenImageVariants`, `QwenImageRecipe`, `QuantizedWeightPolicy`, `QwenImageTransformer` | Use the 16-channel latent, two-by-two patches and timestep 0.5 from [Comfy's transformer](https://github.com/Comfy-Org/ComfyUI/blob/f9d2c1082613bce3cbf0c41a8285bc6a91a9f9a6/comfy/ldm/qwen_image/model.py). Generic Qwen editing uses a different conditioning path. |
| Conditioning and loading | `CheckpointSource`, `LoraStack`, `QwenImagePipeline` and `VaeTiling` | Start each pass on a copy of the base weight dictionary. Runtime LoRA terms stay with their map. Cancel at map and transformer block boundaries. |
| Outputs | `TatamiMap`, `Srgb`, `PngEncoder` | `IImagesService.GenerateMaterialAsync` returns the selected PNGs in request order. ThreeD stores those originals and records a separate per-step viewer assignment. |

The material path uses the existing joint projections and attention layer. Image query blocks see a complete period of keys centered on the block. The rotary positions of wrapped keys change by one grid period. Text keys shift with the window. Text queries use the ordinary joint grid. See [ComfyUI's torus implementation](https://github.com/Comfy-Org/ComfyUI/blob/f9d2c1082613bce3cbf0c41a8285bc6a91a9f9a6/comfy/ldm/modules/torus.py). The CPU test compares the result to direct attention on a rolled 4×4 grid.

The [reference VAE](https://github.com/Comfy-Org/ComfyUI/blob/f9d2c1082613bce3cbf0c41a8285bc6a91a9f9a6/comfy/sd.py#L1303-L1317) repeats the image on both axes before the encoder and the latent before the decoder. Repeat by 18 latent cells, or 144 pixels, on each side. Crop those cells after encoding and the corresponding pixels after decoding. Both attention and normalization see the extended field. Keep ordinary convolution padding inside each VAE pass. A 512² texture becomes 800² inside the VAE. The transformer still processes the original latent grid.

### Reproducing the check

Set `paths.modelsRoot` to a Swarm models directory. The base belongs under `Stable-Diffusion`, adapters under `Lora`, the three conditionings under `Embeddings` and the VAEs under `VAE`. The engine also searches the folders in the table below. It does not download files during inference.

For a real-weight run, set `HARTSY_GPU_TEST_KNOBS=paths.modelsRoot=<model root>`, `TATAMI_INPUT` to a PNG and `TATAMI_OUT` to a scratch folder. Run `TatamiRealWeightsTests.SelectedMapsFromOneTexture` in HartsyInference.Engine.Tests. Optional `TATAMI_MAPS` accepts comma-separated map names. Use the same image with the upstream image-to-material workflow. The comparison fixture is the first frame of FFmpeg's `testsrc2=size=256x256`.

### Reference comparison

Use [whole-image wrapping](#whole-image-wrapping) for alpha.508. The
[earlier convolution-only results](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/docs/Research/TATAMI_ARCHITECTURE.md#reference-comparison) used the same
ComfyUI PNGs. On RTX 3060 12 GB, 2026-12-24, the 256² diagnostic took 29 m 52 s
streamed and 22 m 17 s in ComfyUI (torch 2.6.0+cu124, VRAM offload, async offload off,
4 GB reserved). Device peak sampled 3,458 MiB including other users.

### Larger material comparisons

512² grayscale scikit-image 0.25.2 inputs. Times are alpha.505 `f3b3d5756` / ComfyUI.
Cache and offload settings affect them. ComfyUI used `--novram --disable-pinned-memory
--disable-dynamic-vram --disable-async-offload`.

| Input | SHA-256 | Time |
|---|---|---|
| [Brick](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.brick) | `7966caf324f6ba843118d98f7a07746d22f6a343430add0233eca5f6eaaa8fcf` | 717 / 455.11 s |
| [Grass](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.grass) | `b6b6022426b38936c43a4ac09635cd78af074e90f42ffa8227ac8b7452d39f89` | 455 / 542.40 s |

### Whole-image wrapping

RTX 3060, 2026-12-24 to 25, `8601e9002`. All 723 adapter tensors matched per map.
Height stayed 16-bit. Height and roughness pixels matched between two- and five-map runs.
MAE averages absolute differences across channels after dividing decoded PNG samples by
their integer maximum. Rim MAE uses only outer rows and columns with corners counted once.
Old means convolution-only. Max error and Pearson r refer to the new build.

| Input | Map | Old MAE | New MAE | Maximum error | Pearson r | Old rim MAE | New rim MAE |
|---|---|---:|---:|---:|---:|---:|---:|
| Diagnostic | Base color | 0.007062 | 0.004643 | 0.149020 | 0.999808 | 0.089899 | 0.008221 |
| Diagnostic | Roughness | 0.039627 | 0.006530 | 0.031373 | 0.996386 | 0.046636 | 0.006009 |
| Diagnostic | Height | 0.033483 | 0.030946 | 0.123140 | 0.991329 | 0.027361 | 0.040111 |
| Diagnostic | AO | 0.010155 | 0.005546 | 0.086275 | 0.996802 | 0.024560 | 0.006055 |
| Diagnostic | Normal | 0.001535 | 0.000652 | 0.023529 | 0.999976 | 0.002125 | 0.000491 |
| Brick | Base color | 0.006771 | 0.003873 | 0.023529 | 0.999621 | 0.032347 | 0.004242 |
| Brick | Roughness | 0.033222 | 0.011380 | 0.047059 | 0.998255 | 0.038650 | 0.010310 |
| Brick | Height | 0.056733 | 0.006525 | 0.141314 | 0.999722 | 0.137013 | 0.007554 |
| Brick | AO | 0.001655 | 0.002621 | 0.019608 | 0.984390 | 0.012060 | 0.002214 |
| Brick | Normal | 0.003302 | 0.001355 | 0.031373 | 0.999927 | 0.005244 | 0.001470 |
| Grass | Base color | 0.003304 | 0.002271 | 0.023529 | 0.999106 | 0.029017 | 0.002355 |
| Grass | Roughness | 0.001920 | 0.001006 | 0.007843 | 0.994436 | 0.010063 | 0.001128 |
| Grass | Height | 0.019169 | 0.009964 | 0.164996 | 0.995243 | 0.059248 | 0.009090 |
| Grass | AO | 0.019891 | 0.018093 | 0.254902 | 0.995889 | 0.035204 | 0.017428 |
| Grass | Normal | 0.007818 | 0.003540 | 0.109804 | 0.999706 | 0.025014 | 0.003439 |

Whole-image MAE decreased in 14 of 15 cases. Brick AO increased by 0.000966 despite improved maximum and rim errors. Diagnostic height improved overall but worsened at its rim. Mean normal errors were 0.207°, 0.407° and 0.898° for the diagnostic, brick and grass respectively. Roughness still differs by material. Against the FP32 VAE reference the new roughness MAEs were 0.004727, 0.014192 and 0.001185.

#### Height intermediates

On 2026-12-25 a separate trace of the height adapter reproduced the prior native PNGs byte for byte and the reference height samples exactly. Compare the encoder output and denoised latent in the same 16-channel space. Apply [Wan21.process_in](https://github.com/Comfy-Org/ComfyUI/blob/f9d2c1082613bce3cbf0c41a8285bc6a91a9f9a6/comfy/latent_formats.py#L803-L851) to each ComfyUI latent in float32. Infer the reference velocity by subtracting the denoised result from the encoded input for this single noise-free step. Compare with the unpacked native transformer prediction. For depth, average the clamped RGB channels after decoding, before range normalization.

| Input | Encoded MAE | Velocity MAE | Denoised MAE | Depth MAE | Depth range width, native / reference |
|---|---:|---:|---:|---:|---:|
| Diagnostic | 0.004046 | 0.080899 | 0.081309 | 0.026180 | 0.283849 / 0.213949 |
| Brick | 0.002099 | 0.040248 | 0.040644 | 0.005244 | 0.910517 / 0.908854 |
| Grass | 0.001883 | 0.081396 | 0.081108 | 0.007851 | 0.612455 / 0.642415 |

Differences already exist before normalization. The latent and pixel columns use different units. These measurements do not isolate the contribution of transformer math from differences in its inputs or precision. A controlled follow-up would use the same encoded values for both predictions.

## Asset pins

Expected SHA-256 values follow the [Hugging Face LFS inventory](https://huggingface.co/api/models/Comfy-Org/Comfy-Tatami/revision/d80a590524a01086eb7b2dd6af3bdcbc0a3dd085?blobs=true). Total size is 29,786,859,674 bytes.

| Path | Bytes | SHA-256 |
|---|---:|---|
| `diffusion_models/qwen_image_edit_2509_int8_convrot.safetensors` | 20499083752 | `638402843782296122f42f2ff557a63a9535c4fbc3f6978308042c8d0f4012b4` |
| `embeddings/marigold_v2_albedo_conditioning.safetensors` | 2573432 | `f3d70cc7d4d37743e3f4da197b97a2d2847a8a172a50f86112642ecfa99834fd` |
| `embeddings/marigold_v2_depth_conditioning.safetensors` | 2422904 | `9f5c00a2df993136c541cdbc37bcfb81ab1ba81adaec25bfb9cbfff81edd7c9c` |
| `embeddings/marigold_v2_normals_conditioning.safetensors` | 2537592 | `a0f82526b471482dfb2c2403aa63582f7732241d706f1f5b0daeda88762eeb5f` |
| `loras/comfy_tatami_ao.safetensors` | 1703764632 | `42da1fdc5b1a8532a60c9558a0e2276f78362e2576257588ea64e30f27b98b5c` |
| `loras/comfy_tatami_basecolor.safetensors` | 1703764632 | `fb97e312b490a2e073da00caaa06e5d188870d07ca9525c8b793ffd75b84696b` |
| `loras/comfy_tatami_height.safetensors` | 1703764632 | `f609663cd0172cd1a3afdaa8298edde8880d8eaad81603a9cf468bc917a3005d` |
| `loras/comfy_tatami_normal.safetensors` | 1703764632 | `abf70eb210157341aa0fb68da64f84e589fa51c8a7b2e23bab519998f5e60a67` |
| `loras/comfy_tatami_roughness.safetensors` | 1703764632 | `f77284ce4e47e8c75f8514667d76ff1974cde3435673188e3930834587c0beaa` |
| `vae/marigold_v2_albedo_vae.safetensors` | 253806278 | `91524d3ecafcbb25ceea3d7a76b09581eb27664fb1ba09996db3da2b1f91563f` |
| `vae/marigold_v2_depth_log_stage2_vae.safetensors` | 253806278 | `0c1a95f7410678a93b59ba42b3a069f50b54ff9f6e35525699eb8fcd63ce332c` |
| `vae/marigold_v2_normals_vae.safetensors` | 253806278 | `66db6213a47b53e8835df48c9977f06cd74c9a973c6f0ac4d65a725de03add71` |
