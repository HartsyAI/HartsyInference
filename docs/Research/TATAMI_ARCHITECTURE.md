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

All twelve local files matched the hashes below. The base contains 3,613 entries including quantization metadata. Every adapter contains 723 rank-128 A/B pairs. Each pair's dimensions match the targeted base tensor after removing the `diffusion_model.` prefix. Each VAE contains 194 tensors. Stored albedo, depth and normals conditionings have 359, 338 and 354 tokens respectively, each of width 3,584.

### Reference comparison

The measurements in this section and the larger comparisons below record the original convolution-only wrapping. See [the updated results](#whole-image-wrapping) for alpha.508.

On 2026-12-24 an RTX 3060 12 GB ran all five adapters in the order below. Each pass matched 723 of 723 weights. The native run took 29 m 52 s with streamed weights. The highest of 835 device-wide memory samples was 3,458 MiB. Sampling can miss brief peaks and includes other GPU users. The pinned ComfyUI workflow took 22 m 17 s using PyTorch 2.6.0+cu124, with VRAM offload, asynchronous offload disabled and 4 GB reserved. Both used the same 256×256 input.

Values are decoded PNG samples divided by their integer maximum. The edge statistic averages the mean absolute differences between the two opposing rows and the two opposing columns. The test pattern itself has discontinuous edges.

| Map | Depth | Mean absolute error | Maximum error | Pearson r | Edge difference, native / reference |
|---|---:|---:|---:|---:|---:|
| Base color | 8 | 0.007062 | 0.37255 | 0.99850 | 0.1355 / 0.1352 |
| Roughness | 8 | 0.039627 | 0.07843 | 0.97541 | 0.0073 / 0.0052 |
| Height | 16 | 0.033483 | 0.31057 | 0.98677 | 0.0600 / 0.0807 |
| Ambient occlusion | 8 | 0.010155 | 0.21569 | 0.97246 | 0.0102 / 0.0123 |
| Normal | 8 | 0.001535 | 0.02353 | 0.99994 | 0.0009 / 0.0013 |

Mean angular error was 0.435° with positive Y correlation (0.9621). Height spanned the full 16-bit range. Native roughness averaged 0.3145 versus 0.2749 upstream. The whole-image comparison below isolates the effect of the VAE boundary treatment.

### Larger material comparisons

On 2026-12-24 the same RTX 3060 ran the five-map sequence on the 512×512 grayscale [brick](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.brick) and [grass](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.grass) PNGs from scikit-image 0.25.2. Input SHA-256 values are `7966caf324f6ba843118d98f7a07746d22f6a343430add0233eca5f6eaaa8fcf` and `b6b6022426b38936c43a4ac09635cd78af074e90f42ffa8227ac8b7452d39f89`, respectively. The native alpha.505 build at `f3b3d5756` took 11 m 57 s and 7 m 35 s. The same pinned ComfyUI workflow reported 455.11 s and 542.40 s with `--novram --disable-pinned-memory --disable-dynamic-vram --disable-async-offload`. Disk cache and offloading affect these timings.

| Input | Map | Mean absolute error | Maximum error | Pearson r | Edge difference, native / reference |
|---|---|---:|---:|---:|---:|
| Brick | Base color | 0.006771 | 0.20784 | 0.99761 | 0.0319 / 0.0719 |
| Brick | Roughness | 0.033222 | 0.15294 | 0.99593 | 0.0219 / 0.0315 |
| Brick | Height | 0.056733 | 0.58412 | 0.97804 | 0.1294 / 0.3719 |
| Brick | Ambient occlusion | 0.001655 | 0.04314 | 0.96654 | 0.0052 / 0.0095 |
| Brick | Normal | 0.003302 | 0.08628 | 0.99969 | 0.0060 / 0.0077 |
| Grass | Base color | 0.003304 | 0.13725 | 0.99528 | 0.0195 / 0.0386 |
| Grass | Roughness | 0.001920 | 0.03137 | 0.98697 | 0.0053 / 0.0070 |
| Grass | Height | 0.019169 | 0.22840 | 0.98219 | 0.0207 / 0.0293 |
| Grass | Ambient occlusion | 0.019891 | 0.38431 | 0.99051 | 0.0241 / 0.0404 |
| Grass | Normal | 0.007818 | 0.39216 | 0.99843 | 0.0239 / 0.0306 |

Mean normal errors were 0.958° and 1.942°. Both height outputs preserved 16 bits. A repeat of the 256² diagnostic after these tests reproduced all five original native PNGs byte for byte. For each input, the native roughness-only run matched the roughness PNG in its five-map run. The signed mean difference (native minus upstream) was +0.03963 on the diagnostic, +0.03317 on brick and −0.00133 on grass. Switching the upstream VAE to FP32 gave roughness mean absolute errors of 0.041479, 0.030338 and 0.001626 respectively.

Neither the isolated adapter run nor the FP32 VAE reference eliminated the roughness discrepancy on brick. The signed differences rule out a uniform correction. These measurements describe agreement with ComfyUI. They do not establish physical material accuracy.

The isolated ThreeD consumer imported all five upstream maps. The saved files matched SHA-256, including the 16-bit height PNG. A browser check assigned them to a UV-mapped GLB, reloaded the project and restored its original material.

### Whole-image wrapping

On 2026-12-24 and 25 the RTX 3060 ran the same inputs with whole-image VAE wrapping at `8601e9002`. The reference PNGs and original native outputs above were unchanged. Each five-map run reproduced the new height and roughness pixels from the corresponding two-map run. Every map loaded 723 of 723 adapter tensors. All three height maps retained 16 bits.

MAE is the mean absolute error against the upstream PNG, including every channel. Rim MAE uses only the outermost rows and columns, counting corners once. This differs from the opposing-edge statistic above. Maximum error and Pearson r describe the new output.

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

Two alternating height-only comparisons on brick against `63a72f778` gave identical decoded samples within each build. The highest device-wide readings at 250 ms intervals rose from 2,572 to 2,710 MiB. The extra VAE context increases intermediate sizes. Caching and streaming make elapsed times variable. See [the run table](https://github.com/HartsyAI/HartsyInference/pull/2006) for the timings and digests.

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
