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

## Engine integration and outstanding checks

| Path | Reuse | Remaining work |
|---|---|---|
| Qwen backbone | Swarm's `qwen-image-edit-plus` class, `QwenImageVariants`, `QwenImageRecipe`, `QuantizedWeightPolicy`, `QwenImageTransformer` | Verify checkpoint header, patch layout and timestep against [Comfy's transformer](https://github.com/Comfy-Org/ComfyUI/blob/f9d2c1082613bce3cbf0c41a8285bc6a91a9f9a6/comfy/ldm/qwen_image/model.py). Generic Qwen editing uses a different conditioning path. |
| Conditioning and loading | `CheckpointSource`, `RecipeLoraMerge`, `QwenImagePipeline` and its seamless scope | Compare saved embeddings, VAE statistics and encoded latents. Keep the base immutable, isolate adapter caches and cancel between passes. |
| Outputs | `TatamiMap`, `Srgb`, `PngEncoder`, `MeshMaterial` | Add the engine material service and ThreeD library. Keep original files including displacement. Pack roughness into glTF green on export. |

Only the asset mapping and float-to-PNG conversion have synthetic coverage. No checkpoint headers, official inference, diffusers baseline or real Swarm generation have been verified. Before enabling this feature, compare all five passes on identical textures, alternating two inputs to detect stale adapters. Record peak memory, edge seams, normal Y direction, single-step residuals, float output ranges and 16-bit height fidelity. Confirm a project round-trip preserves all original files.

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
