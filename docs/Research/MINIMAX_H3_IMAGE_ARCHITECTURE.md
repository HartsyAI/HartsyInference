# MiniMax-H3-Image

ComfyUI reference and checkpoint headers. See [image status](../Checklists/MODEL_STATUS_IMAGE.md) for release support and runs.
The 4B `p-h3-image` connector is a separate model. Use the 32B encoder here.

## Sources and pinned commits

| Source | Revision read |
|---|---|
| HartsyInference | `1b98110f53dd4d4d3962d93c6dfbe48e5be58400` (branch `ccr-e3e9c4fe-urvb3j`) |
| SwarmUI-HartsyInference-Backend | `41745a99fc50c6dc159ed22de5978d6910cfbecd` |
| SwarmUI core | pinned `70b9a9c` is **not reachable** from the public `Stability-AI/StableSwarmUI` repo. Head read: `6071f8f685dfdde8a8cab1ae5feb06e5865d70fc`. The extension references `CompatMiniMaxH3`. Verify the target core's class list before registering it. |
| ComfyUI | `989d93d` (v0.45.0), files fetched raw from `Comfy-Org/ComfyUI` |
| Checkpoints | `Comfy-Org/MiniMax-H3-Image` at `main` (headers and LFS oids) |
| Original model | `MiniMaxAI/MiniMax-H3-Image`: `vae/config.json`, `transformer/config.json`, `pdd_config.json` |
| Video reference | `Comfy-Org/MiniMax-H3`, `diffusion_models/minimax_h3_fl2va_pruned_bf16.safetensors` (header only) |

## Files

Full sha256 values are the LFS oids from `https://huggingface.co/api/models/Comfy-Org/MiniMax-H3-Image/tree/main?recursive=1`.
Sizes are the byte sizes from the same listing.

| File | Bytes | sha256 |
|---|---|---|
| `diffusion_models/minimax_h3_image_pruned_bf16.safetensors` | 40234657162 | `a767f5325db019588b3491a93d80288d336c826a7aeb87bec67675e554367222` |
| `diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors` | 20979314802 | `83eb140f1ff95c068f8a6886e6d3f3d0d4ab2e07bb2fe6d2ef992a51146ee622` |
| `diffusion_models/minimax_h3_image_pruned_w4a8.safetensors` | 12549794530 | `517cc19b85348386f4df7c806dce80d839d0899e7cdaa3e1dbb09de964381dbb` |
| `vae/minimax_h3_image_vae_fp16.safetensors` | 1168505312 | `d80e9c2e5cfc9844869961ff5a58c9a9e52182df6bfb30b26018dd7f348721af` |
| `text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` | 15687142551 | `35a88d51044231fe332301d7a62aa81e3f2cba62febeb446e2c1e3e0ef76f2c6` |
| `text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors` | 27141342152 | `bc2ced0fbea64757fa9acddccfc0b3f4819d1dcf1da6c124d690d368be283923` |
| `text_encoders/qwen3.5_9b_w4a8_gptq.safetensors` | 7343591088 | `4cc6a1543ad2061806da46f35f90cadb4801dcba246c44782cf42ec0feb6407c` |

## Header facts (read from the files)

The header was fetched by range request (8-byte length, then the JSON). No weight bytes were downloaded.

| Build | Tensors | Dtypes | Notes |
|---|---|---|---|
| bf16 transformer | 578 | F32 6, BF16 471, F16 51, U8 50 | 50 `comfy_attention.config` U8 blobs |
| int8 ConvRot transformer | 978 | F32 206, BF16 271, F16 51, U8 250, I8 200 | 200 `*.comfy_quant` companions |
| w4a8 transformer | 1378 | F32 406, BF16 271, F16 51, U8 250, I8 200, F8_E4M3 200 | 200 `*.comfy_quant` companions |
| VAE fp16 | 416 | F16 416 | no `latents_mean`/`latents_std`, no metadata |

Confirmed shapes, all three transformer builds unless noted:

- 50 blocks (`blocks.0` to `blocks.49`), 2 token-refiner blocks, `hidden 5376`, `condition_proj.weight [5376, 5120]` (BF16).
- `video_patch_proj.weight [5376, 96]` (F32).
- `adaln_t_table [1025, 8]` (F32).
- `final_layer.video_out.weight [576, 5376]` and `bias [576]` (F32). 576 = 6 heads x 96 rows.
- `blocks.N.adaln_proj.linear.weight [96768, 8]` (F16) and `bias [96768]` (BF16). The row count matches video.
- `final_layer.adaln_proj.linear.weight [10752, 8]` (F16) and `bias [10752]` (BF16).
- `rope.inv_freq [16]` (F32). It matches `rope_inv_freq_len: 16` in `transformer/config.json`.
- `blocks.N.attn.comfy_attention.config` is U8 `[37]` on every block of every build.
- No `audio_patch_proj.*` and no `final_layer.audio_out.*` keys.
- Metadata key `config` = `{"transformer": {"pdd_steps": 6, "pdd_sigmas": [1.0, 0.9675236940383911, 0.8875485062599182, 0.75, 0.5327739119529724, 0.23200887441635132, 0.0]}}`, identical in all three builds.

VAE (fp16, one file):

- `post_quant_conv.weight [24, 24, 1, 1]` (F16, rank 4) and `bias [24]`.
- `decoder.proj_out.weight [768, 1024]`, `bias [768]`. 768 = 3 x 16 x 16.
- `decoder.transformer_blocks.*`: 24 blocks. `decoder.transformer_blocks.0.scale1 [1024]`.
- `decoder.register_tokens`, `decoder.mask_token`.
- `encoder.conv_in.weight [128, 3, 3, 3, 3]`.
- `quant_conv.weight [48, 48, 1, 1, 1]` (rank 5).

### Image build compared with the H3 video build

Video reference: `minimax_h3_fl2va_pruned_bf16.safetensors`, 532 tensors. Image bf16: 578 tensors.

- Removed for image: `audio_patch_proj.weight`, `audio_patch_proj.bias`, `final_layer.audio_out.weight`, `final_layer.audio_out.bias` (4 tensors).
- Added for image: 50 `blocks.N.attn.comfy_attention.config` blobs.
- 532 - 4 + 50 = 578, which accounts for every tensor.
- Shape or dtype differs: `final_layer.video_out.weight` `[576, 5376]` vs `[96, 5376]`; `final_layer.video_out.bias` `[576]` vs `[96]`.
- Dtype only: `blocks.N.adaln_proj.linear.bias` BF16 (image) vs F16 (video) for all 50 blocks; `final_layer.adaln_proj.linear.bias` BF16 (image) vs F16 (video).
- Everything else compares equal in name, shape and dtype.

Counts depend on the grouping rule. Compare individual tensors.

## Latent statistics

The original `vae/config.json` has `latents_mean` and `latents_std`, 24 values each. Comparison:

- Original config mean vs engine `DefaultLatentsMean` (`MiniMaxH3VideoVaeConfig.cs:378`): **exactly equal**.
- Original config std vs engine `DefaultLatentsStd`: equal within float32 rounding (max difference 5.6e-17, from the
  float32 literal in the C# source).
- Original config vs ComfyUI `LATENTS_MEAN` and `LATENTS_STD` (`comfy/ldm/minimax/vae.py`): **exactly equal**.

**Answer: the image VAE uses the video defaults.** The engine's default fallback is correct for this checkpoint. ComfyUI
applies the constants only when the file lacks the tensors (`comfy/sd.py:1072-1073`, `setdefault`).

## Output heads

Source: `comfy/ldm/minimax/model.py`, `FinalLayer.forward` and `_pdd_head`. The image model calls `FinalLayer` with
`grids = (pdd_sigmas,)` and `sample_sigmas` from the sampler's transformer options.

Step selection, for a sampler step with `sigma` and the sampler's next sigma `sigma_next`:

```
i        = argmin_j |sample_sigmas[j] - sigma|
sigma_nx = sample_sigmas[min(i + 1, len - 1)]
start    = argmin_k |grid[k] - sigma|           (first minimum, k in 0..N)
stop     = argmin_k |grid[k] - sigma_nx|        (first minimum)
start    = min(start, N - 1)
stop     = max(stop, start + 1)
```

Here `N = pdd_steps = 6` and `grid` is `pdd_sigmas`, descending from 1.0 to 0.0.

Head arithmetic, for rows reshaped to `[N, out, hidden]` and bias to `[N, out]`:

```
dt[k]   = grid[k] - grid[k + 1]          for k in start .. stop - 1
w[k]    = dt[k] / sum(dt)                 (the sum includes dt[start] even when start == 0)
first   = max(start, 1)
W_eff   = rows[0] + sum over n in first .. stop - 1 of w[n] * rows[n]
b_eff   = bias[0] + sum over n in first .. stop - 1 of w[n] * bias[n]
out     = h @ W_eff^T + b_eff
```

Consequences:

- Block 0 is always included once with weight 1. Blocks 1 to 5 are offsets.
- When `start == 0`, the offset weights are `dt[1..]/S` where `S` includes `dt[0]`. They do not sum to 1. The reference does this, so do we.
- The official schedule lands on grid points, so each step normally spans one interval. For `start = n >= 1`, `stop = n + 1`: `W_eff = rows[0] + rows[n]`, since the single weight is 1.
- The first step, `start = 0`, `stop = 1`, has an empty offset range, so `W_eff = rows[0]` (block 0 only).
- The spanning logic must still match the reference exactly, because multi-interval steps can occur with other step counts.

## Timestep, reference pinning and sign

From `MiniMaxH3ImageModel._forward`:

- `sigma = timestep / 1000` (model_base passes sigma x 1000).
- `t = 1 - sigma`. Text and target segments use `t`.
- Reference-image segments use `max(t, VISUAL_COND_TIMESTEP)` with `VISUAL_COND_TIMESTEP = 0.999`.
- Only one modality tag is used for the image model. The adaLN projection still has rows for three modalities; the image
  model never selects the audio row.
- The output is `-out[..., :orig_h, :orig_w]`, unpatchified from one frame with `patch_size (1, 2, 2)` and 24 channels.
- Batch size must be 1. ComfyUI raises otherwise.

## Sampling

`comfy/ldm/minimax/sampling.py` (`MiniMaxH3ImageModelSampling`): the sigma is piecewise linear in the grid index, the flow
shift is unused (`sampling_settings = {}` for `MiniMaxH3Image`). The grid is stored ascending and interpolated. The
official server accepts exactly 6 steps and guidance 1 (per the model card). ComfyUI does not establish those defaults.

## Packed layout and RoPE positions

Source: `PackedLayout` in `comfy/ldm/minimax/model.py`.

- Spatial frame grid, `_frame_grid(h, w)`: one token per 2 x 2 latent patch. Coordinates are
  `(arange(dim // 2) * (ratio / n) + (1 - ratio) / 2) * 32` with `ratio = dim / sqrt(h * w)` and `n = dim // 2`, computed per
  axis for that frame's own latent size.
- Text: time `t = 0 .. text_len - 1`, spatial `(0, 0)`.
- Reference image `i` (0-based): time `text_len + i`, spatial from its own latent grid. Each reference advances the
  cursor by exactly 1.0.
- Target image: time `text_len + n_refs`, spatial from the target latent grid. The target is always the last segment.
- Sequence order: `[text | reference 1 | ... | reference n | target]`.

Latent dims are rounded up to even before layout (`extra_conds` uses `(dim + 1) // 2 * 2`). With pixel sides multiples of
32, the latent sides are multiples of 2, so this does not change any valid size.

Token count: one token covers 32 x 32 pixels. A 2048 x 2048 target is 64 x 64 = 4096 tokens. A 4096 x 4096 target is 16384.

## Image VAE

Source: `comfy/ldm/minimax/vae.py` (`H3ImageVAE`, `MiniMaxH3ImageVAE`), selection in `comfy/sd.py` around lines 1060-1080.

- Selection: `decoder.proj_out.weight` with 768 rows selects a single-frame image decoder. `decoder.x_embedder.weight`
  with 1024 columns selects `MiniMaxH3ImageVAE`. The p-h3-image VAE has 2048 (32 heads) and is not this one.
- Encoder: the video encoder (`encoder.conv_in [128, 3, 3, 3, 3]`), `still_frame=0`.
- Decoder: `ViT3DDecoder(patch_size=16, patch_size_t=1, num_layers=24, heads=16, dim_head=64, rope_dim_ratio=0.5,
  rope_dims=2, rope_theta=100)`, 4 register tokens, `post_quant_conv = Conv2d(24, 24, 1)`.
- Decode accepts only one latent frame. Latents are de-normalized with the statistics, then decoded. Pixel
  normalization uses ImageNet mean and std, folded into `proj_out` as in video.
- Tiles: 256 pixels, overlap 64 minimum, as in video.

### Still-image encode

`H3ImageVAE.encode`:

```
moments = _adaptive_encode(normalize_pixels(x))   # x: [B, 3, 1, H, W]
mean, logvar = moments.chunk(2, dim=1)
noise  = torch.randn(mean.shape, generator=torch.Generator().manual_seed(42))
latents = mean + exp(0.5 * clamp(logvar, -30, 20)) * noise
latents = (latents - latents_mean) / latents_std
```

A still uses one frame and a fixed-seed posterior sample. Feed saved reference noise for parity.
The same seed can produce different normal samples across generators.

## Text encoder and tokens

Source: `comfy/text_encoders/minimax.py`.

- Raw token ids, no chat template, no special tokens.
- Image tokens: `VISION_START` (151652), vision block, `VISION_END` (151653).
- ComfyUI image node sequence: for each reference, `"Picture N: "` text, then the vision block; then the prompt text.
- The prompt text is passed through unchanged. The user writes `<Picture 1>` inside the prompt itself.
- `MiniMaxH3Tokenizer` raises `ValueError` if a text segment does not fit in one token batch. Any cap is therefore an
  upstream tokenizer setting. The 4096 figure is not confirmed.

## Model and VAE detection

- ComfyUI `comfy/model_detection.py:401-445`: an H3 checkpoint is recognized by `video_patch_proj.weight` and
  `condition_proj.weight`. It is an image build when `audio_patch_proj.weight` is absent.
- `latents_dim = video_out.rows // (4 * pdd_steps)`. For 576 rows and 6 steps this is 24. Without dividing by the head
  count it would be 144.
- The `transformer` dict from metadata is merged into the DiT config (`model_detection.py:434`). That merge is how
  `pdd_steps` and `pdd_sigmas` reach the model. Note that the whole dict is merged, not just the two keys.

Engine, for comparison: `ModelArchitectureDetector.cs:21-24` requires `audio_patch_proj.` for the H3 rule, so the image
build matches nothing. `InferenceEngine.cs:735` maps `MiniMaxH3` to `minimax-h3` only.

## LoRA

Source: `comfy/lora.py`, `model_key_map` branch for `comfy.model_base.MiniMaxH3`. The image model is a subclass, so the
same branch applies.

- Keys: `diffusion_model.<name>.weight` maps to `<name>`. The key map is the same for video and image.
- PDD rule: when `pdd_steps > 1`, a single-head LoRA on `final_layer.video_out.weight` (or `audio_out`) patches
  rows `0 .. out` (head 0 only), the base of every interval head. A LoRA that stacks heads is the video-side feature the
  plan says to refuse.

## Comparison traps

Use BF16 storage for the 50 block and final-layer AdaLN biases. The video checkpoint has
different dtypes and angle-bracket picture labels. Inject posterior samples or identical
noise when comparing reference edits. Validate generated pixels separately by build.
