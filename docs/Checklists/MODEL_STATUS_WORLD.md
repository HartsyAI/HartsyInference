# World models

[Legend](MODEL_STATUS.md) · [Catalog](../SUPPORTED_MODELS.md) · [Evidence](Parity/World.md)

`WorldService` loads Oasis, DIAMOND and the two SANA-WM variants. Matrix-Game 2/3 and
Hunyuan-GameCraft are structural. The planner refuses these sessions before queueing or loading weights.
For Cosmos-Predict1 see [video](MODEL_STATUS_VIDEO.md#cosmos-predict1-v2w).

### Oasis-500m

`hartsy world -m oasis` runs one action plan per rollout. CUDA/3060 matched the reference
ViT-VAE and DiT on the `camenduru/oasis-500m` mirror. The 2026-07-21 eight-frame walk kept
the scene stable, but the HUD streaked by frames 5–6 and the right edge went blank by frame 8.

### DIAMOND

`hartsy world -m diamond` runs one EDM sample per action. The CPU and CUDA denoiser and
three-step sampler matched isolated Breakout references (maxAbs 0 and 3e-8).
On a 64×64 mid-game seed, `right,right,left,left,left` gave paddle x centers
46.5 → 55.0 → 56.0 → 48.5 → 38.5 (2026-07-21). Reversing action slots made control worse.
Compare identical observations, actions and initial noise (`sigma_max·N(0,1)` assumed)
with upstream `play.py` to distinguish session lag from learned dynamics.

Both loaders need safetensors. Convert upstream PyTorch state dicts separately.
The historical CPU rollout failures are listed in [run constraints](PARITY_VERIFICATION.md#run-constraints).

### Matrix-Game 3.0

Skywork `base_model`, 2026-07-13, versus `WanModel`. Memory-mode F32 backbone correlation
1 through block 15 with later precision drift. ActionModule 0.99996, FOV memory ≈1 through
block 15, Plücker final velocity 0.99947. Remaining work includes interactive assembly
(DiT, Wan2.2 seed encode/decode, UMT5-XXL, ~27 GB), rollout and timing.

### Matrix-Game 2.0

Skywork BF16 backbone matches CUDA/3060 at 0.99999473 correlation. Still need ActionModule
comparison and assembly of the ~9 GB transformer, Wan2.1 VAE and OpenCLIP
xlm-roberta-ViT-H. Check key names against `ClipVisionEncoder(ViTH14)`.

### Hunyuan-GameCraft 1.0

`LoadFromPathBuildsVaeEncoder` gates the ~51 GB load. Synthetic converter tests cover key
mapping and missing files only. Add the VAE encoder projection reshape, verify real weights,
then test text conditioning, action parsing and streaming. Match action resolution at construction
(default 320×512) to generation.

### SANA-WM (stage 1)

`hartsy world -m sana-wm` runs 1+8n frames up to 161 at 704×1280 and 16 fps.
CLI comparisons against NVlabs/Sana `b3bad956` cover stage 1 only.
GPU test floors are 28 dB minimum PSNR and 0.94 minimum SSIM. Weights are non-commercial.
The LTX-2 VAE has its own community licence.

2026-11-09 checkpoint hashes: DiT `93a20c3fc184c44299234b0ed78b5895030533ff453fca2b66f9ed391e0ac258`, VAE `107cc359e3c4bce18c53d98686f4b3fe10c4207b6665d89b38b0741270514bfb`, Gemma-2-2B-it `bf06a1e6cfe1610beb98a2975e5602e7fc108d902b3ff9dd62282d749c7a2394`.

### SANA-WM streaming

`hartsy world -m sana-wm-streaming` uses 4 latent frames first, then 3 (24 output frames).
[Live controls](../Research/WORLD_LIVE_VIEWER.md) via `--view` ran on a 4090. Later chunks
took 1.75 s on a 4090 and 7.7 s on a 3060. The 73-frame comparisons cover stage 1.
Weights are non-commercial.

2026-11-10 checkpoints: `sana_dit/model.pt` `95f8dae5fad465a2917b77144f6cbf43a544683c113415b4579885a165a70c2f`, converted as upstream's loader reads it (take `generator`, strip `model.`, drop `pos_embed`: 871 BF16 tensors in the stage-1 layout, weights-only load because the pickle is untrusted), and the causal VAE `3694526c1da964fcf1ebccb70edb09895bf9e0a723b3ac48e0b5adf5bf97cc4a`.

`--refiner` is opt-in on streaming only. A tiny random CPU model matched upstream
`RefinerChunkRunner` within 3e-5 relative. No released-weight or GPU comparison is recorded.

## Remaining work

- Compare both SANA-WM paths on Windows after the input-upload fix. Only synthetic
  `SanaWmDenoiserUploadGpuTests` covered it after the 3060/610.88 failure on 2026-11-27.
- Verify the streaming refiner with BF16 Gemma-3-12B (24.4 GB) and the 19B transformer.
  A 24 GB GPU needs streaming. SwarmUI and HTTP integration remain open.
- Check Oasis rollout drift and DIAMOND action reversal against reference rollouts.
  Document reproducible conversion for the PyTorch weights.
- Evaluate rolling KV, light VAE decoding, AR token caching and VQ/MagViT tokenizers.
