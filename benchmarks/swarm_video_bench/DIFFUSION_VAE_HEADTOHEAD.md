# LTX-2.5 diffusion decoder comparison

Measure both backends with `ltx-2.5-video-vae-bf16.safetensors`. The historical 47.40 s Hartsy and 42.48 s
ComfyUI runs used the convolutional decoder. Keep these comparisons separate on the [video scoreboard](../scoreboards/VIDEO.md).

## Preflight

- Use a quiet GPU and a controlled Swarm deployment. Get approval before changing shared backends or restarting services.
  Record build and asset hashes, available disk, GPU UUID and original settings. Check free VRAM before each run.
- Review [headtohead_matrix.py](headtohead_matrix.py) first. Its server address, August 2026 log folder, output root,
  model names and `nvidia-smi` index are machine-specific constants. Set them for the test host in a local copy.
  The script's `--backend` **labels** the results. It never selects a backend. Route one arm at a time and verify the
  actual backend and GPU from logs. CPU and GPU ordinals across tools are unreliable identifiers.
- Hartsy. Use the bundle containing the diffusion VAE. Set `numerics.ltx2DiffusionVae=true` through
  [settings](../../docs/SETTINGS.md) **before loading**. Confirm the [recipe](../../src/HartsyInference.Engine/Recipes/Video/LtxVideo2Recipe.cs)
  logs the selected diffusion decoder and tensor count. The harness still searches for an obsolete environment-variable
  log message. Inspect the actual log when `diffusion_confirmed` is false. Record the effective temporal chunk plan and
  `vram.ltx25VaeChunkMb` (zero derives the budget from free VRAM).
- ComfyUI. Pass the diffusion VAE explicitly and verify `vae_name` in the saved workflow. Record effective spatial and
  temporal tiling. A filename ending in `-conv-bf16.safetensors` invalidates the comparison.

## Run

From the configured script directory, run each command in its own backend session.
The control prompt uses 768×512, 97 frames, 30 steps, CFG 3 and 24 fps. Warm up before five timed repetitions.

```bash
python headtohead_matrix.py --backend hartsy --lengths 97 --prompts control --reps 5 --out hartsy.json
python headtohead_matrix.py --backend comfy --lengths 97 --prompts control --reps 5 --out comfy.json \
  --vae LTX-2/ltx-2.5-video-vae-bf16.safetensors
```

For a broader comparison omit `--lengths` and `--prompts` on both sides. Match seeds, schedules and geometry.
If memory forces 512×320, rerun both arms and label that row separately. Do not pool streamed and resident runs.
A 2026-08-14 example took 68.8 s to decode with 30 streamed blocks versus 12.9 s resident.

Retain JSON, logs, peak VRAM, output paths and failures. Check decoder selection, chunk size, frame count, duration,
audio and visible quality before comparing warm wall times. Restore any temporary session settings.
