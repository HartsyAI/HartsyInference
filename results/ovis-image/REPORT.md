# Ovis-Image GPU runs (PR #1687)

- Code: PR #1687 head `2d95d7b0d88dd0b500f074fbbe971053a22a112e` (draft), CLI built in worktree `ovis-image-run`.
- Card: RTX 4090 alone (`CUDA_VISIBLE_DEVICES=1`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`). GPU gate passed before launch.
- Weights: `diffusion_models/ovis_image_bf16.safetensors` (14,740,943,536 B, sha256 eb3d9e1b...), `text_encoders/ovis_2.5.safetensors` (5,140,950,080 B, sha256 f453ee5e...), `VAE/Flux/ae.safetensors` (already present, sha256 afc8e282...). Downloads verified against size and sha256 by `dl.sh`.
- Run flags: `--model-path ... -b cuda --cfg 5 --seed 1 --set paths.allowDownloads=false`.

| Run | Size | Steps | Prompt | Exit | Wall | Per step | Residency | Peak VRAM |
|---|---|---|---|---|---|---|---|---|
| R1 | 512x512 | 4 | B "OPEN 24 HOURS" | 0 | 38.7 s | ~240 ms | resident (weights 13989 MB, activations 1256 MB) | 16047 MiB |
| R2 | 1024x1024 | 50 | A "OVIS-IMAGE" paint | 0 | 82.8 s | ~900 ms | resident (weights 13989 MB, activations 1814 MB) | 16881 MiB |
| R3 | 1024x1024 | 50 | B "OPEN 24 HOURS" | 0 | 82.4 s | ~900 ms | resident (weights 13989 MB, activations 1814 MB) | 16881 MiB |

## What the images show (checked by eye, not by parity)
- R1: blurry dark-red sign; "OPEN" is readable but smeared, "24 HOURS" does not come through. Weak at 4 steps.
- R2: "OVIS-IMAGE" reads correctly in red, yellow and blue impasto paint on white.
- R3: "OPEN 24 HOURS" reads correctly in pink neon on a rainy street at night.

## Not checked
- No parity against the RTX 3060 PC run and no upstream reference image.
- The 4090 log has no `Ovis-Image streaming` line, so the DiT stayed resident.

PNG stills are in `images/` (R1, R2, R3). Their sha256 is in `png-sha256.txt` and `images/SHA256SUMS`. Logs, GPU samples (5 s) and the run script are under `logs/`.
