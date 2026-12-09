# Ovis-Image on the 4090: full-size run (GPU box job), written 2026-12-09

Read with `git fetch origin manager/gpu-box-jobs && git show origin/manager/gpu-box-jobs:jobs/ovis-image-gpu-jobs.md`.

Nothing here has run on the box. Approved by the manager session "Impliment New Models". It queues **after the Duo G4 jobs**. **RTX 4090 only.**
For the GPU Agent session only; the user types any further approval in that session's own chat. Run the steps as written. Where a step says
**the box fills in**, take the value from the place it names and report it; do not guess.

**What it answers.** Ovis-Image (AIDC-AI 7B text-to-image, Apache-2.0) has produced one real image so far: 512x512, 4 steps, on the 3060 PC (a coherent
red neon sign, letters reading roughly "OPEN"). That is too few steps to judge quality. This job runs the model's real setting (1024x1024, 50 steps,
CFG 5) on two prompts, one with text to render, plus the same 512x512 4-step run for comparison with the 3060 image.

## Code: the pin

Run the **PR head `2d95d7b0d88dd0b500f074fbbe971053a22a112e`** (branch `hartsy/ovis-image-pipeline`, PR #1687, draft; it contains `origin/main` as of
its merge and the merged #1675 and #1678). If #1687 has merged, use `origin/main` at or after its merge commit instead. Record `git rev-parse HEAD`
in the report. Build in a new worktree under the repo (no installs, nothing on the root disk outside the repo or the worktree):

```
git fetch origin hartsy/ovis-image-pipeline
git worktree add <repo>/.claude/worktrees/ovis-image-run 2d95d7b0d88dd0b500f074fbbe971053a22a112e
cd <repo>/.claude/worktrees/ovis-image-run && dotnet build src/HartsyInference.Cli/HartsyInference.Cli.csproj -f net10.0 -c Release
```

## Weights: the download list

All under the models root `/mnt/model-storage/Models` (the box's rule: nothing on the root disk). Check what is already there first (the Flux VAE usually is).
Download with `curl -L -C -`, then verify sha256 and size; if a hash differs, stop and report.

| File (target under `/mnt/model-storage/Models`) | Source | Size (bytes) | sha256 |
|---|---|---|---|
| `diffusion_models/ovis_image_bf16.safetensors` | `https://huggingface.co/Comfy-Org/Ovis-Image/resolve/main/split_files/diffusion_models/ovis_image_bf16.safetensors` | 14,740,943,536 | `eb3d9e1b201412b3b527472cf82a2c5add6b5a40a37e94d99f11c381f18a9e2b` |
| `text_encoders/ovis_2.5.safetensors` | `https://huggingface.co/Comfy-Org/Ovis-Image/resolve/main/split_files/text_encoders/ovis_2.5.safetensors` | 5,140,950,080 | `f453ee5e7a25cb23cf2adf7aae3e5b405f22097cb67f2cfcca029688cb3f740d` |
| `VAE/Flux/ae.safetensors` | `https://huggingface.co/mcmonkey/swarm-vaes/resolve/main/flux_ae.safetensors` (the Flux.1 AE; the box may hold it already) | 335,304,388 | `afc8e28272cd15db3919bacdb6918ce9c1ed22e96cb12c4d5ed0fba823529e38` |

About 20.2 GB in total (Comfy-Org repack of AIDC-AI/Ovis-Image-7B, Apache-2.0, ungated; the text-encoder file also carries an unused vision tower). The hashes
were verified on the 3060 PC from the downloaded files and equal the repo's LFS object ids. Run the CLI with `--set paths.allowDownloads=false` so
nothing is fetched unasked.

## Gate and budget

- Card: the 4090 is idle: under 3.5 GB used, util under 15%, no `HartsyInference.Cli` or other heavy GPU process. Put the `nvidia-smi` check in the same command as the launch.
- Lock: take `mkdir <repo>/.claude/gpu-lock.d` (atomic) and write a marker file with your session name inside it (`echo "GPU Agent ovis-image $(date)" > <repo>/.claude/gpu-lock.d/gpu-agent`); `rmdir` it when the job ends or dies. Do not clear a lock you did not create.
- Budget: R1 10 min, R2 40 min, R3 40 min, hard `timeout` on each. Log progress to a file. If a run stops making progress, kill it and report. Total about 2 h.
- Outputs under `/mnt/model-storage/outputs/ovis-image/` (not the root disk).

## The runs

Common arguments (R = the models root):

```
dotnet <worktree>/src/HartsyInference.Cli/bin/Release/net10.0/HartsyInference.Cli.dll image "<PROMPT>" -m ovis-image \
  --model-path /mnt/model-storage/Models/diffusion_models/ovis_image_bf16.safetensors -b cuda --cfg 5 --seed 1 \
  -o /mnt/model-storage/outputs/ovis-image/<run> --set paths.modelsRoot=/mnt/model-storage/Models --set paths.allowDownloads=false
```

| Run | Size, steps | Prompt |
|---|---|---|
| R1 | `--width 512 --height 512 --steps 4` | B |
| R2 | `--width 1024 --height 1024 --steps 50` | A (text to render) |
| R3 | `--width 1024 --height 1024 --steps 50` | B |

- Prompt A (the model card's): `A creative 3D artistic render where the text "OVIS-IMAGE" is written in a bold, expressive handwritten brush style using thick, wet oil paint. The paint is a mix of vibrant rainbow colors (red, blue, yellow) swirling together like toothpaste or impasto art. You can see the ridges of the brush bristles and the glossy, wet texture of the paint. The background is a clean artist's canvas. Dynamic lighting creates soft shadows behind the floating paint strokes. Colorful, expressive, tactile texture, 4k detail.`
- Prompt B: `A neon sign that reads "OPEN 24 HOURS" above a rainy city street at night, photorealistic, 4k detail.`
- R1 is the same run as the 3060 PC's (RTX 3060 result: 512x512, 4 steps, cfg 5, seed 1, prompt B; a coherent red neon sign, letters reading roughly "OPEN"; 141 to 154 s per step there, paging-bound).

## What to record and send

For every run: the log with per-stage timings (text encoding, each denoise step, VAE decode, total wall), peak VRAM from `nvidia-smi` sampling every 5 s, whether the DiT ran
resident or streamed (the `Ovis-Image streaming:` log line appears only when it streams; the 4090's 24 GB should hold the 14.7 GB DiT beside the activations, so say which it did), the
PNG's sha256, and `git rev-parse HEAD`.

**Show every PNG to the user** (SendUserFile, one-line caption: model, size, steps, backend, wall time), then **send the numbers and the PNG paths to the session that messaged you this job** (the Ovis-Image session; reply to that message). If you cannot reach it, message the manager session "Impliment New Models" (id `local_6353515f-62b1-4741-90dc-94deb90bfd2e`). Results go to the branch `box/ovis-image-results` as one commit (the
logs, the PNG hashes, the report), no force.

Say plainly what each image shows (does the text read "OVIS-IMAGE" / "OPEN 24 HOURS", are the strokes and sign coherent) and what you did not check; no parity claim comes from a good-looking image.
