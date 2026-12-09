# Qwen-Image-Layered on the 4090: real-quality runs (GPU box job), written 2026-12-09

Read with `git fetch origin manager/gpu-box-jobs && git show origin/manager/gpu-box-jobs:jobs/qwen-image-layered-gpu-jobs.md`.

Nothing here has run on the box. Approved by the manager session "Impliment New Models". It queues **after the Duo and Ovis-Image jobs**. **RTX 4090 only.**
For the GPU Agent session only; the user types any further approval in that session's own chat, and every download below needs the user's yes there. Run the steps as
written. Where a step says **the box fills in**, take the value from the place it names and report it; do not guess.

**What it answers.** Qwen-Image-Layered (Qwen, 20B MMDiT, Apache-2.0) splits one image into ordered RGBA layers. It has produced one real result so far: on the 3060 PC,
an 864x480 frame of a red ball on a table, 2 layers, **4 steps** (the model card uses 50), 23.8 min (about 330 s per step, block-streamed): layer 0 the background with the
ball gone, layer 1 the ball, both noisy. That is too few steps to judge quality. This job runs the model's real setting (50 steps, cfg 4, 4 layers, the 640 bucket) on a real photo with
clear foreground objects, then the 1024 bucket if memory allows, plus a short check of the native FP8 GEMM against the exact path.

## Code: the pin

Run the **PR head `58c4431a44126f88f00d1306f1cae279be4c66da`** (branch `hartsy/qwen-image-layered-pipeline`, PR #1681, draft; it contains `origin/main` as of alpha.466
and the merged #1677). If #1681 has merged, use `origin/main` at or after its merge commit instead. Record `git rev-parse HEAD` in the report. Build in a new worktree under the
repo (no installs, nothing on the root disk outside the repo or the worktree):

```
git fetch origin hartsy/qwen-image-layered-pipeline
git worktree add <repo>/.claude/worktrees/qwen-image-layered-run 58c4431a44126f88f00d1306f1cae279be4c66da
cd <repo>/.claude/worktrees/qwen-image-layered-run && dotnet build src/HartsyInference.Cli/HartsyInference.Cli.csproj -f net10.0 -c Release
```

## Weights and the input photo: the download list

All under the models root `/mnt/model-storage/Models` (the box's rule: nothing on the root disk). **Check what is already there first.** The Qwen2.5-VL fp8 text encoder is
likely on the box already (Qwen-Image uses it) under its Comfy name `text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors`; the engine looks for it as `text_encoders/qwen_2.5_vl_7b.safetensors`,
so if only the Comfy name exists, add a **hard link** (`ln`), not a copy. Download with `curl -L -C -`, then verify sha256 and size; if a hash differs, stop and report.

| File (target under `/mnt/model-storage/Models`) | Source | Size (bytes) | sha256 |
|---|---|---|---|
| `diffusion_models/qwen_image_layered_fp8mixed.safetensors` | `https://huggingface.co/Comfy-Org/Qwen-Image-Layered/resolve/main/split_files/diffusion_models/qwen_image_layered_fp8mixed.safetensors` | 20,533,591,821 | `e68c406b1bc08c97382a46dce6ed46699bc18a0f50422d97952ee4e8b63ad50a` |
| `VAE/QwenImage/qwen_image_layered_vae.safetensors` | `https://huggingface.co/Comfy-Org/Qwen-Image-Layered/resolve/main/split_files/vae/qwen_image_layered_vae.safetensors` | 253,816,616 | `c5320595fc61859ccdd0282184208f7b781c983b8ce4c6bc3e7723a807d3d28d` |
| `text_encoders/qwen_2.5_vl_7b.safetensors` (hard link to `qwen_2.5_vl_7b_fp8_scaled.safetensors` if that is there; else download) | `https://huggingface.co/Comfy-Org/Qwen-Image_ComfyUI/resolve/main/split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors` | 9,384,670,680 | `cb5636d852a0ea6a9075ab1bef496c0db7aef13c02350571e388aea959c5c0b4` |
| `inputs/coco-val2017-000000032887.jpg` (the input photo) | `http://images.cocodataset.org/val2017/000000032887.jpg` (COCO val2017, CC BY 2.0) | 190,682 | `f85c17ab33d54631410d6335a5eaa1de780904b777f1da15f9c06ce6e61d3520` |

About 30.2 GB in total if the text encoder is not there (20.8 GB if it is). The first three hashes were verified on the 3060 PC (the DiT and VAE equal the repo's LFS object ids; the text encoder equals the
catalog pin). The photo is 640x480: a man in a red sweater with a backpack and a walking stick in the foreground, a monk in an orange robe, a wooden fence, stone steps, a sign and
rocks behind him. Run the CLI with `--set paths.allowDownloads=false` so nothing is fetched unasked. The bf16 build (40.9 GB) is not needed.

## Gate and budget

- Card: the 4090 is idle: under 3.5 GB used, util under 15%, no `HartsyInference.Cli` or other heavy GPU process. Put the `nvidia-smi` check in the same command as the launch.
- Lock: take `mkdir <repo>/.claude/gpu-lock.d` (atomic) and write a marker file with your session name inside it (`echo "GPU Agent qwen-image-layered $(date)" > <repo>/.claude/gpu-lock.d/gpu-agent`); `rmdir` it when the job ends or dies. Do not clear a lock you did not create.
- Budget (hard `timeout` on each; log progress to a file; if a run stops making progress, kill it and report): R0a and R0b 20 min each, R1 90 min, R2 180 min. Total up to about 5.5 h; R2 is dropped if R1 shows the card streaming heavily and a step takes over 5 min.
- Outputs under `/mnt/model-storage/outputs/qwen-image-layered/` (not the root disk).

## The runs

Common arguments (R = the models root):

```
dotnet <worktree>/src/HartsyInference.Cli/bin/Release/net10.0/HartsyInference.Cli.dll image "<PROMPT>" -m qwen-image \
  --model-path /mnt/model-storage/Models/diffusion_models/qwen_image_layered_fp8mixed.safetensors \
  --init-image /mnt/model-storage/Models/inputs/coco-val2017-000000032887.jpg -b cuda --cfg 4 --seed 7 --layers 4 \
  -o /mnt/model-storage/outputs/qwen-image-layered/<run> --set paths.modelsRoot=/mnt/model-storage/Models --set paths.allowDownloads=false --set paths.sideModelAutofetch=false \
  --set diagnostics.logLevel=debug
```

Prompt (it describes the whole picture, hidden parts included; the engine cannot caption the image the way upstream does, so an empty prompt would differ from upstream):
`A hiker in a red sweater with a blue backpack and a walking stick stands on a stony stream bed in a green forest; behind him a monk in an orange robe stands near a dark wooden fence, stone steps and a wooden sign with arrows.`

| Run | Extra arguments | What it is |
|---|---|---|
| R0a | `--steps 10 --layer-resolution 640 --set numerics.fp8Native=false` | the exact FP8 path (weights widened, activations not quantized) |
| R0b | `--steps 10 --layer-resolution 640` (the 4090 default, native FP8 GEMM) | the same run on the default path |
| R1 | `--steps 50 --layer-resolution 640` plus whichever of R0a/R0b looked better | the model's real setting, 736x544 |
| R2 | `--steps 50 --layer-resolution 1024` plus the same switch as R1 | the high bucket, 1184x896, about 24.9k tokens |

- Why R0: the Qwen-Image family's fp8 checkpoints are known to diverge on the native FP8 GEMM on SM 8.9 (per-tensor activation quantization against massive-activation channels). The layered DiT is the same stack, so compare R0a and R0b first, by eye (are the layers clean and
  is the person separated from the background) and record that this is by eye, not a metric. Use `numerics.fp8Native=false` for R1 and R2 unless R0b is the same or better.
- `--no-layer-cfg-normalize` turns off cfg_normalize (on by default, as in the model card's example); do not use it unless asked.
- Output size follows the photo's aspect ratio and the bucket: 640 gives 736x544, 1024 gives 1184x896 (the log line `Qwen-Image txt2img + edit-ref x1: WxH` says what ran).

## What to record and send

For every run: the log with per-stage timings (text encoding, the reference VAE encode, each denoise step, the layer decode, total wall), peak VRAM from `nvidia-smi` sampling every 5 s, whether the DiT ran
resident or streamed (the `QwenImage streaming:` log line appears only when it streams; the 19.5 GB fp8 DiT plus activations may not fit 24 GB at 1024, so say which it did and which bucket), the
sha256 of the composite and of each `layer-NN.png`, and `git rev-parse HEAD`.

**Show the results to the user** (SendUserFile): the input photo, then for R1 (and R2 if it ran) the composite and every layer PNG, one-line caption each: model, bucket, steps, backend, wall time. Layers
are `<prompt-slug>-0001.layer-00.png` (bottom) onward; the PNGs carry alpha, so also say what fraction of each layer's alpha is below 128 (the 3060 probe's ball layer was 89.6%). Then **send the numbers and the PNG paths to the session that messaged you this job**
(the Qwen-Image-Layered session; reply to that message), or if you cannot reach it to the manager session "Impliment New Models" (id `local_6353515f-62b1-4741-90dc-94deb90bfd2e`). Results go to the branch
`box/qwen-image-layered-results` (the logs, the hashes, the report; the PNGs only if small), no force.

Say plainly what each layer shows (is the hiker on his own layer, is the background layer filled in where he stood, do the layers cut cleanly), whether R0a and R0b differed, and what you did not check. No parity
claim comes from a good-looking image: the DiT is checked against the upstream transformer at tiny size only, and nothing here compares the real checkpoint with diffusers.
